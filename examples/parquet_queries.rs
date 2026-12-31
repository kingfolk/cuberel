//! Time queries over Parquet files: DataFusion's own scan, Cuberel's first
//! run with an empty column cache, and its repeated runs. Checks that the rows
//! agree. `scripts/bench_parquet.py` adds DuckDB.
//!
//! ```sh
//! cargo run --release --locked --features parquet,metal --example parquet_queries -- \
//!   cpu|metal|host|none DATA CREATE.sql QUERIES [--runs 3] [--cache-mib 8192] \
//!   [--input-cache-mib 1024] [--partitions 8] [--only 1,6] [--engine cuberel|datafusion|both] [--reasons] \
//!   [--device-groups] [--memory-mib 4096] [--sessions 8] \
//!   [--timeout-ms 100] [--memory] [--profile] [--plans] [--without radix_aggregates,late_columns]
//! ```
//!
//! `CREATE.sql` makes the tables, with `{data}` for DATA. QUERIES is a file
//! with one query per line or a directory of `.sql` files. The operating
//! system's file cache is not cleared: "first" includes decoding the columns,
//! not reading them from a cold disk. `--reasons` lists the CPU time of every
//! operator of the last run and why it stayed on the CPU. `host` has no device, only the rewrites and operators on the CPU; it
//! needs no CubeCL runtime. `none` is DataFusion alone. `--cpu-placement` keeps
//! every operator on the CPU, `--device-groups` lets the cost model place GROUP BY on the device,
//! and `--device-aggregates` puts every aggregate there that the device supports.
//! `--memory-mib` runs Cuberel under a `QueryPool` of that size. With
//! `--sessions`, so many sessions each run every query once, starting at
//! different ones. With `--timeout-ms` every query is stopped after that time
//! and the line says how much later it ended. With `--memory` every table is
//! read into memory before the first query, only the columns the queries name,
//! and both engines share it: "first" is then the first query on data in
//! memory. One JSON line per query and engine; `times_ms` and `plan_times_ms`
//! list every run. `--profile` also captures placement decisions, estimates
//! and operator metrics on the adapted path for diagnosis (separate from timing).
//! `--plans` prints the plan of every last run with its metrics to stderr.
//! `--without` turns rewrites off by name, to find the one that makes a query
//! slower than DataFusion.
//! `--trace-metal-cache` writes experimental binary archive diagnostics to stderr.
#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple")))]
use cuberel::Executor;
use cuberel::datafusion::{
    AdapterOptions, AdmissionExec, ColumnCache, CostModel, InputCache, Placement,
    PlacementDecision, ProfiledQuery, ProfilingMode, QueryPool, enable_parquet, placement_report,
    register,
};
use datafusion::{
    arrow::{
        array::RecordBatch,
        util::display::{ArrayFormatter, FormatOptions},
    },
    datasource::MemTable,
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    physical_plan::{ExecutionPlan, collect, display::DisplayableExecutionPlan},
    prelude::{SessionConfig, SessionContext},
};
use std::{
    collections::HashSet,
    error::Error,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// `options` without the rewrite `name`.
fn without(options: AdapterOptions, name: &str) -> Result<AdapterOptions> {
    Ok(match name {
        "balanced_scans" => options.with_balanced_scans(0),
        "collected_builds" => options.with_collected_builds(0),
        "direct_joins" => options.with_direct_join_density(0.0),
        "direct_recursion" => options.with_direct_recursion(false),
        "direct_windows" => options.with_direct_windows(false),
        "early_groups" => options.with_early_groups(0),
        "filter_order" => options.with_filter_order(0),
        "fused_aggregates" => options.with_fused_aggregates(0),
        "grouped_distinct" => options.with_native_grouped_distinct(false),
        "join_domains" => options.with_join_domains(false),
        "key_bitmaps" => options.with_key_bitmaps(0),
        "key_filtered_builds" => options.with_key_filtered_builds(0),
        "late_columns" => options.with_late_columns(0),
        "magic_sets" => options.with_magic_sets(false),
        "narrow_payloads" => options.with_narrow_payloads(0),
        "radix_aggregates" => options.with_radix_aggregates(0),
        "radix_sorts" => options.with_radix_sorts(0),
        "scalar_joins" => options.with_scalar_subquery_joins(false),
        "shared_subplans" => options.with_shared_subplans(0),
        _ => return Err(format!("--without: no rewrite is called {name}").into()),
    })
}

fn statements(text: &str, data: &str) -> Vec<String> {
    let text: Vec<&str> = text.lines().filter(|l| !l.starts_with("--")).collect();
    text.join("\n")
        .replace("{data}", data)
        .split(';')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn queries(path: &Path) -> Result<Vec<String>> {
    if !path.is_dir() {
        let text = std::fs::read_to_string(path)?;
        return Ok(text
            .lines()
            .filter(|l| !l.starts_with("--") && !l.trim().is_empty())
            .map(String::from)
            .collect());
    }
    let mut files: Vec<_> = std::fs::read_dir(path)?
        .map(|f| f.map(|f| f.path()))
        .collect::<std::io::Result<_>>()?;
    files.retain(|f| {
        f.extension().is_some_and(|e| e == "sql")
            && f.file_name().is_some_and(|n| n != "create.sql")
    });
    files.sort();
    Ok(files
        .into_iter()
        .map(std::fs::read_to_string)
        .collect::<std::io::Result<_>>()?)
}

/// Replaces every table of `plain`, and of `adapted`, with one shared
/// `MemTable` of the columns named in `words`, spread over `partitions`.
async fn into_memory(
    plain: &SessionContext,
    adapted: Option<&SessionContext>,
    words: &HashSet<String>,
    partitions: usize,
) -> Result<()> {
    let names = plain
        .catalog("datafusion")
        .and_then(|c| c.schema("public"))
        .ok_or("no public schema")?
        .table_names();
    for name in names {
        let table = plain.table(name.as_str()).await?;
        let mut columns: Vec<String> = table
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .filter(|c| words.contains(&c.to_lowercase()))
            .collect();
        // COUNT(*) still needs the table's row count in resident mode.
        if columns.is_empty()
            && words.contains(&name.to_lowercase())
            && let Some(field) = table.schema().fields().first()
        {
            columns.push(field.name().clone());
        }
        if columns.is_empty() {
            continue;
        }
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        let table = table.select_columns(&columns)?;
        let schema = table.schema().inner().clone();
        let mut parts = vec![Vec::new(); partitions.max(1)];
        let count = parts.len();
        for (i, batch) in table.collect().await?.into_iter().enumerate() {
            parts[i % count].push(batch);
        }
        let memory = Arc::new(MemTable::try_new(schema, parts)?);
        for ctx in std::iter::once(plain).chain(adapted) {
            ctx.deregister_table(name.as_str())?;
            ctx.register_table(name.as_str(), memory.clone())?;
        }
    }
    Ok(())
}

// As the product has.
#[global_allocator]
static ALLOCATOR: cuberel::Allocator = cuberel::Allocator;

/// Total and planning milliseconds from SQL text to the last batch.
struct Timing {
    total_ms: f64,
    plan_ms: f64,
}

async fn run(
    ctx: &SessionContext,
    sql: &str,
) -> Result<(Timing, Vec<RecordBatch>, Arc<dyn ExecutionPlan>)> {
    let start = Instant::now();
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let plan_ms = start.elapsed().as_secs_f64() * 1e3;
    let batches = collect(plan.clone(), ctx.task_ctx()).await?;
    let timing = Timing {
        total_ms: start.elapsed().as_secs_f64() * 1e3,
        plan_ms,
    };
    Ok((timing, batches, plan))
}

/// Sorted rows; the last digits of a float depend on the order of a sum.
fn rows(batches: &[RecordBatch]) -> Result<Vec<String>> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let columns = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = columns
                .iter()
                .zip(batch.schema_ref().fields())
                .map(|(c, field)| {
                    let cell = c.value(row).to_string();
                    match cell.parse::<f64>() {
                        Ok(v) if field.data_type().is_floating() => format!("{v:.9e}"),
                        _ => cell,
                    }
                })
                .collect();
            rows.push(cells.join("|"));
        }
    }
    rows.sort_unstable();
    Ok(rows)
}

fn device_nodes(plan: &Arc<dyn ExecutionPlan>, names: &mut Vec<String>) {
    if plan.name().starts_with("Cube") {
        names.push(plan.name().into());
    }
    for child in plan.children() {
        device_nodes(child, names);
    }
}

/// What each operator cost and, of those that could have run on the device, why
/// it did not. Decisions are in the order of the plan.
fn work(
    plan: &Arc<dyn ExecutionPlan>,
    decisions: &mut std::iter::Peekable<std::vec::IntoIter<PlacementDecision>>,
    nodes: &mut Vec<serde_json::Value>,
) {
    let decision = decisions
        .next_if(|d| d.node == plan.name() && d.output_schema == plan.schema())
        .map(|d| (d.placement == Placement::Cpu).then_some(d.reason));
    let nanos = plan.metrics().and_then(|m| m.elapsed_compute());
    nodes.push(serde_json::json!({
        "node": plan.name(),
        "cpu_ms": nanos.unwrap_or(0) as f64 / 1e6,
        "candidate": decision.is_some(),
        "code": decision.iter().flatten().map(|r| r.code).next(),
        "detail": decision.iter().flatten().map(|r| r.detail.to_string()).next(),
    }));
    for child in plan.children() {
        work(child, decisions, nodes);
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--trace-metal-cache") {
        struct ArchiveLogger;
        impl log::Log for ArchiveLogger {
            fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
                metadata.target() == "cubecl_metal::compute::binary_archive"
            }
            fn log(&self, record: &log::Record<'_>) {
                if self.enabled(record.metadata()) {
                    eprintln!("{}", record.args());
                }
            }
            fn flush(&self) {}
        }
        static LOGGER: ArchiveLogger = ArchiveLogger;
        log::set_logger(&LOGGER).map_err(|e| format!("initialize Metal cache logger: {e}"))?;
        log::set_max_level(log::LevelFilter::Debug);
    }
    let option = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.get(at + 1).cloned()
    };
    let number = |name: &str, default: u64| -> Result<u64> {
        Ok(option(name).map_or(Ok(default), |v| v.parse())?)
    };
    let usage = "usage: parquet_queries cpu|metal|host|none DATA CREATE.sql QUERIES [options]";
    let [device, data, create, sql] = args.get(..4).ok_or(usage)? else {
        return Err(usage.into());
    };
    let executor = match device.as_str() {
        #[cfg(feature = "cpu")]
        "cpu" => Some(Executor::new(cubecl::Device::cpu()?.client())?),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => Some(Executor::new(
            cubecl::Device::metal(Default::default())?.client(),
        )?),
        "none" | "host" => None,
        _ => return Err(usage.into()),
    };
    let runs = number("--runs", 3)?;
    let show_reasons = args.iter().any(|a| a == "--reasons");
    let profile = args.iter().any(|a| a == "--profile");
    let plans = args.iter().any(|a| a == "--plans");
    let print = |plan: &dyn ExecutionPlan| {
        if plans {
            eprintln!(
                "{}",
                DisplayableExecutionPlan::with_metrics(plan).indent(false)
            );
        }
    };
    let engine = option("--engine").unwrap_or("both".into());
    let partitions = number(
        "--partitions",
        std::thread::available_parallelism()?.get() as u64,
    )?;
    let config = SessionConfig::new().with_target_partitions(partitions as usize);
    let setup = statements(&std::fs::read_to_string(create)?, data);
    let builder = || SessionStateBuilder::new_with_default_features().with_config(config.clone());

    let plain = SessionContext::new_with_state(builder().build());
    let memory = number("--memory-mib", 0)?;
    let pool = (memory > 0).then(|| QueryPool::new(memory << 20));
    let timeout = number("--timeout-ms", 0)?;
    let pool = match (pool, timeout) {
        (Some(pool), 1..) => Some(pool.with_timeout(Duration::from_millis(timeout))),
        (pool, _) => pool,
    };
    let cache = ColumnCache::new(number("--cache-mib", 8192)? << 20);
    let adapted = (device != "none").then(|| {
        let inputs = InputCache::new(number("--input-cache-mib", 1024).unwrap() << 20);
        let mut options = match executor {
            Some(executor) => AdapterOptions::throughput(executor).with_input_cache(inputs),
            None => AdapterOptions::throughput_cpu(),
        };
        // As a connection does.
        let limit = if memory > 0 { memory << 20 } else { u64::MAX };
        options = options.with_shared_subplans((64 << 20).min(limit / 16));
        if profile {
            options = options.with_profiling_mode(ProfilingMode::Host);
        }
        if args.iter().any(|a| a == "--cpu-placement") {
            options = options
                .with_min_device_rows(u64::MAX)
                .with_join_placement(Placement::Cpu)
                .with_group_aggregate_placement(Placement::Cpu)
                .with_row_fragment_placement(Placement::Cpu)
                .with_cost_model(None);
        } else if args.iter().any(|a| a == "--device-groups") {
            options = options
                .with_min_device_rows(0)
                .with_group_aggregate_placement(Placement::Device);
        } else if args.iter().any(|a| a == "--device-aggregates") {
            let mut model = CostModel::default();
            let groups = model.group.iter_mut().map(|point| &mut point.sides);
            for sides in groups.chain([&mut model.snapshot_global, &mut model.star]) {
                sides.cpu.fixed_ms = 1e9;
                sides.narrow.fixed_ms = 1e9;
            }
            options = options.with_cost_model(Some(model));
        }
        for name in option("--without").iter().flat_map(|list| list.split(',')) {
            options = without(options, name).unwrap();
        }
        let mut builder = builder();
        if let Some(pool) = &pool {
            let env = RuntimeEnvBuilder::new().with_memory_pool(Arc::new(pool.clone()));
            builder = builder.with_runtime_env(env.build_arc().unwrap());
        }
        let state = register(builder, options.clone()).build();
        let ctx = enable_parquet(SessionContext::new_with_state(state), &cache);
        (ctx, options)
    });
    for statement in &setup {
        plain.sql(statement).await?.collect().await?;
        if let Some((ctx, _)) = &adapted {
            ctx.sql(statement).await?.collect().await?;
        }
    }
    let only: Option<Vec<usize>> = option("--only")
        .map(|list| list.split(',').map(|q| q.parse()).collect())
        .transpose()?;
    let picked: Vec<(usize, String)> = queries(Path::new(sql))?
        .into_iter()
        .enumerate()
        .map(|(i, sql)| (i + 1, sql))
        .filter(|(n, _)| only.as_ref().is_none_or(|only| only.contains(n)))
        .collect();
    if args.iter().any(|a| a == "--memory") {
        let words: HashSet<String> = picked
            .iter()
            .flat_map(|(_, sql)| {
                sql.to_lowercase()
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .map(String::from)
                    .collect::<Vec<_>>()
            })
            .collect();
        let start = Instant::now();
        let adapted_ctx = adapted.as_ref().map(|(ctx, _)| ctx);
        into_memory(&plain, adapted_ctx, &words, partitions as usize).await?;
        eprintln!(
            "loaded into memory in {:.0} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    let sessions = number("--sessions", 0)? as usize;
    if sessions > 0 {
        let (ctx, _) = adapted.as_ref().ok_or("--sessions needs a device")?;
        let mut expected = Vec::new();
        for (_, sql) in &picked {
            expected.push(match engine.as_str() {
                "cuberel" => None,
                _ => Some(rows(&run(&plain, sql).await?.1)?),
            });
        }
        let shared = Arc::new((picked, expected));
        let start = Instant::now();
        let work: Vec<_> = (0..sessions)
            .map(|session| {
                let (ctx, shared) = (ctx.clone(), shared.clone());
                tokio::spawn(async move {
                    let mut failed = Vec::new();
                    let count = shared.0.len();
                    for i in 0..count {
                        let at = (i + session * count / sessions) % count;
                        let (n, sql) = &shared.0[at];
                        let why = match run(&ctx, sql).await {
                            Err(e) => e.to_string(),
                            Ok((_, batches, _)) => match &shared.1[at] {
                                Some(expected) if rows(&batches).unwrap() != *expected => {
                                    "other rows".into()
                                }
                                _ => continue,
                            },
                        };
                        failed.push(format!("Q{n}: {why}"));
                    }
                    failed
                })
            })
            .collect();
        let mut failed = Vec::new();
        for work in work {
            failed.extend(work.await?);
        }
        println!(
            "{}",
            serde_json::json!({"sessions": sessions, "ms": start.elapsed().as_secs_f64() * 1e3,
                "failed": failed, "pool": pool.map(|p| format!("{:?}", p.stats()))})
        );
        return Ok(());
    }
    if timeout > 0 {
        let (ctx, _) = adapted.as_ref().ok_or("--timeout-ms needs a device")?;
        for (n, sql) in &picked {
            let plan = ctx.sql(sql).await?.create_physical_plan().await?;
            let start = Instant::now();
            let stopped = collect(plan, ctx.task_ctx()).await.is_err();
            let ms = start.elapsed().as_secs_f64() * 1e3;
            // Until its tasks are gone and their memory is free.
            while pool.as_ref().is_some_and(|p| p.stats().query_bytes > 0) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            let freed = start.elapsed().as_secs_f64() * 1e3;
            println!(
                "{}",
                serde_json::json!({"query": n, "stopped": stopped,
                    "late_ms": ms - timeout as f64, "freed_ms": freed - timeout as f64})
            );
        }
        return Ok(());
    }
    for (n, sql) in &picked {
        let mut expected = None;
        if engine != "cuberel" {
            let mut times = Vec::new();
            let mut plan_times = Vec::new();
            for i in 0..=runs {
                let (timing, batches, plan) = run(&plain, sql).await?;
                if i == runs {
                    print(plan.as_ref());
                }
                times.push(timing.total_ms);
                plan_times.push(timing.plan_ms);
                expected = Some(rows(&batches)?);
            }
            println!(
                "{}",
                serde_json::json!({"query": n, "engine": "datafusion", "first_ms": times[0],
                    "repeat_ms": times[1..].iter().copied().fold(f64::INFINITY, f64::min),
                    "times_ms": times, "plan_times_ms": plan_times})
            );
        }
        let Some((ctx, options)) = adapted.as_ref().filter(|_| engine != "datafusion") else {
            continue;
        };
        cache.clear();
        let mut times = Vec::new();
        let mut plan_times = Vec::new();
        let mut profiles = Vec::new();
        let mut same = None;
        let mut nodes = Vec::new();
        let mut operators = Vec::new();
        for i in 0..=runs {
            let (timing, batches, plan) = if profile {
                let analysis = ProfiledQuery::plan(ctx, sql).await?.analyze().await?;
                let report = analysis.profile.json();
                let plan_ms = report["planning_ns"]
                    .as_u64()
                    .ok_or("missing planning time")? as f64
                    / 1e6;
                let collect_ms = report["collect_ns"]
                    .as_u64()
                    .ok_or("missing collection time")? as f64
                    / 1e6;
                profiles.push(report.clone());
                (
                    Timing {
                        total_ms: plan_ms + collect_ms,
                        plan_ms,
                    },
                    analysis.batches,
                    analysis.plan,
                )
            } else {
                run(ctx, sql).await?
            };
            let plan = match plan.downcast_ref::<AdmissionExec>() {
                Some(admission) => admission.plan(),
                None => plan,
            };
            times.push(timing.total_ms);
            plan_times.push(timing.plan_ms);
            if let Some(expected) = &expected {
                let equal = rows(&batches)? == *expected;
                same = Some(same.unwrap_or(true) && equal);
            }
            nodes.clear();
            device_nodes(&plan, &mut nodes);
            // Printed here, not kept: a plan holds the tables of its joins, and
            // the next run would have to do with less memory.
            if i == runs {
                print(plan.as_ref());
            }
            if show_reasons {
                let decisions = placement_report(plan.clone(), options)?.decisions;
                operators.clear();
                work(&plan, &mut decisions.into_iter().peekable(), &mut operators);
            }
        }
        println!(
            "{}",
            serde_json::json!({"query": n, "engine": "cuberel", "first_ms": times[0],
                "repeat_ms": times[1..].iter().copied().fold(f64::INFINITY, f64::min),
                "times_ms": times, "plan_times_ms": plan_times, "profiles": profiles,
                "same_rows": same, "device_nodes": nodes, "operators": operators,
                "column_bytes": cache.stats().bytes, "direct_scans": cache.stats().direct_scans,
                "pool": pool.as_ref().map(|p| format!("{:?}", p.stats()))})
        );
    }
    Ok(())
}
