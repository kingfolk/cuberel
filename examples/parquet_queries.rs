//! Time queries over Parquet files: DataFusion's own scan, Cuberel's first
//! run with an empty column cache, and its repeated runs. Checks that the rows
//! agree. `scripts/bench_parquet.py` adds DuckDB.
//!
//! ```sh
//! cargo run --release --locked --features parquet,metal --example parquet_queries -- \
//!   cpu|metal|none DATA CREATE.sql QUERIES [--runs 3] [--cache-mib 8192] \
//!   [--input-cache-mib 1024] [--partitions 8] [--only 1,6] [--engine cuberel|datafusion|both] [--reasons] \
//!   [--device-groups]
//! ```
//!
//! `CREATE.sql` makes the tables, with `{data}` for DATA. QUERIES is a file
//! with one query per line or a directory of `.sql` files. The operating
//! system's file cache is not cleared: "first" includes decoding the columns,
//! not reading them from a cold disk. `--reasons` lists why aggregates stayed on
//! CPU, `--device-groups` lets the cost model place GROUP BY on the device. One JSON line per query and engine.
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, ColumnCache, InputCache, Placement, enable_parquet, placement_report,
        register,
    },
};
use datafusion::{
    arrow::{
        array::RecordBatch,
        util::display::{ArrayFormatter, FormatOptions},
    },
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect},
    prelude::{SessionConfig, SessionContext},
};
use std::{collections::BTreeSet, error::Error, path::Path, sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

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

/// Milliseconds from SQL text to the last batch.
async fn run(
    ctx: &SessionContext,
    sql: &str,
) -> Result<(f64, Vec<RecordBatch>, Arc<dyn ExecutionPlan>)> {
    let start = Instant::now();
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let batches = collect(plan.clone(), ctx.task_ctx()).await?;
    Ok((start.elapsed().as_secs_f64() * 1e3, batches, plan))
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

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.get(at + 1).cloned()
    };
    let number = |name: &str, default: u64| -> Result<u64> {
        Ok(option(name).map_or(Ok(default), |v| v.parse())?)
    };
    let usage = "usage: parquet_queries cpu|metal|none DATA CREATE.sql QUERIES [options]";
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
        "none" => None,
        _ => return Err(usage.into()),
    };
    let runs = number("--runs", 3)?;
    let show_reasons = args.iter().any(|a| a == "--reasons");
    let engine = option("--engine").unwrap_or("both".into());
    let partitions = number(
        "--partitions",
        std::thread::available_parallelism()?.get() as u64,
    )?;
    let config = SessionConfig::new().with_target_partitions(partitions as usize);
    let setup = statements(&std::fs::read_to_string(create)?, data);
    let builder = || SessionStateBuilder::new_with_default_features().with_config(config.clone());

    let plain = SessionContext::new_with_state(builder().build());
    let cache = ColumnCache::new(number("--cache-mib", 8192)? << 20);
    let adapted = executor.map(|executor| {
        let inputs = InputCache::new(number("--input-cache-mib", 1024).unwrap() << 20);
        let mut options = AdapterOptions::throughput(executor).with_input_cache(inputs);
        if args.iter().any(|a| a == "--device-groups") {
            options = options
                .with_min_device_rows(0)
                .with_group_aggregate_placement(Placement::Device);
        }
        let state = register(builder(), options.clone()).build();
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
    for (i, sql) in queries(Path::new(sql))?.iter().enumerate() {
        let n = i + 1;
        if only.as_ref().is_some_and(|only| !only.contains(&n)) {
            continue;
        }
        let mut expected = None;
        if engine != "cuberel" {
            let mut times = Vec::new();
            for _ in 0..=runs {
                let (ms, batches, _) = run(&plain, sql).await?;
                times.push(ms);
                expected = Some(rows(&batches)?);
            }
            println!(
                "{}",
                serde_json::json!({"query": n, "engine": "datafusion", "first_ms": times[0],
                    "repeat_ms": times[1..].iter().copied().fold(f64::INFINITY, f64::min)})
            );
        }
        let Some((ctx, options)) = adapted.as_ref().filter(|_| engine != "datafusion") else {
            continue;
        };
        cache.clear();
        let mut times = Vec::new();
        let mut same = None;
        let mut nodes = Vec::new();
        let mut reasons = BTreeSet::new();
        for _ in 0..=runs {
            let (ms, batches, plan) = run(ctx, sql).await?;
            times.push(ms);
            if let Some(expected) = &expected {
                let equal = rows(&batches)? == *expected;
                same = Some(same.unwrap_or(true) && equal);
            }
            nodes.clear();
            device_nodes(&plan, &mut nodes);
            if show_reasons {
                reasons = placement_report(plan, options)?
                    .decisions
                    .into_iter()
                    .filter(|d| d.placement == Placement::Cpu && d.node.contains("Aggregate"))
                    .map(|d| format!("{}: {}: {}", d.node, d.reason.code, d.reason.detail))
                    .collect();
            }
        }
        println!(
            "{}",
            serde_json::json!({"query": n, "engine": "cuberel", "first_ms": times[0],
                "repeat_ms": times[1..].iter().copied().fold(f64::INFINITY, f64::min),
                "same_rows": same, "device_nodes": nodes, "cpu_reasons": reasons,
                "column_bytes": cache.stats().bytes, "direct_scans": cache.stats().direct_scans})
        );
    }
    Ok(())
}
