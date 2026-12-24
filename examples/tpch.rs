//! TPC-H baseline and device coverage (A1 / A2 in `docs/experiments/tpch-plan.md`).
//!
//! Runs each query on DataFusion alone and with the Cuberel adapter (every
//! device placement enabled), checks that the results are identical, and
//! reports where the adapter placed work.
//!
//! ```sh
//! cargo run --release --locked --all-features --example tpch -- metal [scale] [partitions] [queries] [--plans] [--metrics] [--sequence] [--project-inputs] [--profiling-host|--profiling-device] [--device-row-fragments] [--partitioned-joins] [--cpu-joins]
//! ```
//!
//! `scale` defaults to 0.1, `partitions` (MemTable partitions and
//! `target_partitions`) to 1, `queries` to all, e.g. `1,6,14`. `--plans`
//! prints each adapted plan and every candidate left on CPU with its reason;
//! filter / projection fragments stay on CPU as in the throughput preset,
//! and `--device-row-fragments` places them on the device (the default until
//! phase 1 of `docs/experiments/roadmap-2026-12.md`; `--cpu-row-fragments` is accepted);
//! `--partitioned-joins` places `Partitioned` hash joins too (the throughput
//! preset keeps them on CPU). `--profiling-host` / `--profiling-device` turn on
//! the adapter's fine-grained profile counters, which `--metrics` prints.
//! `--cpu-placement` keeps every operator on CPU but applies the adapter's
//! plan rewrites (magic sets and the semi join pushdown), to tell a plan
//! gain from a device gain. `--no-magic-sets` and `--device-scan-semi-joins`
//! undo two preset choices of phase 2 of `docs/experiments/roadmap-2026-12.md`, and
//! `--no-collected-builds` leaves join modes to DataFusion.
//! `--no-radix-aggregates` leaves CPU GROUP BYs to DataFusion,
//! `--no-fused-aggregates` those with few groups or none, `--no-radix-sorts`
//! the sorts without a limit.
//! GROUP BY regions and inner hash joins are placed by the preset's cost
//! model (phase 3); `--no-cost-model` restores the thresholds, under which
//! `--partitioned-joins` and TPCH_MAX_DEVICE_GROUPS apply to them. `--sequence` removes both untimed warmups and emits one JSON measurement
//! per execution on stderr. Repeat a query number to measure steady state.
//! With TPCH_SETTLE_S set, --idle-settle sleeps for the requested interval
//! instead of running the DataFusion baseline in a loop before the first variant.
//! TPCH_SESSION (`key=value;...`) sets DataFusion options on both sides.
//! TPCH_PROFILE_DIR (existing directory) exports a fresh query profile per run.
//! TPCH_RESULTS_DIR (existing directory) exports the checked query values.
//! A query given as `N.K` (K > 0) runs `$TPCH_VARIANT_DIR/qNN-K.sql`, the same
//! template with other substitution parameters; first/repeat and result files
//! are tracked per variant.
#[path = "support/tpch.rs"]
mod tpch;

use cubecl::Device;
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, ProfilingMode, register},
};
use datafusion::{
    execution::session_state::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    time::Instant,
};

fn context(
    tables: &[tpch::Table],
    partitions: usize,
    options: Option<AdapterOptions>,
) -> Result<SessionContext, Box<dyn Error>> {
    let mut config = SessionConfig::new().with_target_partitions(partitions);
    for setting in env::var("TPCH_SESSION").iter().flat_map(|s| s.split(';')) {
        let (key, value) = setting
            .split_once('=')
            .ok_or("TPCH_SESSION: key=value;...")?;
        config.options_mut().set(key, value)?;
    }
    if env::var_os("TPCH_PREPARED_SNAPSHOT").is_some() {
        config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = false;
        config
            .options_mut()
            .optimizer
            .enable_topk_dynamic_filter_pushdown = false;
        config
            .options_mut()
            .optimizer
            .enable_aggregate_dynamic_filter_pushdown = false;
    }
    let ctx = match options {
        Some(options) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    tpch::register_tables(&ctx, tables)?;
    Ok(ctx)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let projected = args.iter().any(|a| a == "--project-inputs");
    let sequence = args.iter().any(|a| a == "--sequence");
    let profile_dir = env::var_os("TPCH_PROFILE_DIR").map(std::path::PathBuf::from);
    if profile_dir.is_some() && env::var_os("TPCH_PREPARED_SNAPSHOT").is_some() {
        return Err("TPCH_PROFILE_DIR requires a fresh plan, unset TPCH_PREPARED_SNAPSHOT".into());
    }
    let results_dir = env::var_os("TPCH_RESULTS_DIR").map(std::path::PathBuf::from);
    let mut occurrences = BTreeMap::<(usize, usize), usize>::new();
    let measured_placement = args.iter().any(|a| a == "--measured-placement");
    let plans = args.iter().any(|a| a == "--plans");
    let device_rows = args.iter().any(|a| a == "--device-row-fragments");
    if device_rows && args.iter().any(|a| a == "--cpu-row-fragments") {
        return Err("choose one of --device-row-fragments and --cpu-row-fragments".into());
    }
    let metrics = args.iter().any(|a| a == "--metrics");
    let partitioned_joins = args.iter().any(|a| a == "--partitioned-joins");
    let cpu_joins = args.iter().any(|a| a == "--cpu-joins");
    let semi_pushdown = !args.iter().any(|a| a == "--no-semi-pushdown");
    let magic_sets = !args.iter().any(|a| a == "--no-magic-sets");
    let scan_semi = args.iter().any(|a| a == "--device-scan-semi-joins");
    // Every operator on CPU, with the adapter's plan rewrites: what a plan
    // rewrite gains DataFusion itself.
    let cpu_placement = args.iter().any(|a| a == "--cpu-placement");
    let cost_model = !args.iter().any(|a| a == "--no-cost-model");
    let collected = !args.iter().any(|a| a == "--no-collected-builds");
    let key_filtered = !args.iter().any(|a| a == "--no-key-filtered-builds");
    let direct_joins = !args.iter().any(|a| a == "--no-direct-joins");
    let key_bitmaps = !args.iter().any(|a| a == "--no-key-bitmaps");
    let late_columns = !args.iter().any(|a| a == "--no-late-columns");
    let filter_order = !args.iter().any(|a| a == "--no-filter-order");
    let radix = !args.iter().any(|a| a == "--no-radix-aggregates");
    let radix_sorts = !args.iter().any(|a| a == "--no-radix-sorts");
    let fused = !args.iter().any(|a| a == "--no-fused-aggregates");
    let clustered = !args.iter().any(|a| a == "--no-clustered-aggregates");
    let idle_settle = args.iter().any(|arg| arg == "--idle-settle");
    let shared = !args.iter().any(|a| a == "--no-shared-subplans");
    let profiling = match (
        args.iter().any(|a| a == "--profiling-host"),
        args.iter().any(|a| a == "--profiling-device"),
    ) {
        (false, false) => ProfilingMode::Off,
        (true, false) => ProfilingMode::Host,
        (false, true) => ProfilingMode::Device,
        (true, true) => return Err("choose one of --profiling-host and --profiling-device".into()),
    };
    let args: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let device = match args.first().map(|s| s.as_str()) {
        #[cfg(feature = "cpu")]
        Some("cpu") => Device::cpu()?,
        #[cfg(feature = "metal")]
        Some("metal") => Device::metal(Default::default())?,
        _ => return Err(
            "usage: tpch cpu|metal [scale] [partitions] [queries] [--plans] [--metrics] [--sequence] [--project-inputs] [--profiling-host|--profiling-device] [--cpu-row-fragments] [--partitioned-joins] [--cpu-joins] [--no-semi-pushdown] [--no-clustered-aggregates] [--no-radix-aggregates] [--no-radix-sorts] [--no-fused-aggregates] [--no-key-filtered-builds] [--no-direct-joins] [--no-key-bitmaps] [--no-late-columns] [--no-filter-order] [--no-shared-subplans] [--no-cost-model] [--no-collected-builds] (env TPCH_DEVICE_MIB sets the shared device limit, TPCH_HOST_MIB the shared host limit, TPCH_MAX_STREAMS the shared stream limit, TPCH_MAX_DEVICE_GROUPS the groups bound above which GROUP BY stays on CPU (0: none), TPCH_DEVICE_REQUESTS the concurrent device requests, TPCH_SQL_FILE replaces the SQL, TPCH_SETTLE_S repeats the base query on DataFusion for that many seconds before the first query variant, TPCH_INPUT_CACHE_MIB attaches an input cache, TPCH_BUILD_CACHE_MIB a join build cache, TPCH_RESULT_CACHE_MIB a join result cache, TPCH_COMPACT_RESULTS=1 packs eligible decimals)"
                .into(),
        ),
    };
    let scale: f64 = args.get(1).map_or(Ok(0.1), |s| s.parse())?;
    let partitions: usize = args.get(2).map_or(Ok(1), |s| s.parse())?;
    let selected: Vec<(usize, usize)> = match args.get(3) {
        Some(list) => list
            .split(',')
            .map(|q| {
                let q = q.trim().trim_start_matches(['q', 'Q']);
                let (n, variant) = q.split_once('.').unwrap_or((q, "0"));
                Ok::<_, Box<dyn Error>>((n.parse()?, variant.parse()?))
            })
            .collect::<Result<_, _>>()?,
        None => (1..=22).map(|n| (n, 0)).collect(),
    };
    let queries: Vec<usize> = selected.iter().map(|&(n, _)| n).collect();
    let variant_dir = env::var_os("TPCH_VARIANT_DIR").map(std::path::PathBuf::from);
    let mut variant_sql = BTreeMap::<(usize, usize), String>::new();
    for &(n, variant) in selected.iter().filter(|&&(_, v)| v > 0) {
        let dir = variant_dir
            .as_ref()
            .ok_or("query variants require TPCH_VARIANT_DIR")?;
        let path = dir.join(format!("q{n:02}-{variant}.sql"));
        variant_sql.insert((n, variant), std::fs::read_to_string(path)?);
    }
    let custom = env::var("TPCH_SQL_FILE")
        .ok()
        .map(std::fs::read_to_string)
        .transpose()?;
    let executor = Executor::new(device.client())?;
    // The throughput execution modes (gathered requests, MultiRow, Compact,
    // Batched, windowed completion), with every placement but row fragments
    // on the device and no small-input threshold: the defaults pay a full
    // device round trip per 8192-row batch. Row fragments stay on CPU as in
    // the preset: at SF 10, changed-literal first runs took 46% less time
    // for Q3, 41% for Q7, 40% for Q22 and 23% for Q4 with them on CPU, and
    // no query took measurably longer (docs/roadmap-2026-12.md, phase 1).
    let mut limits = cuberel::datafusion::SharedLimits::default();
    if let Ok(mib) = env::var("TPCH_DEVICE_MIB") {
        limits.max_device_bytes = mib.parse::<u64>()? << 20;
    }
    if let Ok(mib) = env::var("TPCH_HOST_MIB") {
        limits.max_host_bytes = mib.parse::<u64>()? << 20;
    }
    if let Ok(streams) = env::var("TPCH_MAX_STREAMS") {
        limits.max_streams = streams.parse()?;
    }
    if let Ok(requests) = env::var("TPCH_DEVICE_REQUESTS") {
        limits.max_device_requests = requests.parse()?;
    }
    let resources = cuberel::datafusion::SharedResources::new(limits);
    let options = AdapterOptions::throughput_with_resources(executor, resources.clone())
        .with_min_device_rows(0)
        .with_group_aggregate_placement(Placement::Device)
        .with_join_placement(if cpu_joins {
            Placement::Cpu
        } else {
            Placement::Device
        })
        .with_partitioned_joins(partitioned_joins)
        .with_row_fragment_placement(if device_rows {
            Placement::Device
        } else {
            Placement::Cpu
        })
        .with_semi_join_pushdown(semi_pushdown)
        .with_magic_sets(magic_sets)
        .with_collected_builds(if collected {
            cuberel::datafusion::THROUGHPUT_COLLECTED_BUILD_ROWS
        } else {
            0
        })
        .with_key_filtered_builds(if key_filtered {
            cuberel::datafusion::THROUGHPUT_KEY_FILTERED_BUILD_ROWS
        } else {
            0
        })
        .with_direct_join_density(if direct_joins {
            cuberel::datafusion::THROUGHPUT_DIRECT_JOIN_DENSITY
        } else {
            0.0
        })
        .with_key_bitmaps(if key_bitmaps {
            cuberel::datafusion::THROUGHPUT_KEY_BITMAP_ROWS
        } else {
            0
        })
        .with_late_columns(if late_columns {
            cuberel::datafusion::THROUGHPUT_LATE_COLUMN_ROWS
        } else {
            0
        })
        .with_filter_order(if filter_order {
            cuberel::datafusion::THROUGHPUT_FILTER_ORDER_ROWS
        } else {
            0
        })
        .with_scan_semi_joins(scan_semi)
        .with_clustered_aggregates(clustered)
        .with_radix_aggregates(if radix {
            cuberel::datafusion::THROUGHPUT_RADIX_AGGREGATE_ROWS
        } else {
            0
        })
        .with_radix_sorts(if radix_sorts {
            cuberel::datafusion::THROUGHPUT_RADIX_SORT_ROWS
        } else {
            0
        })
        .with_fused_aggregates(if fused {
            cuberel::datafusion::THROUGHPUT_FUSED_AGGREGATE_ROWS
        } else {
            0
        })
        .with_shared_subplans(if shared { 64 << 20 } else { 0 })
        .with_profiling_mode(profiling);
    let options = if cost_model {
        options
    } else {
        options.with_cost_model(None)
    };
    let options = if cpu_placement {
        options
            // Costed global aggregates bypass the minimum row threshold.
            .with_cost_model(None)
            .with_join_placement(Placement::Cpu)
            .with_group_aggregate_placement(Placement::Cpu)
            .with_row_fragment_placement(Placement::Cpu)
            .with_min_device_rows(u64::MAX)
    } else {
        options
    };
    let options = match env::var("TPCH_MAX_DEVICE_GROUPS") {
        Ok(groups) => options.with_max_device_groups(groups.parse()?),
        Err(_) => options,
    };
    let cache = match env::var("TPCH_INPUT_CACHE_MIB") {
        Ok(mib) => Some(cuberel::datafusion::InputCache::new(
            mib.parse::<u64>()? << 20,
        )),
        Err(_) => None,
    };
    let options = match &cache {
        Some(cache) => options.with_input_cache(cache.clone()),
        None => options,
    };

    let build_cache = match env::var("TPCH_BUILD_CACHE_MIB") {
        Ok(mib) => {
            let bytes = mib
                .parse::<u64>()?
                .checked_mul(1 << 20)
                .ok_or("build cache capacity overflow")?;
            Some(cuberel::datafusion::JoinBuildCache::new(bytes, bytes, 64))
        }
        Err(_) => None,
    };
    let options = match &build_cache {
        Some(cache) => options.with_join_build_cache(cache.clone()),
        None => options,
    };

    let result_cache = match env::var("TPCH_RESULT_CACHE_MIB") {
        Ok(mib) => {
            let bytes = mib
                .parse::<u64>()?
                .checked_mul(1 << 20)
                .ok_or("result cache capacity overflow")?;
            Some(if env::var("TPCH_COMPACT_RESULTS").as_deref() == Ok("1") {
                cuberel::datafusion::JoinResultCache::new_compact(bytes, 64)
            } else {
                cuberel::datafusion::JoinResultCache::new(bytes, 64)
            })
        }
        Err(_) => None,
    };
    let options = match &result_cache {
        Some(cache) => options.with_join_result_cache(cache.clone()),
        None => options,
    };

    use cuberel::datafusion::QueryCostPhase;
    let steady = cuberel::datafusion::QueryCostModel::new(64);
    let first = steady.for_phase(QueryCostPhase::First);
    let mut calibration = std::collections::HashMap::<(usize, usize), (Vec<u64>, Vec<u64>)>::new();
    let start = Instant::now();
    if queries.iter().any(|q| !(1..=22).contains(q)) {
        return Err("expected query numbers 1 through 22".into());
    }
    if !variant_sql.is_empty() && custom.is_some() {
        return Err("query variants require the built-in TPC-H queries".into());
    }
    // All eight schemas use table-specific prefixes. A missing identifier
    // fails during SQL planning. Extra words cannot remove needed fields.
    // TPCH_SQL_FILE replaces every query, so it alone names the columns.
    let columns = projected.then(|| {
        let texts: Vec<&str> = match custom.as_deref() {
            Some(sql) => vec![sql],
            None => queries.iter().map(|q| tpch::QUERIES[*q - 1]).collect(),
        };
        texts
            .into_iter()
            .flat_map(|sql| {
                sql.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .map(str::to_ascii_lowercase)
            })
            .chain(variant_sql.values().flat_map(|sql| {
                sql.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .map(str::to_ascii_lowercase)
            }))
            .collect::<BTreeSet<_>>()
    });
    let ipc = env::var_os("TPCH_IPC_DIR");
    let tables = if let Some(dir) = ipc.as_ref() {
        tpch::load_ipc(std::path::Path::new(&dir), partitions, columns.as_ref())?
    } else {
        tpch::generate_columns(scale, partitions, 8192, columns.as_ref())
    };
    eprintln!(
        "{} SF {scale} in {:.0} ms: {}",
        if ipc.is_some() {
            "loaded IPC"
        } else {
            "generated"
        },
        ms(start),
        tables
            .iter()
            .map(|t| format!("{}={}", t.name, t.rows()))
            .collect::<Vec<_>>()
            .join(" ")
    );

    println!(
        "| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let mut totals: BTreeMap<String, usize> = BTreeMap::new();
    let mut details: BTreeMap<String, BTreeMap<String, BTreeSet<usize>>> = BTreeMap::new();
    let mut prepared = BTreeMap::new();
    let mut failures = 0;
    let mut settle = std::time::Duration::from_secs(
        env::var("TPCH_SETTLE_S").map_or(Ok(0), |s| s.trim().parse())?,
    );
    for &(n, variant) in &selected {
        let key = (n, variant);
        let ordinal = occurrences.entry(key).or_default();
        *ordinal += 1;
        let cold = sequence && *ordinal == 1;
        let cost_model = if cold { &first } else { &steady };
        let options = if measured_placement {
            options.clone().with_query_cost_model(cost_model.clone())
        } else {
            options.clone()
        };
        // TPCH_SQL_FILE replaces every selected query's SQL (one ad hoc
        // statement on the same data and options, still checked against
        // DataFusion); the row is labeled with the query number given.
        let sql = match variant_sql.get(&key) {
            Some(sql) => sql.as_str(),
            None => custom.as_deref().unwrap_or(tpch::QUERIES[n - 1]),
        };
        // One untimed run each first: kernel compilation and first-touch
        // costs are not what this report measures.
        let cpu_ctx = context(&tables, partitions, None)?;
        if !sequence {
            tpch::run(&cpu_ctx, sql).await?;
        }
        // Tables near the size of memory are compressed while loading, and
        // the first seconds of queries pay for it, on either engine. Let the
        // same time pass before the first changed literal whatever the runs
        // before it took; the changed query itself stays unseen.
        if variant > 0 && !settle.is_zero() {
            let start = Instant::now();
            if idle_settle {
                tokio::time::sleep(settle).await;
            } else {
                while start.elapsed() < settle {
                    tpch::run(&cpu_ctx, tpch::QUERIES[n - 1]).await?;
                }
            }
            eprintln!("settle_ms={:.3}", ms(start));
            settle = std::time::Duration::ZERO;
        }
        let start = Instant::now();
        let expected = tpch::run(&cpu_ctx, sql).await?;
        let cpu_ms = ms(start);
        let cpu_plan_ms = expected.plan_ms;
        // Capture an unexecuted plan before dynamic filter state can change.
        let cost_plan = if measured_placement {
            // Match the logical rewrites and batch policy seen by CubeRule.
            // The unmodified reference context remains the correctness oracle.
            let native = options
                .clone()
                .with_placement_mode(cuberel::datafusion::PlacementMode::CpuOnly);
            context(&tables, partitions, Some(native))?
                .sql(sql)
                .await?
                .create_physical_plan()
                .await?
        } else {
            expected.plan.clone()
        };
        let cost_key = measured_placement
            .then(|| cost_model.prepare(&cost_plan))
            .flatten();
        let cost_known = measured_placement && cost_model.choice(&cost_plan).is_some();
        let expected = tpch::canonical(&expected.plan, &expected.batches);
        let device_ctx = context(&tables, partitions, Some(options.clone()))?;
        if !sequence {
            tpch::run(&device_ctx, sql).await?;
        }
        let counters = || {
            let i = cache.as_ref().map(|c| c.stats()).unwrap_or_default();
            let b = build_cache.as_ref().map(|c| c.stats()).unwrap_or_default();
            let r = result_cache.as_ref().map(|c| c.stats()).unwrap_or_default();
            (
                [i.hits, b.hits, r.hits],
                [i.misses, b.misses, r.misses],
                [i.bytes, b.host_bytes, b.device_bytes, r.host_bytes],
            )
        };
        let before = counters();
        let start = Instant::now();
        let mut profile = None;
        let actual = if profile_dir.is_some() {
            let query = cuberel::datafusion::ProfiledQuery::plan(&device_ctx, sql).await?;
            let plan_ms = ms(start);
            query.analyze().await.map(|run| {
                profile = Some(run.profile);
                tpch::Run {
                    plan: run.plan,
                    batches: run.batches,
                    plan_ms,
                }
            })
        } else if env::var_os("TPCH_PREPARED_SNAPSHOT").is_some() {
            // Replan when moving from first to steady or after calibration.
            if measured_placement && *ordinal == 2 {
                prepared.remove(&key);
            }
            if let std::collections::btree_map::Entry::Vacant(entry) = prepared.entry(key) {
                entry.insert(cuberel::datafusion::SnapshotQuery::prepare(&device_ctx, sql).await?);
            }
            if let Some(query) = prepared.get(&key).and_then(|q| q.as_ref()) {
                let plan = query.execution_plan()?;
                let plan_ms = ms(start);
                let batches =
                    datafusion::physical_plan::collect(plan.clone(), query.task_context()).await?;
                Ok(tpch::Run {
                    plan,
                    batches,
                    plan_ms,
                })
            } else {
                tpch::run(&device_ctx, sql).await
            }
        } else {
            tpch::run(&device_ctx, sql).await
        };
        let device_ms = ms(start);
        let after = counters();
        let actual = match actual {
            Ok(actual) => actual,
            Err(e) => {
                failures += 1;
                println!(
                    "| Q{n} | error: {} | {cpu_ms:.1} | | | | | |",
                    e.to_string().replace('|', "/")
                );
                continue;
            }
        };
        let result = match tpch::first_difference(
            &expected,
            &tpch::canonical(&actual.plan, &actual.batches),
        ) {
            None => format!("ok ({} rows)", expected.len() - 1),
            Some(diff) => {
                failures += 1;
                eprintln!("Q{n} differs: {diff}");
                "DIFF".into()
            }
        };
        let c = tpch::coverage(&actual.plan, &options)?;
        if cpu_placement {
            let stats = resources.snapshot();
            if !c.device_nodes.is_empty()
                || stats.completed_requests != 0
                || stats.peak_device_bytes != 0
            {
                return Err(format!("Q{n}: --cpu-placement used the device").into());
            }
        }
        if sequence {
            let delta = |a: [u64; 3], b: [u64; 3]| std::array::from_fn::<_, 3, _>(|i| a[i] - b[i]);
            let peak = resources.snapshot();
            eprintln!(
                "sample {}",
                serde_json::json!({
                    "q": n,"variant": variant,"run": *ordinal,"cpu_ms":cpu_ms,"adapter_ms":device_ms,
                    "cpu_plan_ms":cpu_plan_ms,"adapter_plan_ms":actual.plan_ms,
                    "prepared": prepared.get(&key).is_some_and(|q| q.is_some()),
                    "hits":delta(after.0,before.0),"misses":delta(after.1,before.1),"cache_bytes":after.2,
                    "peak_host":peak.peak_host_bytes,"peak_device":peak.peak_device_bytes,
                    "phase":if cold {"first"}else{"repeat"},"ok":result.starts_with("ok"),
                    "choice":prepared.get(&key).and_then(Option::as_ref)
                        .and_then(|query| query.applied_choice(cost_model))
                        .or_else(|| cost_model.applied_choice(&actual.plan))
                        .map(|c| format!("{:?}", c.placement)),
                })
            );
        }
        if let (Some(dir), Some(profile)) = (&profile_dir, profile) {
            profile.write_new(dir.join(format!("q{n:02}v{variant}-{}.json", *ordinal)))?;
        }
        if let Some(dir) = &results_dir
            && result.starts_with("ok")
        {
            let name = if variant == 0 {
                format!("q{n:02}-{}.json", *ordinal)
            } else {
                format!("q{n:02}v{variant}-{}.json", *ordinal)
            };
            let file = std::fs::File::create_new(dir.join(name))?;
            serde_json::to_writer(file, &expected)?;
        }
        if measured_placement && !cost_known && result.starts_with("ok") && cold {
            if let Some(key) = &cost_key {
                cost_model.record_key(key, &[(cpu_ms * 1e6) as u64], &[(device_ms * 1e6) as u64]);
            }
        } else if measured_placement && !cost_known && result.starts_with("ok") {
            let (cpu, adapter) = calibration.entry(key).or_default();
            cpu.push((cpu_ms * 1e6) as u64);
            adapter.push((device_ms * 1e6) as u64);
            if cpu.len() == 3
                && cost_key
                    .as_ref()
                    .is_some_and(|key| cost_model.record_key(key, cpu, adapter))
            {
                prepared.remove(&key);
                eprintln!(
                    "Q{n} measured placement {:?}",
                    cost_model.choice(&cost_plan).unwrap()
                );
            }
        }
        for (code, count) in &c.rejections {
            *totals.entry(code.clone()).or_default() += count;
        }
        for (code, texts) in &c.rejection_details {
            for text in texts {
                details
                    .entry(code.clone())
                    .or_default()
                    .entry(text.clone())
                    .or_default()
                    .insert(n);
            }
        }
        let nodes = c
            .device_nodes
            .iter()
            .map(|(name, count)| format!("{name}×{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        let rejections = c
            .rejections
            .iter()
            .map(|(code, count)| format!("{code}×{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "| Q{n} | {result} | {cpu_ms:.1} | {device_ms:.1} | {} | {} | {} / {} | {} |",
            if nodes.is_empty() {
                "—".into()
            } else {
                nodes
            },
            c.cpu_operators,
            c.device_input_rows,
            c.scanned_rows,
            if rejections.is_empty() {
                "—".into()
            } else {
                rejections
            },
        );
        if metrics {
            // The controller is shared across warmups and queries in this process.
            eprintln!(
                "process peak_host_bytes={}",
                resources.snapshot().peak_host_bytes
            );
            if let Some(cache) = &build_cache {
                eprintln!("build cache {:?}", cache.stats());
            }
            if let Some(cache) = &result_cache {
                eprintln!("result cache {:?}", cache.stats());
            }
            eprintln!(
                "Q{n} metrics:\n{}",
                ::datafusion::physical_plan::display::DisplayableExecutionPlan::with_metrics(
                    actual.plan.as_ref()
                )
                .indent(true)
            );
        }
        if plans {
            eprintln!("Q{n} plan:\n{}", tpch::indent(&actual.plan));
            for decision in &c.cpu_decisions {
                eprintln!("  CPU {decision}");
            }
        }
    }
    println!();
    println!("| rejection code | candidates | detail (queries) |");
    println!("|---|---|---|");
    let mut totals: Vec<_> = totals.into_iter().collect();
    totals.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (code, count) in totals {
        let mut texts: Vec<_> = details
            .remove(&code)
            .unwrap_or_default()
            .into_iter()
            .collect();
        // Most widespread details first.
        texts.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
        let shown = texts.len().min(6);
        let mut cell = texts[..shown]
            .iter()
            .map(|(text, queries)| {
                let text: String = text.chars().take(100).collect();
                let queries: Vec<_> = queries.iter().map(|q| format!("Q{q}")).collect();
                format!("{} ({})", text.replace('|', "/"), queries.join(" "))
            })
            .collect::<Vec<_>>()
            .join("<br>");
        if texts.len() > shown {
            cell.push_str(&format!("<br>… {} more", texts.len() - shown));
        }
        println!("| {code} | {count} | {cell} |");
    }
    if let Some(cache) = &cache {
        eprintln!("input_cache={:?}", cache.stats());
    }
    if failures > 0 {
        return Err(format!("{failures} queries failed or differed").into());
    }
    Ok(())
}
