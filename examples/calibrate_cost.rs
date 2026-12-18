//! Calibration samples for the placement cost model
//! (`docs/roadmap-2026-12.md`, 阶段 3): synthetic GROUP BY and hash join
//! micro queries timed with the operator on the device and on CPU.
//!
//! ```sh
//! cargo run --release --locked --all-features --example calibrate_cost -- metal [partitions] [samples]
//! ```
//!
//! `benchmarks/compare/calibrate.py` runs this and fits the coefficients.
//! Each case runs the same physical plan shape twice, once with the operator
//! class placed on the device (every threshold off) and once with it on CPU,
//! alternating samples after one warmup each; only `collect` is timed. The
//! throughput preset applies otherwise, with the TPC-H harness's 1 GiB host
//! and device limits and no caches, so every sample is a
//! cache miss like a changed-literal first run. One JSON line per case on
//! stdout: the operator, its features and the median milliseconds per side.
//!
//! - `group`: `SELECT k, <aggregates> FROM g GROUP BY k` over `rows` rows
//!   with keys uniform in `[0, groups)`, for a light aggregate list and for
//!   TPC-H Q1's eight aggregates over decimals.
//! - `join`: `SELECT f.v, d.w FROM f JOIN d ON f.k = d.k WHERE d.x < s` over
//!   `probe` fact rows with keys uniform in `[0, build)` and `build`
//!   dimension rows with unique keys, of which the filter keeps `s` percent.
//!   DataFusion picks `CollectLeft` or `Partitioned` by size; the mode is
//!   reported.
//! - `semi`: the same tables as `join`, `f.k IN (SELECT d.k ...)` and
//!   `NOT EXISTS (...)` with the same filter on `d`. DataFusion builds on
//!   the smaller side (`Left*` builds `f`, `Right*` builds `d`); the join
//!   type and mode are reported.
//! - `global`: `SELECT <aggregates> FROM f JOIN d ...` with the join on CPU:
//!   a global aggregate over a streamed input (one reading a table snapshot
//!   is cached across queries and not covered).
//!
//! A fourth argument limits the run to some of `group,join,semi,global`.
use cubecl::Device;
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, SharedLimits, SharedResources, register},
};
use datafusion::{
    arrow::{
        array::{Decimal128Array, Int32Array, Int64Array},
        datatypes::{Field, Schema},
        record_batch::RecordBatch,
    },
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{env, error::Error, sync::Arc, time::Instant};

const BATCH: usize = 8192;

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ seed;
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

/// `columns` split into `BATCH`-row batches dealt round-robin to partitions.
fn table(
    columns: Vec<(&str, Arc<dyn datafusion::arrow::array::Array>)>,
    partitions: usize,
) -> Result<MemTable, Box<dyn Error>> {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, a)| Field::new(*n, a.data_type().clone(), false))
            .collect::<Vec<_>>(),
    ));
    let all = RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.1).collect())?;
    let mut parts = vec![Vec::new(); partitions];
    for (i, start) in (0..all.num_rows()).step_by(BATCH).enumerate() {
        parts[i % partitions].push(all.slice(start, BATCH.min(all.num_rows() - start)));
    }
    Ok(MemTable::try_new(schema, parts)?)
}

fn keys(rows: usize, range: u64, seed: u64) -> Arc<Int64Array> {
    let mut next = rng(seed);
    Arc::new(Int64Array::from_iter_values(
        (0..rows).map(|_| (next() % range) as i64),
    ))
}

fn values(rows: usize, seed: u64) -> Arc<Int64Array> {
    let mut next = rng(seed);
    Arc::new(Int64Array::from_iter_values(
        (0..rows).map(|_| (next() % 100_000) as i64),
    ))
}

/// Decimal(15, 2) values in `[0, max)` hundredths.
fn decimals(rows: usize, max: u64, seed: u64) -> Arc<Decimal128Array> {
    let mut next = rng(seed);
    Arc::new(
        Decimal128Array::from_iter_values((0..rows).map(|_| (next() % max) as i128))
            .with_precision_and_scale(15, 2)
            .unwrap(),
    )
}

/// GROUP BY aggregate lists: a light one, and TPC-H Q1's decimal arithmetic.
const GROUP_AGGREGATES: [(usize, &str); 2] = [
    (2, "sum(v), count(*)"),
    (
        8,
        "sum(p), sum(p * (1 - d)), sum(p * (1 - d) * (1 + d)), avg(p), avg(d), \
         avg(v), min(v), count(*)",
    ),
];

fn context(
    options: AdapterOptions,
    partitions: usize,
    tables: &[(&str, Arc<MemTable>)],
) -> Result<SessionContext, Box<dyn Error>> {
    let config = SessionConfig::new().with_target_partitions(partitions);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            options,
        )
        .build(),
    );
    for (name, t) in tables {
        ctx.register_table(*name, t.clone())?;
    }
    Ok(ctx)
}

async fn plan(ctx: &SessionContext, sql: &str) -> Result<Arc<dyn ExecutionPlan>, Box<dyn Error>> {
    Ok(ctx.sql(sql).await?.create_physical_plan().await?)
}

async fn time(ctx: &SessionContext, sql: &str) -> Result<(f64, usize), Box<dyn Error>> {
    let p = plan(ctx, sql).await?;
    let start = Instant::now();
    let out = collect(p, ctx.task_ctx()).await?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    Ok((ms, out.iter().map(RecordBatch::num_rows).sum()))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median ms per side over `samples`, alternating, after one warmup each.
async fn measure(
    device: &SessionContext,
    cpu: &SessionContext,
    sql: &dyn Fn(usize) -> String,
    samples: usize,
) -> Result<(f64, f64, usize), Box<dyn Error>> {
    time(device, &sql(0)).await?;
    time(cpu, &sql(0)).await?;
    let (mut d, mut c) = (Vec::new(), Vec::new());
    let mut rows = 0;
    for i in 1..=samples {
        let (ms, n) = time(device, &sql(i)).await?;
        d.push(ms);
        let (ms, m) = time(cpu, &sql(i)).await?;
        assert_eq!(n, m, "device and CPU row counts differ: {}", sql(i));
        c.push(ms);
        rows = n;
    }
    Ok((median(d), median(c), rows))
}

/// The build size of the `global` cases: a `CollectLeft` join on CPU.
const GLOBAL_BUILD: usize = 1_000;

/// The kind of the plan's only hash join, from its display.
fn join_type(shown: &str) -> Option<&str> {
    let at = shown.find("join_type=")? + "join_type=".len();
    let rest = &shown[at..];
    Some(&rest[..rest.find(|c: char| !c.is_ascii_alphanumeric())?])
}

async fn semi(
    on: &SessionContext,
    off: &SessionContext,
    probe: usize,
    build: usize,
    partitions: usize,
    samples: usize,
) -> Result<(), Box<dyn Error>> {
    for (outer, anti) in [(false, false), (false, true), (true, false), (true, true)] {
        for percent in [100, 5] {
            let not = if anti { "NOT " } else { "" };
            // `outer`: the subquery reads `f` and the outer query reads
            // `d`, which DataFusion builds (`Left*`).
            let sql = move |i: usize| {
                let i = i + 1;
                if outer {
                    format!(
                        "SELECT d.w FROM d WHERE d.x < {percent} AND {not}EXISTS \
                         (SELECT 1 FROM f WHERE f.k = d.k AND f.v > -{i})"
                    )
                } else {
                    format!(
                        "SELECT f.v FROM f WHERE {not}EXISTS \
                         (SELECT 1 FROM d WHERE d.k = f.k AND d.x < {percent} AND d.w > -{i})"
                    )
                }
            };
            let shown = displayable(plan(on, &sql(0)).await?.as_ref())
                .indent(true)
                .to_string();
            let kind = join_type(&shown).unwrap_or_default().to_string();
            if !shown.contains("CubeHashJoinExec") {
                eprintln!("semi probe={probe} build={build} {kind}: not placed");
                continue;
            }
            let cpu_plan = displayable(plan(off, &sql(0)).await?.as_ref())
                .indent(true)
                .to_string();
            let mode = if cpu_plan.contains("mode=Partitioned") {
                "partitioned"
            } else {
                "collect_left"
            };
            let kept = build * percent / 100;
            // DataFusion builds the left input: the outer query's table for
            // `Left*`, the subquery's for `Right*`.
            let (probe_rows, build_rows) = match (outer, kind.starts_with("Left")) {
                (false, false) | (true, true) => (probe, kept),
                (false, true) | (true, false) => (kept, probe),
            };
            let (dm, cm, out) = match measure(on, off, &sql, samples).await {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("semi probe={probe} build={build} {kind}: {e}");
                    continue;
                }
            };
            println!(
                "{}",
                serde_json::json!({"op":"semi","join_type":kind,"mode":mode,
                    "probe":probe_rows,"kept_build":build_rows,"out":out,
                    "partitions":partitions,"device_ms":dm,"cpu_ms":cm})
            );
        }
    }
    Ok(())
}

const GLOBAL_AGGREGATES: [(usize, &str); 2] = [
    (2, "sum(f.v), count(*)"),
    (
        6,
        "sum(f.v), min(f.v), max(f.v), avg(f.v), \
         sum(CASE WHEN d.x < 50 THEN d.w ELSE 0 END), count(*)",
    ),
];

async fn global(
    on: &SessionContext,
    off: &SessionContext,
    probe: usize,
    partitions: usize,
    samples: usize,
) -> Result<(), Box<dyn Error>> {
    for percent in [100, 20, 2] {
        for (aggregates, list) in GLOBAL_AGGREGATES {
            let sql = move |i: usize| {
                format!(
                    "SELECT {list} FROM f JOIN d ON f.k = d.k WHERE d.x < {percent} AND d.w > -{}",
                    i + 1
                )
            };
            let shown = displayable(plan(on, &sql(0)).await?.as_ref())
                .indent(true)
                .to_string();
            if !shown.contains("CubeAggregateExec") || shown.contains("CubeHashJoinExec") {
                eprintln!("global probe={probe} percent={percent}: not placed\n{shown}");
                continue;
            }
            let (dm, cm, _) = measure(on, off, &sql, samples).await?;
            println!(
                "{}",
                serde_json::json!({"op":"global","rows":probe * percent / 100,
                    "aggregates":aggregates,"partitions":partitions,
                    "device_ms":dm,"cpu_ms":cm})
            );
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let device = match args.get(1).map(String::as_str) {
        Some("metal") => Device::metal(Default::default())?,
        Some("cpu") => Device::cpu()?,
        _ => return Err("usage: calibrate_cost metal|cpu [partitions] [samples]".into()),
    };
    let partitions: usize = args.get(2).map_or(Ok(8), |s| s.parse())?;
    let samples: usize = args.get(3).map_or(Ok(5), |s| s.parse())?;
    let ops = args.get(4).map_or("group,join,semi,global", String::as_str);
    let run = |op: &str| ops.split(',').any(|o| o == op);
    let executor = Executor::new(device.client())?;
    // The TPC-H harness limits (benchmarks/compare/bench.py).
    let resources = SharedResources::new(SharedLimits {
        max_host_bytes: 1 << 30,
        max_device_bytes: 1 << 30,
        ..Default::default()
    });
    let base = || {
        AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
            .with_min_device_rows(0)
            .with_row_fragment_placement(Placement::Cpu)
            // Place by the class switches below, not by the model calibrated here.
            .with_cost_model(None)
    };

    let group_rows: Vec<usize> = vec![1 << 18, 1 << 20, 4 << 20, 16 << 20, 32 << 20];
    let group_counts: Vec<u64> = vec![1 << 10, 1 << 13, 1 << 16, 1 << 18, 1 << 20, 1 << 22];
    for &rows in group_rows.iter().filter(|_| run("group")) {
        for &groups in &group_counts {
            if groups as usize > rows {
                continue;
            }
            let g = Arc::new(table(
                vec![
                    ("k", keys(rows, groups, 1)),
                    ("v", values(rows, 2)),
                    ("p", decimals(rows, 100_000, 6)),
                    ("d", decimals(rows, 11, 7)),
                ],
                partitions,
            )?);
            let tables = [("g", g)];
            let on = context(
                base()
                    .with_group_aggregate_placement(Placement::Device)
                    .with_join_placement(Placement::Cpu)
                    .with_max_device_groups(0),
                partitions,
                &tables,
            )?;
            let off = context(
                base()
                    .with_group_aggregate_placement(Placement::Cpu)
                    .with_join_placement(Placement::Cpu),
                partitions,
                &tables,
            )?;
            for (aggregates, list) in GROUP_AGGREGATES {
                // The literal changes per sample; it never filters a row.
                let sql =
                    |i: usize| format!("SELECT k, {list} FROM g WHERE v > -{} GROUP BY k", i + 1);
                let shown = displayable(plan(&on, &sql(0)).await?.as_ref())
                    .indent(true)
                    .to_string();
                if !shown.contains("CubeGroupAggregateExec") {
                    eprintln!("group rows={rows} groups={groups}: not placed\n{shown}");
                    continue;
                }
                // A case the shared limits cannot admit is skipped, as the
                // plan-time budget would keep it on CPU.
                let (d, c, out) = match measure(&on, &off, &sql, samples).await {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("group rows={rows} groups={groups} aggregates={aggregates}: {e}");
                        continue;
                    }
                };
                println!(
                    "{}",
                    serde_json::json!({"op":"group","rows":rows,"groups":groups,
                        "aggregates":aggregates,"out":out,"partitions":partitions,
                        "device_ms":d,"cpu_ms":c})
                );
            }
        }
    }

    let probes: Vec<usize> = vec![1 << 18, 1 << 21, 1 << 24];
    // DataFusion collects builds up to 1 MB / 128K rows (the first four).
    let builds: Vec<usize> = vec![25, 1_000, 10_000, 40_000, 300_000, 2_000_000, 8_000_000];
    for &probe in &probes {
        for &build in &builds {
            let f = Arc::new(table(
                vec![("k", keys(probe, build as u64, 3)), ("v", values(probe, 4))],
                partitions,
            )?);
            let d = Arc::new(table(
                vec![
                    (
                        "k",
                        Arc::new(Int64Array::from_iter_values(0..build as i64)) as _,
                    ),
                    ("w", values(build, 5)),
                    (
                        "x",
                        Arc::new(Int32Array::from_iter_values(
                            (0..build).map(|i| (i * 37 % 100) as i32),
                        )) as _,
                    ),
                ],
                partitions,
            )?);
            let tables = [("f", f), ("d", d)];
            let on = context(
                base()
                    .with_group_aggregate_placement(Placement::Cpu)
                    .with_join_placement(Placement::Device)
                    .with_partitioned_joins(true)
                    .with_scan_semi_joins(true),
                partitions,
                &tables,
            )?;
            let off = context(
                base()
                    .with_group_aggregate_placement(Placement::Cpu)
                    .with_join_placement(Placement::Cpu)
                    // Keeps global aggregates (`global`) on CPU too.
                    .with_min_device_rows(u64::MAX),
                partitions,
                &tables,
            )?;
            if run("semi") {
                semi(&on, &off, probe, build, partitions, samples).await?;
            }
            if run("global") && build == GLOBAL_BUILD {
                let on = context(
                    base()
                        .with_group_aggregate_placement(Placement::Cpu)
                        .with_join_placement(Placement::Cpu),
                    partitions,
                    &tables,
                )?;
                global(&on, &off, probe, partitions, samples).await?;
            }
            if !run("join") {
                continue;
            }
            for percent in [100, 5] {
                // `x` never exceeds 99, so the extra term changes the
                // literal without changing the rows.
                let sql = move |i: usize| {
                    format!(
                        "SELECT f.v, d.w FROM f JOIN d ON f.k = d.k WHERE d.x < {percent} AND d.w > -{}",
                        i + 1
                    )
                };
                let shown = displayable(plan(&on, &sql(0)).await?.as_ref())
                    .indent(true)
                    .to_string();
                if !shown.contains("CubeHashJoinExec") {
                    eprintln!("join probe={probe} build={build}: not placed\n{shown}");
                    continue;
                }
                let mode = if shown.contains("mode=Partitioned")
                    || displayable(plan(&off, &sql(0)).await?.as_ref())
                        .indent(true)
                        .to_string()
                        .contains("mode=Partitioned")
                {
                    "partitioned"
                } else {
                    "collect_left"
                };
                let (dm, cm, out) = measure(&on, &off, &sql, samples).await?;
                println!(
                    "{}",
                    serde_json::json!({"op":"join","mode":mode,"probe":probe,"build":build,
                        "kept_build":build * percent / 100,"out":out,"partitions":partitions,
                        "device_ms":dm,"cpu_ms":cm})
                );
            }
        }
    }
    Ok(())
}
