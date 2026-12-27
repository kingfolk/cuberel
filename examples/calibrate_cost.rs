//! Calibration samples for the placement cost model
//! (`docs/experiments/roadmap-2026-12.md`, 阶段 3): synthetic GROUP BY and hash join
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
//! cache miss like a changed-literal first run. Aggregates over a table
//! snapshot are also timed with an input cache that holds all of their
//! input (`resident_ms`), and on the CPU over the same rows in a Parquet file,
//! whose cached columns take only the bytes they need (`narrow_ms`). A GROUP
//! BY's device reads that file's columns too, as large tables are read, not
//! small batches in memory. One JSON line per case on
//! stdout: the operator, its features and the median milliseconds per side.
//! `aggregates` counts SQL aggregates, `device_aggregates` the device ones
//! they compile to.
//!
//! - `group`: `SELECT k, <aggregates> FROM g WHERE v < x GROUP BY k` over
//!   `rows` rows with keys uniform in `[0, groups)`, of which the filter passes
//!   `kept`, for light aggregate lists and for eight like TPC-H Q1's; also with
//!   a key that is a long string (`strings`), where both sides read the file:
//!   the strings of a table in memory lie in another order than its rows, and
//!   the CPU then waits for memory in every row.
//! - `join`: `SELECT f.v, d.w FROM f JOIN d ON f.k = d.k WHERE d.x < s` over
//!   `probe` fact rows with keys uniform in `[0, build)` and `build`
//!   dimension rows with unique keys, of which the filter keeps `s` percent.
//!   DataFusion picks `CollectLeft` or `Partitioned` by size; the mode is
//!   reported.
//! - `outer`: the same tables, `d LEFT JOIN f` with a filter on `f`, and
//!   `f LEFT JOIN d` with one on `d`. DataFusion builds `d` in both (`Left`
//!   and `Right`).
//! - `semi`: the same tables as `join`, `f.k IN (SELECT d.k ...)` and
//!   `NOT EXISTS (...)` with the same filter on `d`. DataFusion builds on
//!   the smaller side (`Left*` builds `f`, `Right*` builds `d`); the join
//!   type and mode are reported.
//! - `global`: `SELECT <aggregates> FROM f JOIN d ...` with the join on CPU:
//!   a global aggregate over a streamed input.
//! - `snapshot`: global aggregates over `rows` rows of a table, reading one
//!   to four columns with and without filters.
//! - `star`: aggregates over the joins of `rows` rows of a table with one or
//!   three small ones, each with a filter that keeps `s` percent of the rows,
//!   grouped by a column of each, some with a filter on the large table too.
//!   `looked` counts the keys looked up when a row that the filter or one join
//!   drops is not looked up in the next, and `kept` the rows aggregated. Both
//!   sides run the joins and the aggregate as one operator, over the columns of
//!   a Parquet file: small batches in memory take the CPU a third longer.
//!
//! A fourth argument limits the run to some of
//! `group,join,outer,semi,global,snapshot,star`, or to `strings`, the cases of
//! `group` with such a key, and a fifth `group` to some numbers of groups.
use cubecl::Device;
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, ColumnCache, InputCache, Placement, SharedLimits, SharedResources,
        register, register_parquet,
    },
};
use datafusion::{
    arrow::{
        array::{Decimal128Array, Int32Array, Int64Array, StringViewArray, UInt32Array},
        compute::take,
        datatypes::{Field, Schema},
        record_batch::RecordBatch,
    },
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    parquet::{arrow::ArrowWriter, file::properties::WriterProperties},
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{env, error::Error, sync::Arc, time::Instant};

const BATCH: usize = 8192;
/// Groups up to which a table is stored for its aggregates.
const NARROW_GROUPS: u64 = 1024;

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ seed;
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

fn table(
    columns: Vec<(&str, Arc<dyn datafusion::arrow::array::Array>)>,
    partitions: usize,
) -> Result<MemTable, Box<dyn Error>> {
    dealt(&together(columns)?, partitions)
}

fn together(
    columns: Vec<(&str, Arc<dyn datafusion::arrow::array::Array>)>,
) -> Result<RecordBatch, Box<dyn Error>> {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, a)| Field::new(*n, a.data_type().clone(), false))
            .collect::<Vec<_>>(),
    ));
    let columns = columns.into_iter().map(|c| c.1).collect();
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// `all` split into `BATCH`-row batches dealt round-robin to partitions.
fn dealt(all: &RecordBatch, partitions: usize) -> Result<MemTable, Box<dyn Error>> {
    let mut parts = vec![Vec::new(); partitions];
    for (i, start) in (0..all.num_rows()).step_by(BATCH).enumerate() {
        parts[i % partitions].push(all.slice(start, BATCH.min(all.num_rows() - start)));
    }
    Ok(MemTable::try_new(all.schema(), parts)?)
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
const GROUP_AGGREGATES: [(usize, &str); 3] = [
    (1, "sum(p)"),
    (2, "sum(v), count(*)"),
    (
        8,
        "sum(p), sum(p * (1 - d)), sum(p * (1 - d) * (1 + d)), avg(p), avg(d), \
         sum(v), min(v), count(*)",
    ),
];

/// Percent of the rows that the filter below a GROUP BY passes.
const GROUP_PASSING: [usize; 3] = [100, 30, 5];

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

/// The columns of `g` in a Parquet file, removed when this is dropped, and in
/// memory once a session read them.
struct Stored(std::path::PathBuf, ColumnCache);

impl Stored {
    fn write(g: &RecordBatch) -> Result<Self, Box<dyn Error>> {
        let name = format!("cuberel-calibrate-{}.parquet", std::process::id());
        let file = Self(env::temp_dir().join(name), ColumnCache::new(8 << 30));
        let properties = WriterProperties::builder()
            .set_compression(datafusion::parquet::basic::Compression::UNCOMPRESSED)
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(&file.0)?,
            g.schema(),
            Some(properties),
        )?;
        writer.write(g)?;
        writer.close()?;
        Ok(file)
    }

    async fn context(
        &self,
        options: AdapterOptions,
        partitions: usize,
    ) -> Result<SessionContext, Box<dyn Error>> {
        let ctx = context(options, partitions, &[])?;
        let path = self.0.to_str().ok_or("a path that is no text")?;
        register_parquet(&ctx, "g", path, &self.1).await?;
        Ok(ctx)
    }
}

impl Drop for Stored {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The milliseconds of `sql`, when it is one pass over columns kept narrow.
async fn narrow(
    ctx: &SessionContext,
    sql: &dyn Fn(usize) -> String,
    samples: usize,
) -> Result<Option<f64>, Box<dyn Error>> {
    let plan = plan(ctx, &sql(0)).await?;
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    if !shown.contains("FusedAggregateExec") || !shown.contains(", narrow") {
        eprintln!("not one pass over narrow columns: {}", sql(0));
        return Ok(None);
    }
    let ([ms], _) = measure_all([ctx], sql, samples).await?;
    Ok(Some(ms))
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
async fn measure_all<const N: usize>(
    sides: [&SessionContext; N],
    sql: &dyn Fn(usize) -> String,
    samples: usize,
) -> Result<([f64; N], usize), Box<dyn Error>> {
    for side in sides {
        time(side, &sql(0)).await?;
    }
    let mut times = [const { Vec::new() }; N];
    let mut rows = 0;
    for i in 1..=samples {
        let mut found = None;
        for (side, times) in sides.iter().zip(&mut times) {
            let (ms, n) = time(side, &sql(i)).await?;
            times.push(ms);
            rows = *found.get_or_insert(n);
            assert_eq!(n, rows, "row counts differ: {}", sql(i));
        }
    }
    Ok((times.map(median), rows))
}

async fn measure(
    device: &SessionContext,
    cpu: &SessionContext,
    sql: &dyn Fn(usize) -> String,
    samples: usize,
) -> Result<(f64, f64, usize), Box<dyn Error>> {
    let ([d, c], rows) = measure_all([device, cpu], sql, samples).await?;
    Ok((d, c, rows))
}

/// The device aggregates of the plan's only device aggregate, from its
/// display.
fn device_aggregates(shown: &str) -> usize {
    let at = shown.find(", aggregates=").expect("a device aggregate") + ", aggregates=".len();
    let rest = &shown[at..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().unwrap()
}

/// Global aggregates over `g`: SQL aggregates, columns read, comparisons and
/// arithmetic operations (as `Workload` in src/datafusion/cost.rs counts
/// them), list, filter.
const SNAPSHOT_AGGREGATES: [(usize, usize, usize, &str, &str); 6] = [
    (1, 1, 0, "sum(p)", "true"),
    (1, 2, 1, "sum(p)", "t < 5000"),
    (1, 2, 2, "sum(p * (1 - d))", "true"),
    // TPC-H Q6.
    (
        1,
        4,
        6,
        "sum(p * d)",
        "t >= 1000 AND t < 2500 AND d BETWEEN 0.05 AND 0.07 AND q < 24",
    ),
    (3, 2, 0, "sum(p), sum(q), count(*)", "true"),
    (
        6,
        4,
        3,
        "sum(p), avg(q), min(d), max(p), sum(p * (1 - d)), count(*)",
        "t < 9000",
    ),
];

/// Rows of the small tables `d0`, `d1` and `d2` of the `star` cases, and the
/// values of their columns to group by.
const STAR_BUILDS: [(usize, usize); 3] = [(2_500, 7), (40_000, 25), (400_000, 5)];

/// Aggregates of the `star` cases, and the columns of the large table they read.
const STAR_AGGREGATES: [(usize, usize, &str); 2] = [
    (1, 1, "sum(p)"),
    (4, 2, "sum(p), sum(p - q), min(q), count(*)"),
];

/// Filters of the `star` cases on the large table: the columns they read that
/// nothing else does, and the part of the rows that pass.
const STAR_FILTERS: [(usize, f64, &str); 3] = [
    (0, 1.0, ""),
    (1, 0.3, " AND g.t < 30"),
    (2, 0.05, " AND g.t BETWEEN 10 AND 19 AND g.u < 25"),
];

async fn star(
    base: &dyn Fn() -> AdapterOptions,
    cached: &dyn Fn(AdapterOptions) -> AdapterOptions,
    rows: usize,
    partitions: usize,
    samples: usize,
) -> Result<(), Box<dyn Error>> {
    let ints = |rows: usize, range: usize, seed| -> Arc<Int32Array> {
        let mut next = rng(seed);
        Arc::new(Int32Array::from_iter_values(
            (0..rows).map(|_| (next() % range as u64) as i32),
        ))
    };
    let names = [("k0", "d0"), ("k1", "d1"), ("k2", "d2")];
    let mut columns = vec![
        ("p", ints(rows, 100_000, 6) as _),
        ("q", ints(rows, 5_000, 8) as _),
        ("t", ints(rows, 100, 9) as _),
        ("u", ints(rows, 50, 10) as _),
    ];
    let mut tables = vec![];
    for (i, ((key, name), (build, groups))) in names.into_iter().zip(STAR_BUILDS).enumerate() {
        columns.push((key, ints(rows, build, 20 + i as u64) as _));
        let of = |f: &dyn Fn(usize) -> usize| -> Arc<Int32Array> {
            Arc::new(Int32Array::from_iter_values(
                (0..build).map(|i| f(i) as i32),
            ))
        };
        let columns: Vec<(&str, Arc<dyn datafusion::arrow::array::Array>)> = vec![
            ("id", of(&|i| i)),
            ("x", of(&|i| i * 37 % 100)),
            ("g", of(&|i| i / 100 % groups)),
        ];
        tables.push((name, Arc::new(table(columns, partitions)?)));
    }
    let stored = Stored::write(&together(columns)?)?;
    let place = |placement| {
        base()
            .with_group_aggregate_placement(placement)
            .with_join_placement(Placement::Cpu)
    };
    let on = (stored.context(place(Placement::Device), partitions)).await?;
    let resident = (stored.context(cached(place(Placement::Device)), partitions)).await?;
    let off = (stored.context(place(Placement::Cpu), partitions)).await?;
    for side in [&on, &resident, &off] {
        for (name, table) in &tables {
            side.register_table(*name, table.clone())?;
        }
    }
    // The percentage each join keeps, and the filter on the large table.
    let cases = [(4, 0), (20, 0), (100, 0), (20, 1), (20, 2)];
    let cases = cases.into_iter().flat_map(|case| [(1, case), (3, case)]);
    for (lookups, (percent, filter)) in cases {
        let (filter_columns, passing, on_large) = STAR_FILTERS[filter];
        for (aggregates, columns, list) in STAR_AGGREGATES {
            let sql = |_: usize| {
                let (mut from, mut filter, mut keys) = (String::new(), vec![], vec![]);
                for (key, name) in &names[..lookups] {
                    from += &format!(" JOIN {name} ON g.{key} = {name}.id");
                    filter.push(format!("{name}.x < {percent}"));
                    keys.push(format!("{name}.g"));
                }
                let (filter, keys) = (filter.join(" AND "), keys.join(", "));
                format!(
                    "SELECT {keys}, {list} FROM g{from} WHERE {filter}{on_large} GROUP BY {keys}"
                )
            };
            let mut shown = vec![];
            for side in [&on, &off] {
                let plan = plan(side, &sql(0)).await?;
                shown.push(displayable(plan.as_ref()).indent(true).to_string());
            }
            let node = ["CubeGroupAggregateExec", "FusedAggregateExec"];
            if (0..2).any(|i| !shown[i].contains(node[i]) || !shown[i].contains(", joins=[")) {
                eprintln!(
                    "star rows={rows} {}: not one operator\n{}",
                    sql(0),
                    shown.join("\n")
                );
                continue;
            }
            let ([d, r, c], _) = measure_all([&on, &resident, &off], &sql, samples).await?;
            let part = |n: usize| passing * (percent as f64 / 100.0).powi(n as i32);
            let looked: f64 = (0..lookups).map(part).sum();
            let sample = serde_json::json!({"op":"star","rows":rows,"lookups":lookups,
                "percent":percent,"filtered":u8::from(filter > 0),
                "looked":(rows as f64 * looked) as u64,
                "kept":(rows as f64 * part(lookups)) as u64,
                "columns":lookups + columns + filter_columns,"aggregates":aggregates,
                "device_aggregates":device_aggregates(&shown[0]),"partitions":partitions,
                "device_ms":d,"resident_ms":r,"cpu_ms":c});
            println!("{sample}");
        }
    }
    Ok(())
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

async fn outer(
    on: &SessionContext,
    off: &SessionContext,
    probe: usize,
    build: usize,
    partitions: usize,
    samples: usize,
) -> Result<(), Box<dyn Error>> {
    for keep_build in [true, false] {
        for percent in [100, 5] {
            let sql = move |i: usize| {
                let i = i + 1;
                if keep_build {
                    let below = percent * 1_000;
                    format!(
                        "SELECT d.w, f.v FROM d LEFT JOIN f \
                         ON d.k = f.k AND f.v < {below} AND f.v > -{i}"
                    )
                } else {
                    format!(
                        "SELECT f.v, d.w FROM f LEFT JOIN d \
                         ON f.k = d.k AND d.x < {percent} AND d.w > -{i}"
                    )
                }
            };
            let mut shown = vec![];
            for side in [on, off] {
                let plan = plan(side, &sql(0)).await?;
                shown.push(displayable(plan.as_ref()).indent(true).to_string());
            }
            let kind = join_type(&shown[1]).unwrap_or_default().to_string();
            // The probe of either is `f`.
            let expected = if keep_build { "Left" } else { "Right" };
            if !shown[0].contains("CubeHashJoinExec") || kind != expected {
                eprintln!("outer probe={probe} build={build} {kind}: not placed");
                continue;
            }
            let mode = match shown[1].contains("mode=Partitioned") {
                true => "partitioned",
                false => "collect_left",
            };
            let (probe_rows, build_rows) = match keep_build {
                true => (probe * percent / 100, build),
                false => (probe, build * percent / 100),
            };
            let (dm, cm, out) = match measure(on, off, &sql, samples).await {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("outer probe={probe} build={build} {kind}: {e}");
                    continue;
                }
            };
            println!(
                "{}",
                serde_json::json!({"op":"outer","join_type":kind,"mode":mode,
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
                    "aggregates":aggregates,
                    "device_aggregates":device_aggregates(&shown),"partitions":partitions,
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
    let ops = args
        .get(4)
        .map_or("group,join,outer,semi,global,snapshot,star", String::as_str);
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
    let mut group_counts: Vec<u64> = vec![4, 1 << 10, 1 << 13, 1 << 16, 1 << 18, 1 << 20, 1 << 22];
    if let Some(some) = args.get(5) {
        group_counts.retain(|groups| some.split(',').any(|s| s == groups.to_string()));
    }
    // Holds every table below: a resident side's input is uploaded once.
    let cached = |options: AdapterOptions| options.with_input_cache(InputCache::new(8 << 30));
    for &rows in group_rows[1..].iter().filter(|_| run("star")) {
        star(&base, &cached, rows, partitions, samples).await?;
    }
    for &rows in group_rows.iter().filter(|_| run("snapshot")) {
        let g = together(vec![
            ("p", decimals(rows, 100_000, 6)),
            ("d", decimals(rows, 11, 7)),
            ("q", decimals(rows, 5_000, 8)),
            (
                "t",
                Arc::new(Int32Array::from_iter_values({
                    let mut next = rng(9);
                    (0..rows).map(move |_| (next() % 10_000) as i32)
                })) as _,
            ),
        ])?;
        let stored = Stored::write(&g)?;
        let packed = stored
            .context(AdapterOptions::throughput_cpu(), partitions)
            .await?;
        let tables = [("g", Arc::new(dealt(&g, partitions)?))];
        let on = context(base(), partitions, &tables)?;
        let resident = context(cached(base()), partitions, &tables)?;
        let off = context(base().with_min_device_rows(u64::MAX), partitions, &tables)?;
        for (aggregates, columns, operations, list, filter) in SNAPSHOT_AGGREGATES {
            let sql = |_: usize| format!("SELECT {list} FROM g WHERE {filter}");
            let shown = displayable(plan(&on, &sql(0)).await?.as_ref())
                .indent(true)
                .to_string();
            if !shown.contains("CubeAggregateExec") {
                eprintln!("snapshot rows={rows} {list}: not placed\n{shown}");
                continue;
            }
            let ([d, r, c], _) = measure_all([&on, &resident, &off], &sql, samples).await?;
            let mut sample = serde_json::json!({"op":"snapshot","rows":rows,"aggregates":aggregates,
                "device_aggregates":device_aggregates(&shown),"columns":columns,"operations":operations,
                "partitions":partitions,"device_ms":d,"resident_ms":r,"cpu_ms":c});
            if let Some(ms) = narrow(&packed, &sql, samples).await? {
                sample["narrow_ms"] = ms.into();
            }
            println!("{sample}");
        }
    }
    // More rows would not fit in memory in the four forms compared.
    for &rows in group_rows[..4]
        .iter()
        .filter(|_| run("group") || run("strings"))
    {
        for &groups in &group_counts {
            if groups as usize > rows {
                continue;
            }
            let mut columns = vec![
                ("k", keys(rows, groups, 1) as _),
                ("v", values(rows, 2) as _),
                ("p", decimals(rows, 100_000, 6) as _),
                ("d", decimals(rows, 11, 7) as _),
            ];
            // Too long for a view to hold: shorter ones are as fast as numbers.
            let texts = (0..groups).map(|g| format!("text of group {g}"));
            let texts = StringViewArray::from_iter_values(texts);
            let mut next = rng(1);
            let places = UInt32Array::from_iter_values((0..rows).map(|_| (next() % groups) as u32));
            columns.push(("s", take(&texts, &places, None)?));
            let g = together(columns)?;
            let stored = Stored::write(&g)?;
            let packed = stored
                .context(AdapterOptions::throughput_cpu(), partitions)
                .await?;
            let tables = [("g", Arc::new(dealt(&g, partitions)?))];
            let place = || {
                base()
                    .with_group_aggregate_placement(Placement::Device)
                    .with_join_placement(Placement::Cpu)
                    .with_max_device_groups(0)
            };
            let on = stored.context(place(), partitions).await?;
            let off = context(
                base()
                    .with_group_aggregate_placement(Placement::Cpu)
                    .with_join_placement(Placement::Cpu),
                partitions,
                &tables,
            )?;
            let keys: &[&str] = if run("group") { &["k", "s"] } else { &["s"] };
            for &key in keys {
                for ((aggregates, list), passing) in GROUP_AGGREGATES
                    .into_iter()
                    .flat_map(|a| GROUP_PASSING.map(|passing| (a, passing)))
                {
                    let kept = rows * passing / 100;
                    // Cases that tell nothing new, and those that leave memory.
                    let known = match key {
                        "s" => passing == 5 || (aggregates > 1 && groups > 4),
                        _ => aggregates == 8 && passing == 30,
                    };
                    if known || groups as usize > kept || groups * aggregates as u64 > 8 << 20 {
                        continue;
                    }
                    // `v` is below 100,000. The literal changes per sample.
                    let sql = |i: usize| {
                        format!(
                            "SELECT {key}, {list} FROM g WHERE v < {} GROUP BY {key}",
                            passing * 1000 + i
                        )
                    };
                    let shown = displayable(plan(&on, &sql(0)).await?.as_ref())
                        .indent(true)
                        .to_string();
                    if !shown.contains("CubeGroupAggregateExec") {
                        eprintln!("group rows={rows} groups={groups}: not placed\n{shown}");
                        continue;
                    }
                    // A cache per case: the tables' columns differ by case.
                    let resident = stored.context(cached(place()), partitions).await?;
                    // A case the shared limits cannot admit is skipped, as the
                    // plan-time budget would keep it on CPU.
                    let cpu = if key == "s" { &packed } else { &off };
                    let sides = [&on, &resident, cpu];
                    let ([d, r, c], out) = match measure_all(sides, &sql, samples).await {
                        Ok(m) => m,
                        Err(e) => {
                            eprintln!(
                                "group rows={rows} groups={groups} aggregates={aggregates}: {e}"
                            );
                            continue;
                        }
                    };
                    let mut sample = serde_json::json!({"op":"group","rows":rows,"kept":kept,
                        "groups":groups,"strings":usize::from(key == "s"),"aggregates":aggregates,
                        "device_aggregates":device_aggregates(&shown),
                        "out":out,"partitions":partitions,
                        "device_ms":d,"resident_ms":r,"cpu_ms":c});
                    // With more groups no pass computes them, but the columns
                    // are read as they are stored.
                    if groups > NARROW_GROUPS && key == "k" {
                        let ([ms], _) = measure_all([&packed], &sql, samples).await?;
                        sample["narrow_ms"] = ms.into();
                    } else if groups <= NARROW_GROUPS
                        && let Some(ms) = narrow(&packed, &sql, samples).await?
                    {
                        sample["narrow_ms"] = ms.into();
                    }
                    println!("{sample}");
                }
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
            if run("outer") {
                outer(&on, &off, probe, build, partitions, samples).await?;
            }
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
