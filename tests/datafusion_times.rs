//! Timestamps, Booleans, and integers divided by a constant on the device,
//! against DataFusion alone: every unit, times before 1970, NULLs, the ends of
//! the integer types and the boundaries of each hour, week, month and year.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Int32Array, Int64Array, RecordBatch,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray,
};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, InputCache, Placement, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, display::DisplayableExecutionPlan, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const ROWS: usize = 24_000;
const PER_BATCH: usize = 7_001;
/// 2025-01-01, 1950-01-01 and 1969-11-01, in seconds.
const NEW_YEAR: i64 = 1_735_689_600;
const FIFTIES: i64 = -631_152_000;
const NOVEMBER: i64 = -5_270_400;
const DAY: i64 = 86_400;

fn batches() -> Vec<RecordBatch> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 1
    };
    let mut below = move |n: i64| (next() % n as u64) as i64;
    // Every tenth time is the first or last unit of an hour.
    let mut time = |start: i64, days: i64, unit: i64| {
        let at = below(days * 24 * 3600 * unit);
        let hour = 3600 * unit;
        start * unit
            + match below(20) {
                0 => at / hour * hour,
                1 => at / hour * hour + hour - 1,
                _ => at,
            }
    };
    let rows = 0..ROWS;
    let known = |row: usize, n: usize| !row.is_multiple_of(n);
    let s: TimestampSecondArray = rows
        .clone()
        .map(|r| known(r, 9).then(|| time(FIFTIES, 9_000, 1)))
        .collect();
    let ms: TimestampMillisecondArray = rows
        .clone()
        .map(|_| Some(time(NEW_YEAR, 400, 1_000)))
        .collect();
    let us: TimestampMicrosecondArray = rows
        .clone()
        .map(|r| known(r, 7).then(|| time(NOVEMBER, 200, 1_000_000)))
        .collect();
    let ns: TimestampNanosecondArray = rows
        .clone()
        .map(|_| Some(time(NEW_YEAR, 150, 1_000_000_000)))
        .collect();
    let d: Date32Array = rows
        .clone()
        .map(|r| known(r, 8).then(|| (time(FIFTIES, 9_000, 1).div_euclid(DAY)) as i32))
        .collect();
    let ends = |r: usize, at: i64, lo: i64, hi: i64| match r {
        0 => lo,
        1 => hi,
        2 => lo + 1,
        _ => at,
    };
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("s", Arc::new(s)),
        ("ms", Arc::new(ms.with_timezone("UTC"))),
        ("us", Arc::new(us)),
        ("ns", Arc::new(ns)),
        ("d", Arc::new(d)),
        (
            "b",
            Arc::new(
                rows.clone()
                    .map(|r| known(r, 5).then(|| time(0, 1, 1) % 3 == 0))
                    .collect::<BooleanArray>(),
            ),
        ),
        (
            "c",
            Arc::new(
                rows.clone()
                    .map(|_| Some(time(0, 1, 1) % 2 == 0))
                    .collect::<BooleanArray>(),
            ),
        ),
        (
            "i",
            Arc::new(
                rows.clone()
                    .map(|r| {
                        known(r, 11).then(|| {
                            ends(
                                r,
                                time(0, 1, 1) * 40_000 - 1_700_000_000,
                                i32::MIN.into(),
                                i32::MAX.into(),
                            ) as i32
                        })
                    })
                    .collect::<Int32Array>(),
            ),
        ),
        (
            "l",
            Arc::new(
                rows.clone()
                    .map(|r| {
                        Some(ends(
                            r,
                            (time(0, 365, 1_000) - (1 << 34)).wrapping_mul(1 << 27),
                            i64::MIN,
                            i64::MAX,
                        ))
                    })
                    .collect::<Int64Array>(),
            ),
        ),
        (
            "n",
            Arc::new(
                rows.clone()
                    .map(|r| known(r, 13).then(|| time(0, 1, 1) / 7 - 5_000))
                    .collect::<Int64Array>(),
            ),
        ),
        (
            "p",
            Arc::new(
                rows.clone()
                    .map(|_| Some(time(0, 1, 1) + (1 << 33)))
                    .collect::<Int64Array>(),
            ),
        ),
        (
            "x",
            Arc::new(
                rows.clone()
                    .map(|_| Some((time(0, 1, 1) % 1_000) as i32))
                    .collect::<Int32Array>(),
            ),
        ),
    ];
    let nullable = |name| matches!(name, "s" | "us" | "d" | "b" | "i" | "n");
    let columns = columns
        .into_iter()
        .map(|(name, a)| (name, a, nullable(name)));
    let all = RecordBatch::try_from_iter_with_nullable(columns).unwrap();
    let starts = (0..ROWS).step_by(PER_BATCH);
    starts
        .map(|at| all.slice(at, PER_BATCH.min(ROWS - at)))
        .collect()
}

/// A table to join on `x`, with some of its values.
fn joined() -> RecordBatch {
    let rows = 0..900;
    let at = |r: i32| (r % 6 != 0).then(|| (NOVEMBER + i64::from(r) * 100_003) * 1_000_000 + 7);
    let known = |r: i32| (r % 4 != 0).then_some(r % 3 == 0);
    let k: Int32Array = rows.clone().map(|r| Some(r + 50)).collect();
    let at: TimestampMicrosecondArray = rows.clone().map(at).collect();
    let good: BooleanArray = rows.map(known).collect();
    let columns: [(&str, ArrayRef, bool); 3] = [
        ("k", Arc::new(k), false),
        ("at", Arc::new(at), true),
        ("good", Arc::new(good), true),
    ];
    RecordBatch::try_from_iter_with_nullable(columns).unwrap()
}

fn context(options: Option<AdapterOptions>, batches: &[RecordBatch]) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    let table = MemTable::try_new(batches[0].schema(), vec![batches.to_vec()]).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();
    let ids = joined();
    let table = MemTable::try_new(ids.schema(), vec![vec![ids]]).unwrap();
    ctx.register_table("u", Arc::new(table)).unwrap();
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> (String, String) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let shown = displayable(plan.as_ref()).indent(false).to_string();
    let batches = collect(plan, ctx.task_ctx()).await;
    let batches = batches.unwrap_or_else(|e| panic!("{sql}: {e}\n{shown}"));
    (shown, pretty_format_batches(&batches).unwrap().to_string())
}

fn queries() -> Vec<String> {
    let mut queries = Vec::new();
    // Each row counts with a weight, so that two wrong rows do not cancel out.
    let sums = |values: &[String]| {
        let sums = values.iter().map(|v| format!("sum({v} * x), max({v})"));
        format!("SELECT {} FROM t", sums.collect::<Vec<_>>().join(", "))
    };
    for column in ["s", "ms", "us", "ns", "d", "CAST(d AS TIMESTAMP)"] {
        let part = |p: &&str| format!("date_part('{p}', {column})");
        let parts = |parts: &[&str]| parts.iter().map(part).collect::<Vec<_>>();
        queries.push(sums(&parts(&["year", "quarter", "month"])));
        queries.push(sums(&parts(&["day", "doy", "dow", "isodow"])));
        if column != "d" {
            queries.push(sums(&parts(&["hour", "minute", "second"])));
        }
    }
    let by = |key: &str| {
        format!("SELECT {key} AS k, count(*) AS n, sum(x) AS s FROM t GROUP BY 1 ORDER BY 1")
    };
    for (part, column) in [
        ("year", "s"),
        ("quarter", "us"),
        ("month", "s"),
        ("week", "s"),
        ("day", "s"),
        ("month", "ms"),
        ("day", "ms"),
        ("hour", "ms"),
        ("week", "us"),
        ("month", "us"),
        ("hour", "us"),
        ("quarter", "ns"),
        ("week", "ns"),
        ("hour", "ns"),
        ("minute", "ns"),
        ("month", "d"),
        ("year", "d"),
    ] {
        queries.push(by(&format!("date_trunc('{part}', {column})")));
    }
    for (stride, column, origin) in [
        ("15 minutes", "ns", ""),
        ("6 hours", "us", ""),
        ("7 days", "s", ", TIMESTAMP '2001-01-03 04:00:00'"),
        ("90 seconds", "ms", ", TIMESTAMP '1960-01-01 00:00:01'"),
    ] {
        queries.push(by(&format!(
            "date_bin(INTERVAL '{stride}', {column}{origin})"
        )));
    }
    for key in [
        "b",
        "c",
        "i > 5",
        "b AND c",
        "n % 10",
        "n / 100",
        "i % 7",
        "p % 1000",
        "p / 1000",
        "l % 11",
        "i / 100000000",
        "CAST(us AS DATE)",
        "date_part('hour', ns)",
        "date_part('\"Month\"', us)",
        "date_trunc('month', ns) = TIMESTAMP '2025-03-01'",
    ] {
        queries.push(by(key));
    }
    queries.push("SELECT b, c, date_trunc('month', ns) AS m, count(*) AS n, sum(x) AS s FROM t GROUP BY 1, 2, 3 ORDER BY 1, 2, 3".into());
    queries.push("SELECT date_trunc('day', us) AS a, date_bin(INTERVAL '1 day', ns) AS b, count(*) AS n FROM t GROUP BY 1, 2 ORDER BY 1, 2 LIMIT 500".into());
    queries.push("SELECT sum(i % 7), sum(i / 7), sum(i % 2147483647), sum(i / 2147483647), sum(i % 65536) FROM t".into());
    queries.push("SELECT sum(l % 1000), sum(l / 1000), sum(l % 86400000000000), sum(l / 86400000000000), sum(l / 4294967296) FROM t".into());
    queries.push("SELECT sum(n % 5000), sum(n / 5000), sum(n % 100000), sum(n / 3), sum(p / 7), sum(p % 7), sum(p / 4096), sum(l / 1 % 1000) FROM t".into());
    for test in [
        "ns >= TIMESTAMP '2025-03-01' AND ns < TIMESTAMP '2025-04-01'",
        "arrow_cast(us, 'Timestamp(Second, None)') < TIMESTAMP '1969-12-31T23:59:59'",
        "us < TIMESTAMP '1970-01-01'",
        "us = ns",
        "ms >= '2025-06-01T00:00:00Z'",
        "s IS NULL OR s > TIMESTAMP '1960-02-29 12:00:00'",
        "CAST(us AS DATE) < DATE '1970-01-01'",
        "CAST(d AS TIMESTAMP) >= TIMESTAMP '1955-01-01'",
        "b",
        "NOT b",
        "b IS NULL",
        "c AND NOT b",
        "b OR c",
        "coalesce(b, c)",
        "coalesce(b, false)",
        "CASE WHEN b THEN c ELSE i > 0 END",
        "date_trunc('day', ns) = TIMESTAMP '2025-02-28'",
        "date_part('hour', us) = 23",
        "n % 2 = 1",
        "n / 10 = 0",
    ] {
        queries.push(format!(
            "SELECT count(*) AS n, sum(x) AS s, count(b) AS b FROM t WHERE {test}"
        ));
    }
    for (values, rest) in [
        (
            "date_trunc('month', at) AS a, good, count(*) AS n, sum(x) AS s",
            "GROUP BY 1, 2 ORDER BY 1, 2",
        ),
        (
            "good, c, date_part('hour', ns) AS h, count(at) AS n",
            "WHERE us < at GROUP BY 1, 2, 3 ORDER BY 1, 2, 3",
        ),
        (
            "count(*) AS n, sum(x % 7) AS s, count(good) AS g",
            "WHERE good AND ns >= TIMESTAMP '2025-02-01'",
        ),
        ("at, good, b, x", "WHERE x < 80 AND b"),
    ] {
        queries.push(format!("SELECT {values} FROM t JOIN u ON x = k {rest}"));
    }
    queries.push("SELECT x, b, us, date_part('hour', us) AS h, c AND b AS e, i % 10 AS r FROM t WHERE x < 40 AND c".into());
    queries.push("SELECT c, min(s) AS s1, max(s) AS s2, count(us) AS n, count(b) AS k FROM t GROUP BY c ORDER BY c".into());
    queries
}

/// Every query on the device as on the CPU, on a few threads.
fn exercise(executor: Executor) {
    const THREADS: usize = 4;
    let (batches, queries) = (batches(), queries());
    let wrong: Vec<String> = std::thread::scope(|scope| {
        let parts = (0..THREADS).map(|part| {
            let (executor, batches, queries) = (executor.clone(), &batches, &queries);
            scope.spawn(move || {
                let queries = queries.iter().skip(part).step_by(THREADS);
                let runtime = tokio::runtime::Runtime::new().unwrap();
                runtime.block_on(differences(executor, batches, queries))
            })
        });
        let parts = parts.collect::<Vec<_>>().into_iter();
        parts.flat_map(|part| part.join().unwrap()).collect()
    });
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

/// What is wrong with the queries on the device, without and with an input
/// cache, and with the columns in it.
async fn differences(
    executor: Executor,
    batches: &[RecordBatch],
    queries: impl Iterator<Item = &String>,
) -> Vec<String> {
    let cpu = context(None, batches);
    let options = AdapterOptions::with_executor(executor)
        .with_group_aggregate_placement(Placement::Device)
        .with_join_placement(Placement::Device);
    let device = context(Some(options.clone()), batches);
    let kept = options.with_input_cache(InputCache::new(1 << 28));
    let kept = context(Some(kept), batches);
    let mut wrong = Vec::new();
    // One pair of quotes around a part is taken off, but not a second one.
    for part in ["\"''year''\"", "''''hour''''", "''day", "year ", "decades"] {
        let sql = format!("SELECT date_part('{part}', us) FROM t WHERE x < 40");
        for ctx in [&cpu, &device] {
            if let Ok(rows) = ctx.sql(&sql).await
                && rows.collect().await.is_ok()
            {
                wrong.push(format!("no error: {sql}"));
            }
        }
    }
    for sql in queries {
        let (_, expected) = run(&cpu, sql).await;
        for ctx in [&device, &kept, &kept] {
            let (plan, actual) = run(ctx, sql).await;
            if !plan.contains("Cube") {
                wrong.push(format!("on the CPU: {sql}\n{plan}"));
                break;
            }
            if actual != expected {
                let rows = expected.lines().zip(actual.lines());
                let rows = rows.filter(|(a, b)| a != b).take(3);
                let rows = rows.map(|(a, b)| format!("{a} expected\n{b}"));
                wrong.push(format!("{sql}\n{}", rows.collect::<Vec<_>>().join("\n")));
                break;
            }
        }
    }
    wrong
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_times_and_divisions_match() {
    let client = cubecl::Device::cpu().unwrap().client();
    exercise(Executor::new(client).unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_times_and_divisions_match() {
    let client = cubecl::Device::metal(Default::default()).unwrap().client();
    exercise(Executor::new(client).unwrap());
}

/// Months are fewer groups than the days they start on, and expressions that
/// compute the month of the same date do so in one kernel.
fn months(executor: Executor) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let batches = batches();
        let options = AdapterOptions::with_executor(executor)
            .with_group_aggregate_placement(Placement::Device);
        let (cpu, device) = (context(None, &batches), context(Some(options), &batches));
        let of =
            |month| format!("sum(x) FILTER (WHERE date_part('month', d) = {month}) AS m{month}");
        let all: Vec<_> = (1..=12).map(of).collect();
        let cases = [
            (
                "SELECT date_trunc('month', d) AS m, count(*) AS n FROM t GROUP BY 1 ORDER BY 1"
                    .into(),
                // From January 1950 to August 1974, and NULL.
                "groups_upper_bound=297,",
            ),
            (
                format!("SELECT x, {} FROM t GROUP BY x ORDER BY x", all.join(", ")),
                "unfused_requests=0,",
            ),
        ];
        for (sql, shown) in cases {
            let (_, expected) = run(&cpu, &sql).await;
            let plan = device.sql(&sql).await.unwrap();
            let plan = plan.create_physical_plan().await.unwrap();
            let rows = collect(plan.clone(), device.task_ctx()).await.unwrap();
            let rows = pretty_format_batches(&rows).unwrap().to_string();
            assert_eq!(rows, expected, "{sql}");
            let text = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                .indent(true)
                .to_string();
            assert!(text.contains(shown), "{sql}\n{text}");
        }
    });
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_months_share_their_calendar() {
    months(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_months_share_their_calendar() {
    let client = cubecl::Device::metal(Default::default()).unwrap().client();
    months(Executor::new(client).unwrap());
}
