//! Conditional expressions and Date32 calendar parts in device aggregates.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{ArrayRef, Date32Array, Decimal128Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CubeAggregateExec, CubeExec, CubeGroupAggregateExec, Placement, register,
    },
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

/// `d`: dates over 1990..2000 with NULLs, including both sides of each
/// January 1; `wide`: dates over three centuries; `q`: Int32 with NULLs; `p`:
/// decimal with NULLs; `s`: a repetitive string with NULLs.
fn table() -> (Arc<Schema>, Vec<RecordBatch>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Date32, true),
        Field::new("wide", DataType::Date32, false),
        Field::new("q", DataType::Int32, true),
        Field::new("p", DataType::Decimal128(15, 2), true),
        Field::new("s", DataType::Utf8, true),
    ]));
    // 1990-01-01 is day 7305; 2000-01-01 is day 10957.
    let column = |i: i64| -> Vec<ArrayRef> {
        let rows = i * 400..(i + 1) * 400;
        vec![
            Arc::new(Date32Array::from_iter(rows.clone().map(|r| {
                (r % 19 != 0).then_some(match r % 5 {
                    // The last and first day of a year.
                    0 => 7305 + 365 * (r % 10) as i32 - 1,
                    1 => 7305 + 365 * (r % 10) as i32 + 2,
                    _ => 7305 + ((r * 7919) % 3650) as i32,
                })
            }))),
            Arc::new(Date32Array::from_iter_values(
                rows.clone()
                    .map(|r| -25_000 + ((r * 104_729) % 73_000) as i32),
            )),
            Arc::new(Int32Array::from_iter(
                rows.clone()
                    .map(|r| (r % 7 != 0).then_some((r % 61) as i32 - 30)),
            )),
            Arc::new(
                Decimal128Array::from_iter(
                    rows.clone()
                        .map(|r| (r % 13 != 0).then_some(i128::from((r % 37) * 125 - 2000))),
                )
                .with_precision_and_scale(15, 2)
                .unwrap(),
            ),
            Arc::new(StringArray::from_iter(rows.map(|r| {
                (r % 11 != 0).then(|| {
                    ["PROMO tin", "PROMO box", "STANDARD", "ECONOMY"][r as usize % 4].to_string()
                })
            }))),
        ]
    };
    let batches = (0..6)
        .map(|i| RecordBatch::try_new(schema.clone(), column(i)).unwrap())
        .collect();
    (schema, batches)
}

fn context(executor: Option<&Executor>) -> SessionContext {
    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = match executor {
        Some(executor) => SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                AdapterOptions::with_executor(executor.clone())
                    .with_group_aggregate_placement(Placement::Device),
            )
            .build(),
        ),
        None => SessionContext::new_with_config(config),
    };
    let (schema, batches) = table();
    ctx.register_table(
        "e",
        Arc::new(MemTable::try_new(schema, vec![batches]).unwrap()),
    )
    .unwrap();
    ctx
}

fn count<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(count::<T>).sum::<usize>()
}

async fn run(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, String) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    (plan, pretty_format_batches(&batches).unwrap().to_string())
}

/// Same rows as DataFusion; `device` says whether the aggregate left the CPU.
async fn check(executor: &Executor, sql: &str, device: bool) {
    let (_, expected) = run(&context(None), sql).await;
    let (plan, actual) = run(&context(Some(executor)), sql).await;
    let text = displayable(plan.as_ref()).indent(true).to_string();
    let on_device = count::<CubeGroupAggregateExec>(&plan) + count::<CubeAggregateExec>(&plan) > 0;
    assert_eq!(on_device, device, "{sql}\n{text}");
    assert_eq!(count::<AggregateExec>(&plan) == 0, device, "{sql}\n{text}");
    assert_eq!(actual, expected, "{sql}");
}

// Compare each date, including every boundary in a common and a leap
// century year. Keeping the day index prevents permutations passing as bags.
async fn calendar_days(executor: &Executor) {
    let sql = "SELECT i, EXTRACT(MONTH FROM d), EXTRACT(DAY FROM d), EXTRACT(QUARTER FROM d) FROM dates ORDER BY i";
    for (first, days, device) in [
        (-25567, 365, true),
        (10957, 366, true),
        (i32::MAX - 1, 1, false),
    ] {
        let indices: ArrayRef = Arc::new(Int32Array::from_iter_values(0..=days));
        let dates: ArrayRef = Arc::new(Date32Array::from_iter(
            (first..first + days).map(Some).chain([None]),
        ));
        let batch = RecordBatch::try_from_iter([("i", indices), ("d", dates)]).unwrap();
        let cpu = context(None);
        let adapter = context(Some(executor));
        cpu.register_batch("dates", batch.clone()).unwrap();
        adapter.register_batch("dates", batch).unwrap();
        let (_, expected) = run(&cpu, sql).await;
        let (plan, actual) = run(&adapter, sql).await;
        assert_eq!(
            count::<CubeExec>(&plan) > 0,
            device,
            "{}",
            displayable(plan.as_ref()).indent(true)
        );
        assert_eq!(actual, expected, "first date {first}");
    }
}

async fn expressions(executor: Executor) {
    calendar_days(&executor).await;
    for (sql, device) in [
        // EXTRACT(YEAR) as a GROUP BY key, NULL dates in their own group.
        (
            "SELECT EXTRACT(YEAR FROM d) AS y, count(*) AS c, sum(q) AS sq FROM e \
             GROUP BY y ORDER BY y",
            true,
        ),
        (
            "SELECT date_part('year', d) AS y, s, sum(p) AS sp FROM e \
             GROUP BY y, s ORDER BY y, s",
            true,
        ),
        // Aggregated, and compared.
        (
            "SELECT min(date_part('year', d)) AS lo, max(date_part('year', d)) AS hi, \
             sum(date_part('year', d)) AS total, \
             sum(CASE WHEN date_part('year', d) = 1994 THEN 1 ELSE 0 END) AS c FROM e",
            true,
        ),
        // CASE over a string predicate (Q12, Q14) and over integers.
        (
            "SELECT s, sum(CASE WHEN s = 'STANDARD' OR s = 'ECONOMY' THEN 1 ELSE 0 END) AS hi, \
             sum(CASE WHEN q > 0 THEN p ELSE 0 END) AS pos FROM e GROUP BY s ORDER BY s",
            true,
        ),
        (
            "SELECT sum(CASE WHEN s LIKE 'PROMO%' THEN p * 2 ELSE 0 END) AS promo, \
             sum(p) AS total FROM e",
            true,
        ),
        // Several arms, NULL conditions, no ELSE (NULL).
        (
            "SELECT EXTRACT(YEAR FROM d) AS y, \
             sum(CASE WHEN q IS NULL THEN 100 WHEN q < -10 THEN q WHEN q < 10 THEN q * 3 END) AS a, \
             count(CASE WHEN p > 0 THEN q END) AS b, \
             max(CASE WHEN d IS NULL THEN -1 ELSE q END) AS m \
             FROM e GROUP BY y ORDER BY y",
            true,
        ),
        // CASE as a GROUP BY key.
        (
            "SELECT CASE WHEN q < 0 THEN -1 WHEN q > 0 THEN 1 END AS sign, count(*) AS c \
             FROM e GROUP BY sign ORDER BY sign",
            true,
        ),
        // A date range over more than 64 years stays on CPU.
        (
            "SELECT EXTRACT(YEAR FROM wide) AS y, count(*) AS c FROM e GROUP BY y ORDER BY y",
            false,
        ),
        // Month and simple CASE now use device expressions.
        (
            "SELECT EXTRACT(MONTH FROM d) AS m, count(*) AS c FROM e GROUP BY m ORDER BY m",
            true,
        ),
        (
            "SELECT sum(CASE q WHEN 1 THEN p ELSE 0 END) AS a FROM e",
            true,
        ),
        (
            "SELECT EXTRACT(QUARTER FROM d) AS k, sum(EXTRACT(DAY FROM d)) AS days FROM e GROUP BY k ORDER BY k",
            true,
        ),
        (
            "SELECT q, avg(q) FILTER (WHERE q > 0), sum(p) FILTER (WHERE s = 'STANDARD'), \
             count(*) FILTER (WHERE q IS NULL) FROM e GROUP BY q ORDER BY q",
            true,
        ),
        ("SELECT sum(EXTRACT(WEEK FROM d)) FROM e", false),
    ] {
        check(&executor, sql, device).await;
    }
}

/// `x` ends 100 below the largest Int32 and `n` 100 above the smallest one, so
/// with `y`, 0 to 100, nothing overflows and `x + y` still reaches the largest
/// one. `z` reaches 101, but not where `x` is that large; `w` does there.
/// `unknown` hides the ranges.
fn limits() -> RecordBatch {
    let rows = 0..20_000_i32;
    let with_nulls = |value: &dyn Fn(i32) -> i32, garbage: i32| -> ArrayRef {
        let values: Vec<i32> = rows
            .clone()
            .map(|i| if i % 7 == 3 { garbage } else { value(i) })
            .collect();
        let valid = rows.clone().map(|i| i % 7 != 3).collect::<Vec<bool>>();
        Arc::new(Int32Array::new(values.into(), Some(valid.into())))
    };
    let column = |value: &dyn Fn(i32) -> i32| -> ArrayRef {
        Arc::new(Int32Array::from_iter_values(rows.clone().map(value)))
    };
    let large = |i: i32| i % 5 == 0;
    RecordBatch::try_from_iter_with_nullable([
        ("i", column(&|i| i), false),
        // What a NULL row holds would overflow.
        (
            "x",
            with_nulls(&|i| if large(i) { i32::MAX - 100 } else { i }, i32::MAX),
            true,
        ),
        (
            "n",
            with_nulls(&|i| if large(i) { i32::MIN + 100 } else { -i }, i32::MIN),
            true,
        ),
        (
            "y",
            column(&|i| if large(i) { 100 } else { i % 100 }),
            false,
        ),
        ("z", column(&|i| if large(i) { 100 } else { 101 }), false),
        ("w", column(&|i| if i == 10_000 { 101 } else { 0 }), false),
        (
            "d",
            Arc::new(Date32Array::from_iter_values(
                rows.clone().map(|i| i % 1000 - 500),
            )),
            false,
        ),
    ])
    .unwrap()
}

/// I32 arithmetic that the columns' ranges prove to stay within I32 is not
/// checked for each row, so no flags come back; anything else is.
async fn proven_ranges(executor: Executor) {
    let batch = limits();
    let flags = batch.num_rows() as u64 * 4;
    let (cpu, device) = (context(None), context(Some(&executor)));
    cpu.register_batch("t", batch.clone()).unwrap();
    device.register_batch("t", batch).unwrap();
    let read = || executor.stats().readback_bytes;
    let cases = "CASE WHEN y > 50 THEN x + y WHEN y > 20 THEN n - y ELSE x - y END";
    for (sql, proven) in [
        (
            "SELECT sum(x + y), max(x + y), min(n - y), count(x + y) FROM t",
            Some(true),
        ),
        (
            "SELECT sum(x - y - y), min(n + y + y - y) FROM t",
            Some(true),
        ),
        ("SELECT max(y * y * y), min(y * -100) FROM t", Some(true)),
        (
            &format!("SELECT sum({cases}), max({cases}), min({cases}) FROM t"),
            Some(true),
        ),
        (
            "SELECT count(*), sum(y) FROM t WHERE x + y > 7 AND n - y < -7",
            Some(true),
        ),
        ("SELECT sum(date_part('day', d)) FROM t", Some(true)),
        (
            "SELECT y, sum(x + y), min(n - y) FROM t GROUP BY y ORDER BY y",
            Some(true),
        ),
        (
            "SELECT i, x + y, n - y FROM t WHERE i < 300 AND x + y > 0",
            Some(true),
        ),
        // One more, in the ranges only.
        (
            "SELECT sum(x + z), max(x + z), min(n - z) FROM t",
            Some(false),
        ),
        (
            "SELECT count(*), sum(y) FROM t WHERE x + z > 7",
            Some(false),
        ),
        // Nothing on the device may fail for a row that CASE skips.
        (
            "SELECT sum(CASE WHEN y > 50 THEN x ELSE x + z END) FROM t",
            None,
        ),
        // The input's range is not known.
        (
            "SELECT sum(u + y) FROM (SELECT CAST(x % 9 AS INT) AS u, y FROM t)",
            Some(false),
        ),
    ] {
        let (_, expected) = run(&cpu, sql).await;
        let before = read();
        let (plan, actual) = run(&device, sql).await;
        let read = read() - before;
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let on_device = count::<CubeGroupAggregateExec>(&plan)
            + count::<CubeAggregateExec>(&plan)
            + count::<CubeExec>(&plan);
        assert_eq!(on_device > 0, proven.is_some(), "{sql}\n{text}");
        assert_eq!(actual, expected, "{sql}\n{text}");
        let unchecked = proven.unwrap_or(true);
        assert_eq!(
            read < flags,
            unchecked,
            "{sql} read back {read} bytes\n{text}"
        );
    }
    // One more, in a row.
    for sql in [
        "SELECT sum(x + w) FROM t",
        "SELECT count(*) FROM t WHERE x + w > 7",
        "SELECT i, x + w FROM t",
        "SELECT y, max(x + w) FROM t GROUP BY y",
        "SELECT sum(CASE WHEN y > 50 THEN x + w ELSE 0 END) FROM t",
    ] {
        let result = device.sql(sql).await.unwrap().collect().await;
        let error = result.expect_err(sql).to_string().to_lowercase();
        assert!(error.contains("overflow"), "{sql}: {error}");
    }
}

macro_rules! backends {
    ($($name:ident),*) => {
        #[cfg(feature = "cpu")]
        mod cpu {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
                }
            )*
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        mod metal {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
                }
            )*
        }
    };
}
backends!(expressions, proven_ranges);
