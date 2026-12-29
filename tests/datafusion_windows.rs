//! Window functions on whole columns, against DataFusion's own operators.
#![cfg(feature = "datafusion")]
use arrow_array::{
    ArrayRef, Date32Array, Decimal128Array, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, RecordBatch, StringViewArray, TimestampMicrosecondArray, UInt32Array,
    UInt64Array,
};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

/// A number below `n` that looks random.
fn mix(row: i64, seed: i64, n: i64) -> i64 {
    let mixed = (row + seed * 1_000_003).wrapping_mul(0x5851_f42d_4c95_7f2d);
    ((mixed as u64 >> 33) % n as u64) as i64
}

/// `p` splits the rows into some large and many small partitions, `o` has rows
/// that are equal, and `id` has none.
fn table(rows: i64) -> RecordBatch {
    let column = |seed: i64, n: i64, value: &dyn Fn(i64) -> i64| -> Vec<Option<i64>> {
        let row = |row| (mix(row, seed + 50, 8) > 0).then(|| value(mix(row, seed, n)));
        (0..rows).map(row).collect()
    };
    let sizes = |row| match mix(row, 1, 5) {
        0 => Some(mix(row, 2, 2)),
        1 => None,
        _ => Some(mix(row, 3, rows / 4 + 1)),
    };
    let wide = |v| [i64::MIN, i64::MAX, 0, -1, v][v as usize % 5];
    // Sums of these are exact, whatever their order.
    let quarters = |v| v as f64 / 4.0 - 100.0;
    let special = |v| {
        let some = [
            f64::NAN,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -f64::NAN,
        ];
        some.get(v as usize).copied().unwrap_or(v as f64)
    };
    macro_rules! column {
        ($array:ty, $from:expr, $value:expr) => {
            Arc::new($from.into_iter().map(|v| v.map($value)).collect::<$array>()) as ArrayRef
        };
    }
    let money = column(8, 2_000_000, &|v| v - 1_000_000);
    let money: Decimal128Array = money.into_iter().map(|v| v.map(i128::from)).collect();
    let digits = column(9, 1 << 30, &|v| v);
    let digits: Decimal128Array = digits
        .into_iter()
        .map(|v| v.map(|v| i128::from(v) * 1_000_000_007))
        .collect();
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "id",
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|row| row * 7919 % rows.max(1)),
            )),
        ),
        ("p", column!(Int32Array, (0..rows).map(sizes), |v| v as i32)),
        (
            "o",
            column!(Int32Array, column(4, 40, &|v| v), |v| v as i32),
        ),
        (
            "i",
            column!(Int64Array, column(5, 1 << 30, &|v| v), |v| v - 500_000_000),
        ),
        (
            "u",
            column!(UInt64Array, column(6, 1 << 30, &|v| v), |v| v as u64),
        ),
        ("w", column!(Int64Array, column(7, 1 << 30, &wide), |v| v)),
        (
            "m",
            Arc::new(money.with_precision_and_scale(15, 2).unwrap()),
        ),
        (
            "n",
            Arc::new(digits.with_precision_and_scale(30, 6).unwrap()),
        ),
        (
            "f",
            column!(Float64Array, column(10, 1000, &|v| v), quarters),
        ),
        ("x", column!(Float64Array, column(11, 12, &|v| v), special)),
        (
            "y",
            column!(Float32Array, column(11, 12, &|v| v), |v| special(v) as f32),
        ),
        (
            "i8",
            column!(Int8Array, column(12, 256, &|v| v), |v| v as i8),
        ),
        (
            "i16",
            column!(Int16Array, column(13, 1 << 16, &|v| v), |v| v as i16),
        ),
        (
            "u32",
            column!(UInt32Array, column(14, 1 << 30, &|v| v), |v| v as u32 * 4),
        ),
        (
            "d",
            column!(Date32Array, column(15, 9000, &|v| v), |v| v as i32),
        ),
        (
            "t",
            column!(
                TimestampMicrosecondArray,
                column(16, 1 << 30, &|v| v),
                |v| v * 1000
            ),
        ),
        (
            "s",
            column!(StringViewArray, column(17, 300, &|v| v), |v| format!(
                "a string of some length {v}"
            )),
        ),
    ];
    let columns = columns.into_iter();
    RecordBatch::try_from_iter_with_nullable(columns.map(|(name, column)| (name, column, true)))
        .unwrap()
}

fn context(rows: &RecordBatch, partitions: usize, batch: usize, direct: bool) -> SessionContext {
    let config = SessionConfig::new()
        .with_target_partitions(partitions)
        .with_batch_size(batch);
    let options = AdapterOptions::throughput_cpu()
        .with_radix_sorts(1)
        .with_direct_windows(direct);
    let builder = SessionStateBuilder::new_with_default_features().with_config(config);
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    let table = MemTable::try_new(rows.schema(), vec![vec![rows.clone()]]).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

async fn planned(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    let plan = frame.create_physical_plan().await;
    plan.unwrap_or_else(|e| panic!("{sql}: {e}"))
}

/// The rows, as text and sorted, or the error.
async fn answer(ctx: &SessionContext, sql: &str) -> Result<Vec<String>, String> {
    let mut rows = ordered(ctx, sql).await?;
    rows.sort_unstable();
    Ok(rows)
}

/// The rows as they come.
async fn ordered(ctx: &SessionContext, sql: &str) -> Result<Vec<String>, String> {
    let plan = planned(ctx, sql).await;
    let schema = plan.schema();
    let batches = collect(plan, ctx.task_ctx()).await;
    let batches = batches.map_err(|e| e.strip_backtrace())?;
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = vec![];
    for batch in batches {
        assert_eq!(batch.schema().fields(), schema.fields(), "{sql}");
        let columns = batch.columns().iter();
        let columns = columns.map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap());
        let columns: Vec<_> = columns.collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<_> = columns.iter().map(|c| c.value(row).to_string()).collect();
            rows.push(cells.join("|"));
        }
    }
    Ok(rows)
}

fn shown(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(false).to_string()
}

/// Functions for any frame.
const AGGREGATES: &[&str] = &[
    "sum(i)", "sum(u)", "sum(m)", "sum(n)", "sum(f)", "sum(o)", "avg(m)", "avg(f)", "avg(o)",
    "count(*)", "count(s)", "count(x)", "min(i)", "max(w)", "min(w)", "max(m)", "min(n)", "min(x)",
    "max(x)", "max(y)", "min(i8)", "max(i16)", "min(u32)", "max(u)", "min(d)", "max(t)",
];

const OTHERS: &[&str] = &[
    "row_number()",
    "rank()",
    "dense_rank()",
    "lag(i)",
    "lag(s, 3)",
    "lead(m)",
    "lead(s, 2)",
    "lead(d, 200)",
    "lag(x, 150)",
    "lag(i, -2)",
    "percent_rank()",
    "cume_dist()",
    "ntile(1)",
    "ntile(4)",
    "ntile(5000)",
];

/// Functions for any frame whose results depend on the order of its rows.
const PLACES: &[&str] = &[
    "first_value(i)",
    "last_value(s)",
    "nth_value(m, 2)",
    "nth_value(d, 40)",
    "nth_value(i, -3)",
];

/// Each list of functions is one operator.
fn queries() -> Vec<String> {
    let mut queries = vec![];
    let orders = ["", "ORDER BY o, id", "ORDER BY o DESC NULLS LAST, id DESC"];
    let frames = [
        "ROWS UNBOUNDED PRECEDING",
        "ROWS BETWEEN 3 PRECEDING AND CURRENT ROW",
        "ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING",
        "ROWS BETWEEN CURRENT ROW AND 1 FOLLOWING",
        "ROWS BETWEEN 0 PRECEDING AND 0 FOLLOWING",
        "ROWS BETWEEN 700 PRECEDING AND 300 FOLLOWING",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 5 FOLLOWING",
        "ROWS BETWEEN 5 PRECEDING AND UNBOUNDED FOLLOWING",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
        "ROWS BETWEEN 4 PRECEDING AND 2 PRECEDING",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 3 PRECEDING",
        "ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING",
        "ROWS BETWEEN 2 FOLLOWING AND UNBOUNDED FOLLOWING",
        "RANGE BETWEEN CURRENT ROW AND CURRENT ROW",
        "RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
        "",
    ];
    let mut add = |functions: &[&str], over: &str| {
        let calls = functions.iter().map(|call| format!("{call} OVER ({over})"));
        let calls: Vec<_> = calls.collect();
        queries.push(format!("SELECT id, {} FROM t", calls.join(", ")));
    };
    for by in ["", "PARTITION BY p"] {
        for order in &orders[1..] {
            for frame in frames {
                add(AGGREGATES, &format!("{by} {order} {frame}"));
                add(PLACES, &format!("{by} {order} {frame}"));
            }
            add(OTHERS, &format!("{by} {order}"));
        }
        add(AGGREGATES, by);
        // Rows that are equal have one result.
        for order in ["ORDER BY o", "ORDER BY s DESC", "ORDER BY x"] {
            add(AGGREGATES, &format!("{by} {order}"));
            add(&["rank()", "dense_rank()"], &format!("{by} {order}"));
        }
    }
    add(
        &["sum(i)", "rank()", "count(*)"],
        "PARTITION BY p, s ORDER BY o",
    );
    add(
        &["sum(i)", "row_number()"],
        "PARTITION BY d ORDER BY t, id ROWS 1 PRECEDING",
    );
    queries
}

/// Frames by the values of the ORDER BY.
fn ranges(orders: usize) -> Vec<String> {
    let mut queries = vec![];
    // A key, and a small and a large distance.
    let keys = [
        ("o", "2", "7"),
        ("id", "3", "90"),
        ("i", "1000000", "90000000"),
        // Some are outside of the type.
        ("w", "1", "9223372036854775807"),
        ("i8", "3", "120"),
        ("u", "1000000", "900000000"),
        ("u32", "4000000", "4000000000"),
        ("m", "10.25", "3000"),
        ("n", "1000000.5", "90000000000"),
        ("f", "0.25", "40"),
        ("x", "0", "2.5"),
        ("y", "1", "3"),
        ("d", "INTERVAL '3 days'", "INTERVAL '2 months 1 day'"),
        ("t", "INTERVAL '1 second'", "INTERVAL '3 minutes'"),
    ];
    for (i, (key, near, far)) in keys.into_iter().enumerate() {
        let all = ["", "DESC", "NULLS FIRST", "DESC NULLS LAST"];
        for order in all.into_iter().cycle().skip(i).take(orders) {
            for frame in [
                format!("{near} PRECEDING AND CURRENT ROW"),
                format!("{far} PRECEDING AND {near} PRECEDING"),
                format!("{far} PRECEDING AND {near} FOLLOWING"),
                format!("CURRENT ROW AND {far} FOLLOWING"),
                format!("{near} FOLLOWING AND {far} FOLLOWING"),
                format!("UNBOUNDED PRECEDING AND {near} PRECEDING"),
                format!("UNBOUNDED PRECEDING AND {far} FOLLOWING"),
                format!("{near} PRECEDING AND UNBOUNDED FOLLOWING"),
            ] {
                let over = format!("PARTITION BY p ORDER BY {key} {order} RANGE BETWEEN {frame}");
                // Rows with the same key come in any order.
                let calls = [
                    "sum(i)",
                    "avg(f)",
                    "sum(f)",
                    "count(*)",
                    "count(s)",
                    "min(i)",
                    "max(x)",
                    &format!("first_value({key})"),
                    &format!("last_value({key})"),
                ]
                .map(|call| format!("{call} OVER ({over})"));
                queries.push(format!("SELECT id, {} FROM t", calls.join(", ")));
            }
        }
    }
    queries
}

async fn compare(rows: i64, shapes: &[(usize, usize)]) {
    let table = table(rows);
    for (i, &(partitions, batch)) in shapes.iter().enumerate() {
        let own = context(&table, partitions, batch, true);
        let datafusion = context(&table, partitions, batch, false);
        // These are many, and slow in DataFusion.
        let orders = match (i, rows) {
            (0, 9..1000) => 4,
            (0, 1000..) => 1,
            _ => 0,
        };
        let ranges = ranges(orders);
        for sql in queries().into_iter().chain(ranges) {
            let plan = shown(&planned(&own, &sql).await);
            assert!(plan.contains("DirectWindowExec"), "{sql}\n{plan}");
            assert!(!plan.contains("WindowAggExec"), "{sql}\n{plan}");
            let plan = shown(&planned(&datafusion, &sql).await);
            assert!(!plan.contains("DirectWindowExec"), "{sql}\n{plan}");
            let expected = answer(&datafusion, &sql).await.unwrap();
            let found = answer(&own, &sql).await.unwrap();
            assert_eq!(expected.len(), rows as usize, "{sql}");
            if let Some(at) = (0..expected.len()).find(|&at| found.get(at) != expected.get(at)) {
                panic!(
                    "{sql}\n{rows} rows in {partitions} partitions, batches of {batch}\n\
                     expected {}\nfound    {:?}",
                    expected[at],
                    found.get(at)
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn few_rows_have_datafusions_results() {
    for rows in [0, 1, 2, 9] {
        compare(rows, &[(1, 8192), (3, 2)]).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn small_batches_have_datafusions_results() {
    compare(700, &[(1, 1), (2, 7), (4, 100)]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_rows_have_datafusions_results() {
    compare(9000, &[(1, 1000), (4, 8192)]).await;
}

/// Windows of opposite orders share a sort, and one of them runs backwards.
#[tokio::test]
async fn windows_that_run_backwards_have_datafusions_results() {
    let table = table(700);
    let own = context(&table, 3, 100, true);
    let datafusion = context(&table, 3, 100, false);
    for frame in [
        "ROWS 3 PRECEDING",
        "RANGE BETWEEN 5 PRECEDING AND 40 FOLLOWING",
    ] {
        for by in ["", "PARTITION BY p"] {
            let calls = |order: &str| {
                let calls = [
                    "first_value(i)",
                    "last_value(s)",
                    "nth_value(m, 2)",
                    "sum(i)",
                ];
                let calls =
                    calls.map(|call| format!("{call} OVER ({by} ORDER BY {order} {frame})"));
                calls.join(", ")
            };
            let (up, down) = (calls("id"), calls("id DESC"));
            let sql =
                format!("SELECT id, lag(d, 2) OVER ({by} ORDER BY id DESC), {up}, {down} FROM t");
            let plan = shown(&planned(&own, &sql).await);
            assert_eq!(plan.matches("SortExec").count(), 1, "{sql}\n{plan}");
            assert!(!plan.contains("WindowAggExec"), "{sql}\n{plan}");
            let expected = answer(&datafusion, &sql).await.unwrap();
            assert_eq!(answer(&own, &sql).await.unwrap(), expected, "{sql}");
        }
    }
}

/// Only what has the same results is replaced.
#[tokio::test]
async fn other_functions_and_frames_are_left_to_datafusion() {
    let table = table(500);
    let own = context(&table, 2, 100, true);
    let datafusion = context(&table, 2, 100, false);
    for call in [
        "sum(i) FILTER (WHERE o > 3) OVER (PARTITION BY p ORDER BY id)",
        "count(*) FILTER (WHERE o > 3) OVER (PARTITION BY p)",
        "sum(i) FILTER (WHERE o > 3) OVER (ORDER BY id ROWS 3 PRECEDING)",
        "count(DISTINCT o) OVER (PARTITION BY p)",
        "sum(i) OVER (ORDER BY o, id GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW)",
        "avg(n) OVER (PARTITION BY p)",
        "min(s) OVER (PARTITION BY p)",
        "lag(i, 1, 5) OVER (ORDER BY id)",
        "lag(i) IGNORE NULLS OVER (ORDER BY id)",
        "lead(i) IGNORE NULLS OVER (ORDER BY id)",
        "lead(i, 0) OVER (ORDER BY id)",
        "lag(i, 0) IGNORE NULLS OVER (ORDER BY id)",
        "first_value(i) IGNORE NULLS OVER (ORDER BY id)",
        "last_value(i) IGNORE NULLS OVER (ORDER BY id)",
        "nth_value(i, 2) IGNORE NULLS OVER (ORDER BY id)",
        // One that it knows does not bring the other along.
        "sum(i) OVER (PARTITION BY p), stddev(o) OVER (PARTITION BY p)",
    ] {
        let sql = format!("SELECT id, {call} FROM t");
        let plan = shown(&planned(&own, &sql).await);
        assert!(!plan.contains("DirectWindowExec"), "{sql}\n{plan}");
        let expected = answer(&datafusion, &sql).await;
        assert_eq!(answer(&own, &sql).await, expected, "{sql}");
    }
}

/// The error of a sum that is too large names it, and a frame that it has left
/// has a result again.
#[tokio::test]
async fn sums_fail_where_datafusions_do() {
    let table = table(300);
    let own = context(&table, 2, 100, true);
    let datafusion = context(&table, 2, 100, false);
    let tables = "(VALUES (1, 9223372036854775807), (2, 0), (3, 1), (4, -5)) v(k, a)";
    for (call, fails) in [
        ("sum(a) OVER (ORDER BY k)", true),
        ("sum(a) OVER ()", false),
        ("sum(a) OVER (ORDER BY k ROWS 1 PRECEDING)", false),
        ("sum(a) OVER (ORDER BY k ROWS 2 PRECEDING)", true),
        ("sum(arrow_cast(a + 5, 'UInt64')) OVER (ORDER BY k)", true),
        (
            "avg(CAST(k AS DECIMAL(20, 0)) * 1000000000) OVER (ORDER BY k)",
            false,
        ),
    ] {
        let sql = format!("SELECT k, {call} FROM {tables}");
        let expected = answer(&datafusion, &sql).await;
        assert_eq!(expected.is_err(), fails, "{sql}: {expected:?}");
        assert_eq!(answer(&own, &sql).await, expected, "{sql}");
    }
}

/// A large OFFSET sorts with the radix sort, and a small LIMIT with a heap.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_large_offset_is_a_radix_sort() {
    let rows = 200_000;
    let table = table(rows).project(&[0, 2, 3, 16]).unwrap();
    let config = || SessionConfig::new().with_target_partitions(4);
    let builder = || SessionStateBuilder::new_with_default_features().with_config(config());
    let own = register(builder(), AdapterOptions::throughput_cpu());
    let contexts = [own, builder()].map(|builder| {
        let ctx = SessionContext::new_with_state(builder.build());
        let parts = (0..4).map(|part| vec![table.slice(part * 50_000, 50_000)]);
        let provider = MemTable::try_new(table.schema(), parts.collect()).unwrap();
        ctx.register_table("t", Arc::new(provider)).unwrap();
        ctx
    });
    for (tail, radix) in [
        ("LIMIT 10", false),
        ("LIMIT 10 OFFSET 300", false),
        ("LIMIT 1000", true),
        ("LIMIT 10 OFFSET 20000", true),
        ("LIMIT 10 OFFSET 199995", true),
        ("LIMIT 10 OFFSET 300000", true),
        ("OFFSET 150000", true),
        ("LIMIT 70000 OFFSET 33000", true),
    ] {
        for order in ["o DESC, id", "s, i NULLS FIRST, id", "id"] {
            let sql = format!("SELECT id, s FROM t ORDER BY {order} {tail}");
            let plan = shown(&planned(&contexts[0], &sql).await);
            assert_eq!(plan.contains("RadixSortExec"), radix, "{sql}\n{plan}");
            assert_eq!(plan.contains("SortPreservingMergeExec"), !radix, "{plan}");
            let expected = ordered(&contexts[1], &sql).await.unwrap();
            let found = ordered(&contexts[0], &sql).await.unwrap();
            assert!(found == expected, "{sql}");
        }
    }
}
