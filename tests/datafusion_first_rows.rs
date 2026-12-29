//! `DISTINCT ON`, `first_value` and `last_value` with GROUP BY by a sort,
//! against DataFusion's own aggregate.
#![cfg(feature = "datafusion")]
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
    ListArray, RecordBatch, StringArray, StringViewArray, types::Int32Type,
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

/// Many groups by `i`, `x`, `d`, `m`, `s` and `v`, and few by `f` and `b`. `o`
/// has rows that are equal, and `id` has none.
fn table(rows: i64) -> RecordBatch {
    let column = |seed: i64, n: i64| -> Vec<Option<i64>> {
        let row = |row| (mix(row, seed + 50, 9) > 0).then(|| mix(row, seed, n));
        (0..rows).map(row).collect()
    };
    let many = rows / 3 + 1;
    let special = |v| match v {
        0 => f64::NAN,
        1 => -f64::NAN,
        2 => 0.0,
        3 => -0.0,
        4 => f64::INFINITY,
        _ => v as f64 / 4.0,
    };
    let list = |v: Option<i64>| v.map(|v| (0..v % 4).map(|at| Some(at as i32)).collect::<Vec<_>>());
    let text = |v| format!("a key of some length {v}");
    macro_rules! array {
        ($array:ty, $seed:expr, $n:expr, $value:expr) => {
            Arc::new(
                column($seed, $n)
                    .into_iter()
                    .map(|v| v.map($value))
                    .collect::<$array>(),
            ) as ArrayRef
        };
    }
    let money = array!(Decimal128Array, 4, many, i128::from);
    let money = money
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap()
        .clone();
    let columns: [(&str, ArrayRef); 12] = [
        ("id", Arc::new(Int64Array::from_iter_values(0..rows))),
        ("i", array!(Int64Array, 1, many, |v| v - 100)),
        ("x", array!(Float64Array, 2, many, special)),
        ("d", array!(Date32Array, 3, many, |v| v as i32)),
        (
            "m",
            Arc::new(money.with_precision_and_scale(30, 2).unwrap()),
        ),
        ("s", array!(StringArray, 5, many, text)),
        ("v", array!(StringViewArray, 6, many, text)),
        ("f", array!(Int32Array, 7, 5, |v| v as i32)),
        ("b", array!(BooleanArray, 8, 2, |v| v == 0)),
        ("o", array!(Int64Array, 9, 20, |v| v)),
        (
            "w",
            array!(StringArray, 10, 1000, |v| "wide ".repeat(v as usize % 7)),
        ),
        (
            "a",
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
                column(11, 50).into_iter().map(list),
            )),
        ),
    ];
    let columns = columns
        .into_iter()
        .map(|(name, column)| (name, column, true));
    RecordBatch::try_from_iter_with_nullable(columns).unwrap()
}

fn context(rows: &RecordBatch, partitions: usize, batch: usize, ours: bool) -> SessionContext {
    let config = SessionConfig::new()
        .with_target_partitions(partitions)
        .with_batch_size(batch);
    let builder = SessionStateBuilder::new_with_default_features().with_config(config);
    let options = AdapterOptions::throughput_cpu().with_radix_sorts(ours.into());
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    // A sample needs some batches to tell how many groups there are.
    let starts = (0..rows.num_rows()).step_by(500);
    let batches = starts.map(|at| rows.slice(at, 500.min(rows.num_rows() - at)));
    let table = MemTable::try_new(rows.schema(), vec![batches.collect()]).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

async fn planned(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let frame = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    let plan = frame.create_physical_plan().await;
    plan.unwrap_or_else(|e| panic!("{sql}: {e}"))
}

/// Whether the plan has our operator, and the rows as text, sorted.
async fn answer(ctx: &SessionContext, sql: &str) -> (bool, Vec<String>) {
    let plan = planned(ctx, sql).await;
    let shown = displayable(plan.as_ref()).indent(false).to_string();
    let batches = collect(plan, ctx.task_ctx()).await;
    let batches = batches.unwrap_or_else(|e| panic!("{sql}: {e}\n{shown}"));
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = vec![];
    for batch in batches {
        let columns = batch.columns().iter();
        let columns = columns.map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap());
        let columns: Vec<_> = columns.collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<_> = columns.iter().map(|c| c.value(row).to_string()).collect();
            rows.push(cells.join("|"));
        }
    }
    rows.sort_unstable();
    let ours = shown.contains("FirstRowsExec");
    // Then the sort knows that other rows are not needed.
    assert_eq!(ours, shown.contains("first of groups by"), "{sql}\n{shown}");
    (ours, rows)
}

/// Queries that are run by a sort.
fn sorted() -> Vec<String> {
    let mut queries = vec![];
    for key in [
        "i", "d", "m", "s", "v", "i, f", "f, s", "b, v, d", "i % 1000", "id",
    ] {
        let first = key.split(", ").next().unwrap();
        let rest = key.replace(", ", " DESC, ");
        queries.extend([
            format!("SELECT DISTINCT ON ({key}) * FROM t ORDER BY {rest}, o, id"),
            format!("SELECT DISTINCT ON ({key}) w, a FROM t ORDER BY {key}, o DESC NULLS LAST, id"),
            format!("SELECT {key}, last_value(w ORDER BY x, id) FROM t GROUP BY {key}"),
            format!(
                "SELECT {first}, first_value(s ORDER BY o DESC, id), \
                 last_value(x + 1 ORDER BY o, id DESC) AS l FROM t WHERE o > 3 GROUP BY {key}"
            ),
        ]);
    }
    queries.push(
        "SELECT count(*), sum(id) FROM (SELECT DISTINCT ON (i) i, id FROM t ORDER BY i, o, id) a \
         JOIN (SELECT DISTINCT ON (d) d, id AS other FROM t ORDER BY d, o, id) b ON a.id = b.other"
            .into(),
    );
    queries
}

/// Queries that are left to DataFusion.
const OTHERS: &[&str] = &[
    "SELECT DISTINCT ON (f) f, id FROM t ORDER BY f, o, id",
    "SELECT DISTINCT ON (x) * FROM t ORDER BY x, o, id",
    "SELECT first_value(s ORDER BY id) FROM t",
    "SELECT i, first_value(s ORDER BY id), count(*) FROM t GROUP BY i",
    "SELECT i, first_value(s ORDER BY id), first_value(s ORDER BY o, id) FROM t GROUP BY i",
    "SELECT i, first_value(s ORDER BY id), last_value(s ORDER BY id) FROM t GROUP BY i",
    "SELECT i, first_value(s ORDER BY id) FILTER (WHERE o > 3) FROM t GROUP BY i",
    "SELECT i, first_value(s ORDER BY id) IGNORE NULLS FROM t GROUP BY i",
    "SELECT i, d, first_value(s ORDER BY id) FROM t GROUP BY GROUPING SETS ((i), (d))",
    "SELECT DISTINCT ON (a) a, id FROM t ORDER BY a, id",
];

#[tokio::test]
async fn first_rows_of_a_sort_are_datafusions() {
    for (rows, partitions, batch) in [(3000, 4, 100), (3000, 3, 8192), (20_000, 8, 1000)] {
        let table = table(rows);
        let expected = context(&table, partitions, batch, false);
        let ours = context(&table, partitions, batch, true);
        for sql in sorted() {
            let ((other, a), (replaced, b)) =
                (answer(&expected, &sql).await, answer(&ours, &sql).await);
            assert!(replaced && !other, "{sql}, {rows} rows");
            assert_eq!(
                a, b,
                "{sql}, {rows} rows, {partitions} partitions, batches of {batch}"
            );
        }
        for sql in OTHERS {
            let ((_, a), (replaced, b)) = (answer(&expected, sql).await, answer(&ours, sql).await);
            assert!(!replaced, "{sql}");
            assert_eq!(
                a, b,
                "{sql}, {rows} rows, {partitions} partitions, batches of {batch}"
            );
        }
    }
}

/// Every row is the first one, or there is none.
#[tokio::test]
async fn small_and_empty_inputs() {
    for rows in [0, 1, 2, 30] {
        let table = table(rows);
        let expected = context(&table, 4, 10, false);
        let ours = context(&table, 4, 10, true);
        for sql in sorted() {
            let ((_, a), (_, b)) = (answer(&expected, &sql).await, answer(&ours, &sql).await);
            assert_eq!(a, b, "{sql}, {rows} rows");
        }
    }
}
