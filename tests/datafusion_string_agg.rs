//! `string_agg` with GROUP BY, against DataFusion's own accumulator.
#![cfg(feature = "datafusion")]
use arrow_array::{
    ArrayRef, Int64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext, col},
};
use std::sync::Arc;

/// A number below `n` that looks random.
fn mix(row: i64, seed: i64, n: i64) -> i64 {
    let mixed = (row + seed * 1_000_003).wrapping_mul(0x5851_f42d_4c95_7f2d);
    ((mixed as u64 >> 33) % n as u64) as i64
}

/// Rows ordered by `k`, with many groups by `k` and few by `f`. Some values
/// are NULL, some empty and some longer than what is allocated at once.
fn table(rows: i64) -> RecordBatch {
    let value = |row| match mix(row, 1, 12) {
        0 => None,
        1 | 2 => Some(String::new()),
        3 => Some("\u{e9}\u{4e2d}\u{6587}".repeat(mix(row, 2, 9) as usize)),
        4 if mix(row, 3, 700) == 0 => Some(format!("{row}-").repeat(60_000)),
        _ => Some(format!("v{}", mix(row, 4, 1000))),
    };
    let values: Vec<_> = (0..rows).map(value).collect();
    // One group has no value at all.
    let only_null = |row: &i64| mix(*row, 5, 7) == 3;
    let sparse = (0..rows).map(|row| values[row as usize].clone().filter(|_| !only_null(&row)));
    let columns: [(&str, ArrayRef); 7] = [
        ("id", Arc::new(Int64Array::from_iter_values(0..rows))),
        (
            "k",
            Arc::new(Int64Array::from_iter_values((0..rows).map(|row| row / 5))),
        ),
        (
            "f",
            Arc::new(
                (0..rows)
                    .map(|row| Some(mix(row, 5, 7)).filter(|f| *f > 0))
                    .collect::<Int64Array>(),
            ),
        ),
        (
            "s",
            Arc::new(StringArray::from_iter(values.iter().cloned())),
        ),
        (
            "l",
            Arc::new(LargeStringArray::from_iter(values.iter().cloned())),
        ),
        (
            "v",
            Arc::new(StringViewArray::from_iter(values.iter().cloned())),
        ),
        ("n", Arc::new(StringArray::from_iter(sparse))),
    ];
    let columns = columns
        .into_iter()
        .map(|(name, column)| (name, column, true));
    RecordBatch::try_from_iter_with_nullable(columns).unwrap()
}

fn context(rows: &RecordBatch, config: &SessionConfig, sorted: bool, ours: bool) -> SessionContext {
    let builder = SessionStateBuilder::new_with_default_features().with_config(config.clone());
    let builder = if ours {
        register(builder, AdapterOptions::throughput_cpu())
    } else {
        builder
    };
    let ctx = SessionContext::new_with_state(builder.build());
    let mut table = MemTable::try_new(rows.schema(), vec![vec![rows.clone()]]).unwrap();
    if sorted {
        table = table.with_sort_order(vec![vec![col("k").sort(true, false)]]);
    }
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

/// The rows as text, sorted, or the error.
async fn answer(ctx: &SessionContext, sql: &str) -> Result<Vec<String>, String> {
    let frame = ctx.sql(sql).await.map_err(|e| e.strip_backtrace())?;
    let batches = frame.collect().await.map_err(|e| e.strip_backtrace())?;
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = vec![];
    for batch in batches {
        for column in batch.columns() {
            column.to_data().validate_full().unwrap();
        }
        let columns = batch.columns().iter();
        let columns = columns.map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap());
        let columns: Vec<_> = columns.collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<_> = columns.iter().map(|c| c.value(row).to_string()).collect();
            rows.push(cells.join("|"));
        }
    }
    rows.sort_unstable();
    Ok(rows)
}

const QUERIES: &[&str] = &[
    "SELECT k, string_agg(s, ',') FROM t GROUP BY k",
    "SELECT k, string_agg(l, ''), string_agg(v, ' \u{e9} '), count(*) FROM t GROUP BY k",
    "SELECT k, string_agg(v, ',') FILTER (WHERE id % 3 = 0) FROM t GROUP BY k",
    "SELECT k, string_agg(n, ',') FILTER (WHERE nullif(id % 3, 1) = 0) FROM t GROUP BY k",
    "SELECT f, string_agg(s, ',') FROM t GROUP BY f",
    "SELECT f, string_agg(n, '--'), string_agg(v, NULL) FROM t GROUP BY f",
    "SELECT f, string_agg(l, ',') FILTER (WHERE s <> '') FROM t GROUP BY f",
    "SELECT id, string_agg(s, ',') FROM t GROUP BY id",
    "SELECT k, f, string_agg(s, ',') FROM t GROUP BY GROUPING SETS ((k), (f), ())",
    // Others are left to the function that was there.
    "SELECT string_agg(s, ',') FROM t",
    "SELECT f, string_agg(s, ',' ORDER BY id DESC) FROM t GROUP BY f",
    "SELECT k, string_agg(DISTINCT s, ',' ORDER BY s) FROM t GROUP BY k",
    "SELECT id, string_agg(v, ',') OVER (PARTITION BY f ORDER BY id ROWS 2 PRECEDING) FROM t",
    "SELECT f, string_agg(s, v) FROM t GROUP BY f",
    "SELECT f, string_agg(id, ',') FROM t GROUP BY f",
];

/// With one input partition the values have one order, whose results can be
/// compared. The many batches of the output partitions, and rows in the order
/// of the groups, make the accumulator hand on some groups before others.
#[tokio::test]
async fn strings_are_appended_in_the_order_of_the_rows() {
    for rows in [0, 1, 40, 9000] {
        let table = table(rows);
        for (batch, sorted) in [(8192, false), (100, false), (100, true)] {
            let config = SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(batch);
            let expected = context(&table, &config, sorted, false);
            let ours = context(&table, &config, sorted, true);
            for sql in QUERIES {
                let (a, b) = (answer(&expected, sql).await, answer(&ours, sql).await);
                assert!(
                    a == b,
                    "{sql}, {rows} rows, batches of {batch}, sorted: {sorted}"
                );
            }
        }
    }
}

/// With more partitions the partial strings meet in any order, so only the
/// lengths are the same.
#[tokio::test]
async fn partitions_lose_no_value() {
    let table = table(20_000);
    for skipped in [false, true] {
        let mut config = SessionConfig::new()
            .with_target_partitions(5)
            .with_batch_size(128);
        // Hands every row on as a state of its own.
        let options = &mut config.options_mut().execution;
        options.skip_partial_aggregation_probe_rows_threshold = if skipped { 0 } else { 1 << 30 };
        options.skip_partial_aggregation_probe_ratio_threshold = 0.0;
        let expected = context(&table, &config, false, false);
        let ours = context(&table, &config, false, true);
        for (keys, value) in [("k", "s"), ("k", "n"), ("f", "v"), ("f", "n"), ("id", "l")] {
            for filter in ["", " FILTER (WHERE nullif(id % 3, 1) = 0)"] {
                let sql = format!(
                    "SELECT {keys}, length(string_agg({value}, ', '){filter}) FROM t GROUP BY {keys}"
                );
                let (a, b) = (answer(&expected, &sql).await, answer(&ours, &sql).await);
                assert_eq!(a.as_ref().map(Vec::len), b.as_ref().map(Vec::len), "{sql}");
                assert!(a == b, "{sql}, skipped: {skipped}");
            }
        }
    }
}
