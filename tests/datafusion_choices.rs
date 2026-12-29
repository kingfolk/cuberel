//! Rewrites of the throughput preset that are left out where DataFusion's own
//! operators are faster (`docs/experiments/heldout-2026-12.md`), at the sizes
//! its thresholds are for.
#![cfg(feature = "datafusion")]
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringViewArray};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const PARTITIONS: usize = 4;
const PER_BATCH: i64 = 1 << 16;

fn random(i: i64) -> i64 {
    (i.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64) >> 20).rem_euclid(1 << 40)
}

type Of = fn(i64) -> i64;

/// A table of `rows` rows with these columns, and `text`: one of 500 strings.
fn table(rows: i64, columns: &[(&str, Of)]) -> Arc<MemTable> {
    let mut parts = vec![vec![]; PARTITIONS];
    for (at, start) in (0..rows).step_by(PER_BATCH as usize).enumerate() {
        let of = start..rows.min(start + PER_BATCH);
        let numbers = columns.iter().map(|&(name, value)| {
            let values = Int64Array::from_iter_values(of.clone().map(value));
            (name, Arc::new(values) as ArrayRef)
        });
        let text = of
            .clone()
            .map(|i| format!("a longer string {}", random(i) % 500));
        let text = Arc::new(StringViewArray::from_iter_values(text)) as ArrayRef;
        let batch = RecordBatch::try_from_iter(numbers.chain([("text", text)])).unwrap();
        parts[at % PARTITIONS].push(batch);
    }
    Arc::new(MemTable::try_new(parts[0][0].schema(), parts).unwrap())
}

/// The plan of `sql` with the preset, whose rows are DataFusion's.
async fn plan(tables: &[(&str, Arc<MemTable>)], sql: &str) -> String {
    let config = SessionConfig::new().with_target_partitions(PARTITIONS);
    let builder = SessionStateBuilder::new()
        .with_config(config.clone())
        .with_default_features();
    let state = register(builder, AdapterOptions::throughput_cpu()).build();
    let mut seen = vec![];
    for ctx in [
        SessionContext::new_with_config(config),
        SessionContext::new_with_state(state),
    ] {
        for (name, table) in tables {
            ctx.register_table(*name, table.clone()).unwrap();
        }
        let plan = ctx.sql(sql).await.unwrap();
        let plan = plan.create_physical_plan().await.unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        let rows = collect(plan, ctx.task_ctx()).await.unwrap();
        seen.push((text, pretty_format_batches(&rows).unwrap().to_string()));
    }
    assert_eq!(seen[0].1, seen[1].1, "{sql}\n{}", seen[1].0);
    seen.pop().unwrap().0
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn few_groups_have_no_radix_aggregate() {
    let columns: &[(&str, Of)] = &[
        ("few", |i| random(i) % 3000),
        ("many", |i| random(i) % 300_000),
        // Every four rows in a row have one.
        ("clustered", |i| i / 4),
        // Nine of ten rows have one, and each of the others its own.
        ("skewed", |i| if i % 10 < 9 { 0 } else { i }),
    ];
    let tables = [("t", table(1 << 20, columns))];
    for (keys, radix) in [
        ("few", false),
        ("few % 100, many % 7", false),
        ("many", true),
        ("clustered", true),
        ("skewed", true),
        ("few, clustered % 1000", true),
    ] {
        let sql = format!(
            "SELECT count(*), sum(n), max(s) FROM \
             (SELECT {keys}, count(*) AS n, sum(few) AS s FROM t GROUP BY {keys})"
        );
        let text = plan(&tables, &sql).await;
        assert_eq!(text.contains("RadixAggregateExec"), radix, "{sql}\n{text}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_large_build_for_few_rows_is_not_fused() {
    let part: &[(&str, Of)] = &[("p_key", |i| i)];
    let line: &[(&str, Of)] = &[
        ("l_part", |i| random(i) % 100_000),
        ("l_day", |i| random(i + 7) % 100),
        ("l_price", |i| random(i) % 1000),
    ];
    let tables = [
        ("part", table(100_000, part)),
        ("line", table(1 << 20, line)),
        ("days", table(100, &[("d_key", |i| i)])),
    ];
    for (days, fused) in [(10, false), (90, true)] {
        let sql = format!(
            "SELECT part.text, sum(l_price) AS s FROM line JOIN part ON l_part = p_key \
             WHERE l_day < {days} GROUP BY part.text ORDER BY part.text"
        );
        let text = plan(&tables, &sql).await;
        let joined = text.contains("joins=[l_part = p_key]");
        assert_eq!(joined, fused, "{sql}\n{text}");
    }
    // Two joins would each write their rows.
    let sql = "SELECT part.text, sum(l_price) AS s FROM line JOIN part ON l_part = p_key \
               JOIN days ON l_day = d_key WHERE d_key < 10 GROUP BY part.text ORDER BY part.text";
    let text = plan(&tables, sql).await;
    assert!(
        text.contains("joins=[") && text.contains("l_part = p_key"),
        "{text}"
    );
    assert!(!text.contains("HashJoinExec"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn marked_builds_keep_their_partitions() {
    let customer: &[(&str, Of)] = &[("c_key", |i| i)];
    let orders: &[(&str, Of)] = &[
        ("o_cust", |i| random(i) % 300_000),
        ("o_day", |i| random(i + 3) % 100),
    ];
    let tables = [
        // More rows than DataFusion itself collects.
        ("customer", table(200_000, customer)),
        ("orders", table(1 << 20, orders)),
    ];
    let of = |days: &str| format!("EXISTS (SELECT 1 FROM orders WHERE o_cust = c_key AND {days})");
    let sql = |filter| format!("SELECT count(*), sum(c_key) FROM customer WHERE {filter}");
    // Two orders for each customer.
    let two = format!(
        "{} AND ({} OR c_key = 5)",
        of("o_day < 10"),
        of("o_day >= 60")
    );
    let text = plan(&tables, &sql(two)).await;
    assert!(!text.contains("mode=CollectLeft"), "{text}");
    // A hundred, for few of them.
    let few = format!("c_key < 1000 AND ({} OR c_key = 5)", of("o_day >= 10"));
    let text = plan(&tables, &sql(few)).await;
    assert!(text.contains("mode=CollectLeft"), "{text}");
}
