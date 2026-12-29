//! Memory scans whose partitions share one list of rows
//! ([`cuberel::datafusion::BalancedScanExec`]).
#![cfg(feature = "datafusion")]
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringViewArray, cast::AsArray};
use cuberel::datafusion::{AdapterOptions, register};
use datafusion::{
    arrow::{datatypes::Int64Type, util::pretty::pretty_format_batches},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable, execution_plan::reset_plan_states},
    prelude::{SessionConfig, SessionContext, col},
};
use futures::StreamExt;
use std::{collections::BTreeSet, sync::Arc};

const ROWS: i64 = 100_000;
const PARTITIONS: usize = 4;

fn table() -> MemTable {
    let batch = |of: std::ops::Range<i64>| {
        let ids = Arc::new(Int64Array::from_iter_values(of.clone())) as ArrayRef;
        let keys = Arc::new(Int64Array::from_iter_values(of.clone().map(|i| i % 1000)));
        let text = of.map(|i| (i % 7 != 0).then(|| format!("a text of some length {i}")));
        let text = Arc::new(text.collect::<StringViewArray>()) as ArrayRef;
        RecordBatch::try_from_iter_with_nullable([
            ("id", ids, false),
            ("k", keys, false),
            ("s", text, true),
        ])
        .unwrap()
    };
    // The first partition has most rows, in batches longer than a piece, and
    // the last has none.
    let parts = vec![
        vec![batch(0..70_000), batch(70_000..70_000)],
        vec![batch(70_000..70_001), batch(70_001..90_000)],
        vec![batch(90_000..ROWS)],
        vec![],
    ];
    MemTable::try_new(parts[0][0].schema(), parts).unwrap()
}

fn context(table: MemTable) -> SessionContext {
    // Without the rewrites that read a scan themselves.
    let options = AdapterOptions::throughput_cpu()
        .with_balanced_scans(1)
        .with_fused_aggregates(0);
    let config = SessionConfig::new().with_target_partitions(PARTITIONS);
    let builder = SessionStateBuilder::new()
        .with_config(config)
        .with_default_features();
    let ctx = SessionContext::new_with_state(register(builder, options).build());
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

async fn plan(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, String) {
    let plan = ctx.sql(sql).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    (plan, text)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn balanced_scans_read_each_row_once() {
    let ctx = context(table());
    let plain = SessionContext::new();
    plain.register_table("t", Arc::new(table())).unwrap();
    for sql in [
        "SELECT count(*), sum(id), sum(id * id) FROM t WHERE id % 3 <> 1",
        "SELECT k, count(*) AS n, sum(id) AS s FROM t GROUP BY k ORDER BY k",
        "SELECT a.k, count(*) AS n FROM t a JOIN t b ON a.id = b.id + 5 GROUP BY a.k ORDER BY a.k",
        "SELECT s FROM t WHERE k = 5 ORDER BY s",
    ] {
        let (plan, text) = plan(&ctx, sql).await;
        assert!(text.contains("BalancedScanExec"), "{sql}\n{text}");
        let expected = plain.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = pretty_format_batches(&expected).unwrap().to_string();
        // Twice in one execution's context, and in another's.
        let task = ctx.task_ctx();
        for task in [task.clone(), task, ctx.task_ctx()] {
            let again = reset_plan_states(plan.clone()).unwrap();
            let got = collect(again, task).await.unwrap();
            let got = pretty_format_batches(&got).unwrap().to_string();
            assert_eq!(got, expected, "{sql}\n{text}");
        }
    }
}

/// The scan of `sql`'s plan.
async fn scan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let (mut at, text) = plan(ctx, sql).await;
    while at.name() != "BalancedScanExec" {
        at = at.children().first().expect(&text).to_owned().clone();
    }
    at
}

#[tokio::test]
async fn a_partition_takes_what_others_leave() {
    let ctx = context(table());
    let scan = scan(&ctx, "SELECT id FROM t WHERE id >= 0 ORDER BY id").await;
    let ids = |batch: &RecordBatch| {
        batch
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .to_vec()
    };
    // The last partition of the table has no rows; here it has all the others
    // do not take.
    let task = ctx.task_ctx();
    let mut first = scan.execute(0, task.clone()).unwrap();
    let mut seen: Vec<i64> = ids(&first.next().await.unwrap().unwrap());
    let mut last = scan.execute(PARTITIONS - 1, task.clone()).unwrap();
    while let Some(batch) = last.next().await {
        seen.extend(ids(&batch.unwrap()));
    }
    assert!(first.next().await.is_none());
    assert_eq!(seen.len() as i64, ROWS);
    assert_eq!(seen.into_iter().collect::<BTreeSet<_>>().len() as i64, ROWS);
    // Opened again before every other was: a new scan, of all rows.
    let mut rows = 0;
    for partition in 0..PARTITIONS {
        let mut stream = scan.execute(partition, task.clone()).unwrap();
        while let Some(batch) = stream.next().await {
            rows += batch.unwrap().num_rows() as i64;
        }
    }
    assert_eq!(rows, ROWS);
}

#[tokio::test]
async fn some_scans_keep_their_partitions() {
    let ctx = context(table());
    for sql in [
        // Each group allocates its string.
        "SELECT k, min(s) FROM t GROUP BY k",
        "SELECT k, max(s) FROM t WHERE id > 5 GROUP BY k",
        "SELECT k, first_value(id ORDER BY s) FROM t GROUP BY k",
        // A table made of these rows has them in this order.
        "SELECT id, k + 1 FROM t WHERE k < 500",
        // A scan with a limit stops at it.
        "SELECT id FROM t LIMIT 10",
    ] {
        let (_, text) = plan(&ctx, sql).await;
        assert!(!text.contains("BalancedScanExec"), "{sql}\n{text}");
    }
    let sorted = table().with_sort_order(vec![vec![col("id").sort(true, false)]]);
    let ctx = context(sorted);
    let (_, text) = plan(&ctx, "SELECT id FROM t WHERE k = 5 ORDER BY id").await;
    assert!(!text.contains("BalancedScanExec"), "{text}");
}
