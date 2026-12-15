//! G39: prepared snapshots preserve scalar aggregate joins and cached state.
#![cfg(all(feature = "datafusion", feature = "cpu"))]

use arrow_array::{Decimal128Array, Int64Array, RecordBatch};
use cuberel::datafusion::{
    AdapterOptions, CachedJoinResultExec, JoinResultCache, SnapshotQuery, register,
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const SQL: &str =
    "SELECT id, balance FROM main WHERE balance > (SELECT avg(balance) FROM threshold)";

fn table(balance: Vec<i128>, with_id: bool) -> RecordBatch {
    let decimals = Arc::new(
        Decimal128Array::from(balance)
            .with_precision_and_scale(12, 2)
            .unwrap(),
    );
    if with_id {
        RecordBatch::try_from_iter(vec![
            ("id", Arc::new(Int64Array::from(vec![1, 2, 3])) as _),
            ("balance", decimals as _),
        ])
        .unwrap()
    } else {
        RecordBatch::try_from_iter(vec![("balance", decimals as _)]).unwrap()
    }
}

fn replace_table(ctx: &SessionContext, name: &str, batch: RecordBatch) {
    let _ = ctx.deregister_table(name);
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}

fn rows(batches: &[RecordBatch]) -> Vec<(i64, String)> {
    let options = FormatOptions::default();
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let balances = ArrayFormatter::try_new(batch.column(1).as_ref(), &options).unwrap();
            (0..batch.num_rows()).map(move |i| (ids.value(i), balances.value(i).to_string()))
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

fn count<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(count::<T>).sum::<usize>()
}

fn config() -> SessionConfig {
    let mut config = SessionConfig::new();
    let optimizer = &mut config.options_mut().optimizer;
    optimizer.enable_join_dynamic_filter_pushdown = false;
    optimizer.enable_topk_dynamic_filter_pushdown = false;
    optimizer.enable_aggregate_dynamic_filter_pushdown = false;
    config
}

#[tokio::test(flavor = "multi_thread")]
async fn scalar_nested_loop_snapshot_rebuilds_across_cache_clear_and_replacement() {
    let executor = cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    let cache = JoinResultCache::new_compact(1 << 20, 8);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            AdapterOptions::throughput(executor)
                .with_scalar_subquery_joins(true)
                .with_join_result_cache(cache.clone()),
        )
        .build(),
    );
    replace_table(&ctx, "main", table(vec![10_000, 30_000, 50_000], true));
    replace_table(&ctx, "threshold", table(vec![10_000, 30_000], false));

    let snapshot = SnapshotQuery::prepare(&ctx, SQL)
        .await
        .unwrap()
        .expect("scalar aggregate join plan should be reusable");
    let plan = snapshot.execution_plan().unwrap();
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        count::<datafusion::physical_plan::joins::NestedLoopJoinExec>(&plan) > 0,
        "expected native NestedLoopJoinExec in the prepared plan:\n{shown}"
    );
    assert!(
        count::<CachedJoinResultExec>(&plan) > 0,
        "expected the scalar join to be eligible for result caching:\n{shown}"
    );
    let expected = vec![(2, "300.00".to_string()), (3, "500.00".to_string())];

    assert_eq!(rows(&snapshot.collect().await.unwrap()), expected);
    assert_eq!(rows(&snapshot.collect().await.unwrap()), expected);
    let (left, right) = tokio::join!(snapshot.collect(), snapshot.collect());
    assert_eq!(rows(&left.unwrap()), expected);
    assert_eq!(rows(&right.unwrap()), expected);
    cache.clear();
    assert_eq!(rows(&snapshot.collect().await.unwrap()), expected);

    replace_table(&ctx, "threshold", table(vec![60_000, 80_000], false));
    assert_eq!(rows(&snapshot.collect().await.unwrap()), expected);
    assert!(rows(&ctx.sql(SQL).await.unwrap().collect().await.unwrap()).is_empty());
    assert_eq!(rows(&snapshot.collect().await.unwrap()), expected);
}
