//! SnapshotQuery keeps immutable MemTable inputs pinned while rebuilding execution state.
#![cfg(feature = "datafusion")]

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::datafusion::SnapshotQuery;
#[cfg(any(feature = "cpu", feature = "metal"))]
use cuberel::datafusion::{
    AdapterOptions, JoinResultCache, SharedResources, register as register_adapter,
};
#[cfg(any(feature = "cpu", feature = "metal"))]
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::{
    common::tree_node::{TreeNode, TreeNodeRecursion},
    datasource::MemTable,
    physical_plan::displayable,
    prelude::{SessionConfig, SessionContext},
};
use futures::TryStreamExt;
use std::sync::Arc;

fn batch(keys: &[i64], values: &[i64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(keys.to_vec())),
            Arc::new(Int64Array::from(values.to_vec())),
        ],
    )
    .unwrap()
}

fn register(ctx: &SessionContext, name: &str, batch: RecordBatch) {
    let _ = ctx.deregister_table(name);
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}

fn rows(batches: &[RecordBatch]) -> Vec<(i64, i64)> {
    let mut rows = batches
        .iter()
        .flat_map(|b| {
            let k = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let v = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..b.num_rows()).map(move |i| (k.value(i), v.value(i)))
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

fn no_dynamic_filters() -> SessionConfig {
    let mut config = SessionConfig::new();
    let optimizer = &mut config.options_mut().optimizer;
    optimizer.enable_join_dynamic_filter_pushdown = false;
    optimizer.enable_topk_dynamic_filter_pushdown = false;
    optimizer.enable_aggregate_dynamic_filter_pushdown = false;
    config
}

async fn must_prepare(ctx: &SessionContext, sql: &str) -> SnapshotQuery {
    let prepared = SnapshotQuery::prepare(ctx, sql).await.unwrap();
    if let Some(query) = prepared {
        return query;
    }
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    panic!(
        "expected eligible query; physical plan:\n{}",
        displayable(plan.as_ref()).indent(true)
    );
}

#[tokio::test]
async fn repeated_concurrent_and_interrupted_runs_rebuild_state() {
    let ctx = SessionContext::new_with_config(no_dynamic_filters());
    register(&ctx, "t", batch(&[3, 1, 2, 1], &[10, 4, 7, 6]));
    register(&ctx, "d", batch(&[1, 2, 3], &[0, 0, 0]));
    let query = must_prepare(
        &ctx,
        "SELECT t.k, sum(t.v) AS total FROM t JOIN d ON t.k = d.k GROUP BY t.k ORDER BY t.k",
    )
    .await;

    let expected = vec![(1, 10), (2, 7), (3, 10)];
    assert_eq!(rows(&query.collect().await.unwrap()), expected);
    let (left, right) = tokio::join!(query.collect(), query.collect());
    assert_eq!(rows(&left.unwrap()), expected);
    assert_eq!(rows(&right.unwrap()), expected);

    let plan = query.execution_plan().unwrap();
    let mut stream = plan.execute(0, query.task_context()).unwrap();
    let _ = stream.try_next().await.unwrap();
    drop(stream);
    drop(plan);
    assert_eq!(rows(&query.collect().await.unwrap()), expected);
}

#[tokio::test]
async fn replacement_does_not_change_pinned_snapshot() {
    let ctx = SessionContext::new();
    register(&ctx, "t", batch(&[1, 2], &[10, 20]));
    let sql = "SELECT k, v FROM t ORDER BY k";
    let pinned = SnapshotQuery::prepare(&ctx, sql)
        .await
        .unwrap()
        .expect("memory scan with sort should be reusable");
    assert_eq!(
        rows(&pinned.collect().await.unwrap()),
        vec![(1, 10), (2, 20)]
    );

    register(&ctx, "t", batch(&[1, 2], &[100, 200]));
    assert_eq!(
        rows(&pinned.collect().await.unwrap()),
        vec![(1, 10), (2, 20)]
    );
    let fresh = SnapshotQuery::prepare(&ctx, sql)
        .await
        .unwrap()
        .expect("replacement is still an immutable memory snapshot");
    assert_eq!(
        rows(&fresh.collect().await.unwrap()),
        vec![(1, 100), (2, 200)]
    );
}

#[tokio::test]
async fn volatile_or_unsupported_plans_are_rejected() {
    let ctx = SessionContext::new();
    register(&ctx, "t", batch(&[1, 2], &[10, 20]));
    for sql in [
        "SELECT k FROM t WHERE random() < 0.5",
        "SELECT now() FROM t",
        "SELECT current_date() FROM t",
        "SELECT k FROM (SELECT * FROM t LIMIT 1) q",
    ] {
        assert!(
            SnapshotQuery::prepare(&ctx, sql).await.unwrap().is_none(),
            "{sql}"
        );
    }

    // Default DataFusion settings attach a top-k dynamic filter to this sort;
    // verify the plan really contains dynamic state before checking rejection.
    register(&ctx, "d", batch(&[1, 2], &[0, 0]));
    let sql = "SELECT t.k, sum(t.v) AS total FROM t JOIN d ON t.k = d.k GROUP BY t.k \
               ORDER BY total DESC LIMIT 1";
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut dynamic_nodes = 0;
    plan.apply(|node| {
        if !node.dynamic_expressions_produced().is_empty() {
            dynamic_nodes += 1;
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert!(
        dynamic_nodes > 0,
        "expected dynamic filter plan: {}",
        displayable(plan.as_ref()).indent(true)
    );
    assert!(SnapshotQuery::prepare(&ctx, sql).await.unwrap().is_none());
}

#[cfg(any(feature = "cpu", feature = "metal"))]
async fn adapter_snapshot_reexecutes(executor: cuberel::Executor) {
    let resources = SharedResources::default();
    let cache = JoinResultCache::new(1 << 20, 8);
    let ctx = SessionContext::new_with_state(
        register_adapter(
            SessionStateBuilder::new_with_default_features().with_config(no_dynamic_filters()),
            AdapterOptions::throughput_with_resources(executor, resources)
                .with_min_device_rows(0)
                .with_join_result_cache(cache.clone()),
        )
        .build(),
    );
    register(&ctx, "t", batch(&[3, 1, 2, 1], &[10, 4, 7, 6]));
    register(&ctx, "d", batch(&[1, 2, 3], &[0, 0, 0]));
    let query = must_prepare(
        &ctx,
        "SELECT t.k, sum(t.v) AS total FROM t JOIN d ON t.k = d.k GROUP BY t.k ORDER BY t.k",
    )
    .await;
    let expected = vec![(1, 10), (2, 7), (3, 10)];
    assert_eq!(rows(&query.collect().await.unwrap()), expected);
    assert_eq!(rows(&query.collect().await.unwrap()), expected);
    cache.clear();
    assert_eq!(rows(&query.collect().await.unwrap()), expected);
    let snapshot = ctx.task_ctx();
    drop(snapshot);
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn adapter_cpu_snapshot_reexecutes_after_cache_clear() {
    let executor = cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    adapter_snapshot_reexecutes(executor).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn adapter_metal_snapshot_reexecutes_after_cache_clear() {
    let executor =
        cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client())
            .unwrap();
    adapter_snapshot_reexecutes(executor).await;
}

#[tokio::test]
async fn prepare_never_executes_statements() {
    let ctx = SessionContext::new();
    register(&ctx, "t", batch(&[1], &[2]));
    for sql in [
        "CREATE TABLE unexpected AS SELECT * FROM t",
        "INSERT INTO t SELECT 3, 4",
        "COPY t TO 'unexpected.csv' STORED AS CSV",
        "SET datafusion.execution.target_partitions = 2",
        "DROP TABLE t",
    ] {
        assert!(
            SnapshotQuery::prepare(&ctx, sql).await.unwrap().is_none(),
            "{sql}"
        );
    }
    assert!(!ctx.table_exist("unexpected").unwrap());
    assert_eq!(ctx.table("t").await.unwrap().count().await.unwrap(), 1);
}
