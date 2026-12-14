//! Regression cases for snapshot identity, error preservation and memory limits.
#![cfg(all(feature = "datafusion", feature = "cpu"))]
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, SharedResources, register},
};
use datafusion::{
    arrow::array::{ArrayRef, Int64Array, RecordBatch},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;
fn batch(keys: Vec<i64>) -> RecordBatch {
    RecordBatch::try_from_iter([("k", Arc::new(Int64Array::from(keys)) as ArrayRef)]).unwrap()
}
fn context(enabled: bool, cluster: bool, semi: bool, metal: bool) -> SessionContext {
    let cfg = SessionConfig::new()
        .with_target_partitions(2)
        .with_batch_size(1024);
    let builder = SessionStateBuilder::new_with_default_features().with_config(cfg);
    let opts = AdapterOptions::throughput_with_resources(
        Executor::new(if metal {
            #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
            unreachable!();
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            cubecl::Device::metal(Default::default()).unwrap().client()
        } else {
            cubecl::Device::cpu().unwrap().client()
        })
        .unwrap(),
        SharedResources::default(),
    )
    .with_clustered_aggregates(cluster)
    .with_semi_join_pushdown(semi);
    SessionContext::new_with_state(
        if enabled {
            register(builder, opts)
        } else {
            builder
        }
        .build(),
    )
}
async fn run(ctx: &SessionContext, sql: &str) -> datafusion::error::Result<Vec<RecordBatch>> {
    let p = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    collect(p, ctx.task_ctx()).await
}
async fn cluster(metal: bool) {
    let a = batch((0..5000).collect());
    let b = batch((5000..10000).collect());
    let c = batch((9999..15000).collect());
    for (name, enabled, cluster, i) in [
        ("prime", true, true, 0),
        ("oracle", false, false, 1),
        ("off", true, false, 1),
        ("on", true, true, 1),
    ] {
        let ctx = context(enabled, cluster, false, metal);
        let rows = if i == 0 {
            vec![vec![a.clone()], vec![b.clone(), c.clone()]]
        } else {
            vec![vec![a.clone(), b.clone()], vec![c.clone()]]
        };
        ctx.register_table("t", Arc::new(MemTable::try_new(a.schema(), rows).unwrap()))
            .unwrap();
        ctx.register_batch("d", batch((0..100000).collect()))
            .unwrap();
        let result = run(&ctx,"select count(*) as answer from d where k in (select k from t group by k having count(*) > 1)").await.unwrap();
        let answer = result[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(answer.values().as_ref(), &[1], "{name} metal={metal}");
    }
}
async fn semi(metal: bool) {
    for (name, enabled, semi) in [
        ("oracle", false, false),
        ("off", true, false),
        ("on", true, true),
    ] {
        let ctx = context(enabled, false, semi, metal);
        let rows = RecordBatch::try_from_iter([
            (
                "k",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            ),
            (
                "v",
                Arc::new(Int64Array::from(vec![1, 0, 1, 1])) as ArrayRef,
            ),
        ])
        .unwrap();
        ctx.register_batch("t", rows).unwrap();
        ctx.register_batch("d", batch((1..10000).collect()))
            .unwrap();
        ctx.register_batch("s", batch(vec![1, 3])).unwrap();
        let err = run(
            &ctx,
            "select t.k from d join t on d.k=t.k where 10 / t.v > 1 and t.k in (select k from s)",
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("Divide by zero"),
            "{name} metal={metal}: {err}"
        );
    }
}
#[tokio::test]
async fn partition_boundaries_and_filter_errors_cpu() {
    cluster(false).await;
    semi(false).await;
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test]
async fn partition_boundaries_and_filter_errors_metal() {
    cluster(true).await;
    semi(true).await;
}
#[tokio::test]
async fn distinct_memory_scan_projections() {
    use cuberel::datafusion::QueryCostModel;
    let ctx = context(false, false, false, false);
    let a = RecordBatch::try_from_iter([
        (
            "k",
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef,
        ),
        (
            "v",
            Arc::new(Int64Array::from(vec![1, 0, 1, 1])) as ArrayRef,
        ),
    ])
    .unwrap();
    ctx.register_batch("x", a).unwrap();
    let m = QueryCostModel::new(5);
    for name in ["k", "v"] {
        let p = ctx
            .sql(&format!("select {name} from x"))
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert_eq!(m.choice(&p), None);
        if name == "k" {
            assert!(m.record(&p, &[1], &[10]));
            assert!(m.choice(&p).is_some());
        }
    }
}
#[tokio::test]
async fn large_literals_and_variable_width_output_respect_limits() {
    use cuberel::datafusion::JoinResultCache;
    use datafusion::arrow::array::StringArray;
    for cache_on in [true, false] {
        let builder = SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1));
        let cache = JoinResultCache::new(64 * 1024, 2);
        let opts = AdapterOptions::throughput_with_resources(
            Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap(),
            SharedResources::default(),
        );
        let opts = if cache_on {
            opts.with_join_result_cache(cache.clone())
        } else {
            opts.with_shared_subplans(1024)
        };
        let ctx = SessionContext::new_with_state(register(builder, opts).build());
        let a = RecordBatch::try_from_iter([
            ("k", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
            (
                "s",
                Arc::new(StringArray::from(vec![
                    "a".repeat(256000),
                    "z".repeat(256000),
                ])) as ArrayRef,
            ),
        ])
        .unwrap();
        ctx.register_batch("a", a).unwrap();
        ctx.register_batch("b", batch(vec![1, 2])).unwrap();
        let sql = if cache_on {
            format!(
                "select a.k from a join b on a.k=b.k where a.s <> '{}'",
                "g".repeat(300000)
            )
        } else {
            "select a.s from a join b on a.k=b.k union all select a.s from a join b on a.k=b.k"
                .to_owned()
        };
        let p = ctx
            .sql(&sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let task = ctx.task_ctx();
        let text = displayable(p.as_ref()).indent(true).to_string();
        if !cache_on {
            assert!(!text.contains("SharedSubplanExec"));
        }
        let batches = collect(p, task).await.unwrap();
        let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        if cache_on {
            assert_eq!(rows, 2);
            let stats = cache.stats();
            assert_eq!((stats.entries, stats.host_bytes, stats.refused), (0, 0, 1));
        } else {
            assert_eq!(rows, 4);
            assert!(batches.iter().all(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .iter()
                    .all(|v| v.unwrap().len() == 256000)
            }));
        }
    }
}
