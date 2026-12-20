//! Queries under one memory limit: they spill, wait, start over or stop, but
//! answer as without a limit.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
#[path = "support/settings.rs"]
#[allow(dead_code)]
mod settings;

use cuberel::datafusion::{
    AdapterOptions, AdmissionExec, InputCache, QueryPool, SharedResources, register,
};
use datafusion::{
    arrow::{
        array::{Array, Int64Array, RecordBatch, StringArray},
        util::pretty::pretty_format_batches,
    },
    datasource::MemTable,
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    physical_plan::collect,
    prelude::{SessionConfig, SessionContext},
};
use futures::StreamExt;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const PARTITIONS: usize = 4;
const MB: u64 = 1 << 20;

/// Tables `a` and `b` of `rows` rows with the same distinct keys in another
/// order, so that no plan finds a small build.
fn table(rows: i64, step: i64) -> Arc<MemTable> {
    let parts = (0..PARTITIONS as i64)
        .map(|p| {
            let keys: Vec<i64> = (p..rows).step_by(PARTITIONS).collect();
            keys.chunks(8192)
                .map(|keys| {
                    // A wide range keeps direct addressing out.
                    let key = keys.iter().map(|k| (k * step % rows) * 1_000_003);
                    let value = keys.iter().map(|k| k * step % rows);
                    let text = keys
                        .iter()
                        .map(|k| format!("row number {}", k * step % rows));
                    RecordBatch::try_from_iter([
                        (
                            "k",
                            Arc::new(Int64Array::from_iter_values(key)) as Arc<dyn Array>,
                        ),
                        ("v", Arc::new(Int64Array::from_iter_values(value))),
                        ("s", Arc::new(StringArray::from_iter_values(text))),
                    ])
                    .unwrap()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Arc::new(MemTable::try_new(parts[0][0].schema(), parts).unwrap())
}

fn session(pool: Option<&QueryPool>, set: fn(AdapterOptions) -> AdapterOptions) -> SessionContext {
    let (_, executor) = settings::executors().pop().unwrap();
    let mut builder = SessionStateBuilder::new_with_default_features()
        .with_config(SessionConfig::new().with_target_partitions(PARTITIONS));
    if let Some(pool) = pool {
        let env = RuntimeEnvBuilder::new().with_memory_pool(Arc::new(pool.clone()));
        builder = builder.with_runtime_env(env.build_arc().unwrap());
    }
    let options = AdapterOptions::throughput_with_resources(executor, SharedResources::default());
    SessionContext::new_with_state(register(builder, set(options)).build())
}

fn tables(ctx: &SessionContext, rows: i64) {
    ctx.register_table("a", table(rows, 7)).unwrap();
    ctx.register_table("b", table(rows, 11)).unwrap();
}

async fn run(ctx: &SessionContext, sql: &str) -> Result<String, String> {
    let batches = ctx.sql(sql).await.map_err(|e| e.to_string())?;
    let batches = batches.collect().await.map_err(|e| e.to_string())?;
    Ok(pretty_format_batches(&batches).unwrap().to_string())
}

const JOIN: &str = "SELECT COUNT(*) AS n, SUM(a.v + b.v) AS s, MAX(a.s) AS t, MIN(b.s) AS u \
                    FROM a JOIN b ON a.k = b.k";
const GROUP: &str = "SELECT COUNT(*) AS n, SUM(c) AS c, SUM(m) AS m FROM \
                     (SELECT k, COUNT(*) AS c, MAX(v) AS m FROM a GROUP BY k) g";

#[tokio::test(flavor = "multi_thread")]
async fn a_join_larger_than_the_limit_runs_again_and_spills() {
    let rows = 400_000;
    let free = session(None, |o| o);
    tables(&free, rows);
    let pool = QueryPool::new(16 * MB);
    let tight = session(Some(&pool), |o| o);
    tables(&tight, rows);
    let expected = run(&free, JOIN).await.unwrap();
    assert_eq!(run(&tight, JOIN).await.unwrap(), expected);
    let stats = pool.stats();
    assert_eq!(stats.retried_queries, 1, "{stats:?}");
    assert_eq!(stats.query_bytes, 0, "{stats:?}");
    assert!(stats.peak_bytes <= stats.limit_bytes, "{stats:?}");

    // The node shows the plan that answered, and says so.
    let plan = tight.sql(JOIN).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    collect(plan.clone(), tight.task_ctx()).await.unwrap();
    let node = plan.downcast_ref::<AdmissionExec>().unwrap();
    let shown = datafusion::physical_plan::displayable(node.plan().as_ref())
        .indent(false)
        .to_string();
    assert!(shown.contains("SortMergeJoinExec"), "{shown}");
    let retries = plan.metrics().unwrap().sum_by_name("retries").unwrap();
    assert!(retries.as_usize() >= 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn groups_larger_than_the_limit_spill() {
    let rows = 1_200_000;
    let free = session(None, |o| o);
    tables(&free, rows);
    let pool = QueryPool::new(16 * MB);
    let tight = session(Some(&pool), |o| o);
    tables(&tight, rows);
    assert_eq!(
        run(&tight, GROUP).await.unwrap(),
        run(&free, GROUP).await.unwrap()
    );
    assert_eq!(pool.stats().query_bytes, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_queries_do_not_run_out() {
    let rows = 200_000;
    let free = session(None, |o| o);
    tables(&free, rows);
    let (join, group) = (
        run(&free, JOIN).await.unwrap(),
        run(&free, GROUP).await.unwrap(),
    );
    let pool = QueryPool::new(32 * MB);
    let tight = session(Some(&pool), |o| o);
    tables(&tight, rows);
    let queries = (0..8).map(|i| {
        let (tight, join, group) = (tight.clone(), join.clone(), group.clone());
        tokio::spawn(async move {
            for round in 0..4 {
                let (sql, expected) = match (i + round) % 2 {
                    0 => (JOIN, &join),
                    _ => (GROUP, &group),
                };
                assert_eq!(&run(&tight, sql).await.unwrap(), expected);
            }
        })
    });
    for query in queries.collect::<Vec<_>>() {
        query.await.unwrap();
    }
    assert_eq!(pool.stats().query_bytes, 0, "{:?}", pool.stats());
}

#[tokio::test(flavor = "multi_thread")]
async fn device_memory_counts_and_caches_give_way() {
    let rows = 600_000;
    let pool = QueryPool::new(40 * MB);
    let ctx = session(Some(&pool), |o| {
        o.with_cost_model(None)
            .with_min_device_rows(0)
            .with_input_cache(InputCache::new(32 * MB))
    });
    tables(&ctx, rows);
    let sum = "SELECT SUM(v) AS s, COUNT(k) AS n FROM a WHERE v > 5";
    let first = run(&ctx, sum).await.unwrap();
    let cached = pool.stats();
    assert!(cached.cached_bytes > 0, "{cached:?}");
    assert!(cached.peak_bytes > cached.cached_bytes, "{cached:?}");
    assert_eq!(cached.adapter_bytes, 0, "{cached:?}");
    assert_eq!(run(&ctx, sum).await.unwrap(), first);
    run(&ctx, JOIN).await.unwrap();
    let after = pool.stats();
    assert!(after.evicted_bytes > 0, "{after:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_query_stops_at_its_time_limit() {
    let pool = QueryPool::new(1 << 30).with_timeout(Duration::from_millis(300));
    let ctx = session(Some(&pool), |o| o);
    tables(&ctx, 100_000);
    let start = Instant::now();
    let error = run(&ctx, "SELECT COUNT(*) FROM a, b WHERE a.v * 3 < b.v + a.k")
        .await
        .unwrap_err();
    assert!(error.contains("time limit"), "{error}");
    let took = start.elapsed();
    assert!(took < Duration::from_secs(5), "{took:?}");
    println!("stopped after {took:?}");
    run(&ctx, "SELECT COUNT(*) FROM a").await.unwrap();
}

/// A consumer that reads two results in turn must not wait for itself.
#[tokio::test(flavor = "multi_thread")]
async fn one_consumer_may_read_two_results_in_turn() {
    let pool = QueryPool::new(1 << 30).with_max_queries(1);
    let ctx = session(Some(&pool), |o| o);
    tables(&ctx, 400_000);
    let all = "SELECT a.k, a.s, b.s AS t FROM a JOIN b ON a.k = b.k";
    let mut first = ctx.sql(all).await.unwrap().execute_stream().await.unwrap();
    let mut second = ctx.sql(all).await.unwrap().execute_stream().await.unwrap();
    let (mut n, mut m) = (0, 0);
    loop {
        let (a, b) = (first.next().await, second.next().await);
        n += a
            .iter()
            .map(|b| b.as_ref().unwrap().num_rows())
            .sum::<usize>();
        m += b
            .iter()
            .map(|b| b.as_ref().unwrap().num_rows())
            .sum::<usize>();
        if a.is_none() && b.is_none() {
            break;
        }
    }
    assert_eq!((n, m), (400_000, 400_000));
}
