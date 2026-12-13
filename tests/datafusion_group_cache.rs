//! Device GROUP BY over a shared input cache, against DataFusion's own
//! aggregation: repeated queries reuse the resident uploads of their
//! requests (cut from the memory snapshot itself, so a warm query reads no
//! host input), other arrays never hit, and a failed stream invalidates what
//! it used. String columns reach the device as the codes of the adapter's
//! snapshot dictionary, so they hit while queries share one adapter; other
//! columns hit across fresh adapters too.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Decimal128Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor, ResourceBudget,
    datafusion::{
        AdapterOptions, BatchPolicy, CubeGroupAggregateExec, InputCache, Placement, SharedLimits,
        SharedResources, register,
    },
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const BATCH_ROWS: usize = 1000;
/// 300 batches: the first request (258048 rows) ends inside a batch, so the
/// second starts with a slice of it.
const BATCHES: usize = 300;
/// String key, a decimal argument uploaded as I32, one whose range needs
/// I64, and a nullable Int32: the parts of every request kind of column.
const SQL: &str = "SELECT s, count(*) AS n, sum(d) AS sd, avg(d) AS ad, sum(w) AS sw, \
                   min(q) AS lo, max(q) AS hi FROM t WHERE q > CAST(-400 AS INT) \
                   GROUP BY s ORDER BY s";
/// `g` spans about 3e7 values but holds 30011: under a 65536-group cap,
/// requests are sized to the cap and the second one, arriving with 30011
/// groups held, is split into pieces.
const SPLIT: &str = "SELECT g, count(*) AS n, sum(w) AS sw, sum(d) AS sd FROM t \
                     GROUP BY g ORDER BY g";
/// Two small-domain keys share one word whose groups (8 x 1001) fit the
/// table: resident requests are left uncompleted until materialization.
const PACKED: &str = "SELECT s, q, count(*) AS n, sum(w) AS sw, sum(g) AS sg FROM t \
                      GROUP BY s, q ORDER BY s, q";
/// No string column.
const NUMERIC: &str = "SELECT q, count(*) AS n, sum(d) AS sd, sum(w) AS sw FROM t \
                       GROUP BY q ORDER BY q";

/// `seed` shifts the values, so other seeds give other answers.
fn table(seed: i64) -> Vec<RecordBatch> {
    table_of(BATCHES, seed)
}

fn table_of(batches: usize, seed: i64) -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("d", DataType::Decimal128(12, 2), false),
        Field::new("w", DataType::Decimal128(18, 2), true),
        Field::new("q", DataType::Int32, true),
        Field::new("g", DataType::Int32, false),
    ]));
    (0..batches)
        .map(|b| {
            let rows = (b * BATCH_ROWS) as i64..((b + 1) * BATCH_ROWS) as i64;
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from_iter(rows.clone().map(|r| {
                        (r % 41 != 0).then(|| format!("key {}", (r + seed) % 7))
                    }))),
                    Arc::new(
                        Decimal128Array::from_iter_values(
                            rows.clone()
                                .map(|r| i128::from((r * 37 + seed) % 100_000 - 50_000)),
                        )
                        .with_precision_and_scale(12, 2)
                        .unwrap(),
                    ),
                    Arc::new(
                        Decimal128Array::from_iter(rows.clone().map(|r| {
                            (r % 13 != 0)
                                .then(|| i128::from((r % 5 - 2) * 3_000_000_000 + r + seed))
                        }))
                        .with_precision_and_scale(18, 2)
                        .unwrap(),
                    ),
                    Arc::new(Int32Array::from_iter(rows.clone().map(|r| {
                        (r % 11 != 0).then_some(((r * 7 + seed) % 1000) as i32 - 500)
                    }))),
                    Arc::new(Int32Array::from_iter_values(
                        rows.map(|r| ((r + seed) % 30011) as i32 * 1000),
                    )),
                ],
            )
            .unwrap()
        })
        .collect()
}

fn options(executor: &Executor, cache: &InputCache) -> AdapterOptions {
    AdapterOptions::with_executor(executor.clone())
        .with_group_aggregate_placement(Placement::Device)
        .with_input_cache(cache.clone())
}

fn count(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<CubeGroupAggregateExec>())
        + plan.children().into_iter().map(count).sum::<usize>()
}

/// One fresh session per query (as a server building one per request).
async fn query(
    options: Option<AdapterOptions>,
    batches: &[RecordBatch],
) -> datafusion::common::Result<String> {
    query_sql(options, batches, SQL).await
}

async fn query_sql(
    options: Option<AdapterOptions>,
    batches: &[RecordBatch],
    sql: &str,
) -> datafusion::common::Result<String> {
    Ok(query_plan(options, batches, sql).await?.0)
}

/// The rows and the executed plan, for its metrics.
async fn query_plan(
    options: Option<AdapterOptions>,
    batches: &[RecordBatch],
    sql: &str,
) -> datafusion::common::Result<(String, Arc<dyn ExecutionPlan>)> {
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(BATCH_ROWS);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    let device = options.is_some();
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(batches[0].schema(), vec![batches.to_vec()]).unwrap()),
    )
    .unwrap();
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    assert_eq!(
        count(&plan),
        usize::from(device),
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    );
    let out = collect(plan.clone(), ctx.task_ctx()).await?;
    Ok((pretty_format_batches(&out).unwrap().to_string(), plan))
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    plan.metrics()
        .map(|metrics| {
            metrics
                .iter()
                .filter(|metric| metric.value().name() == name)
                .map(|metric| metric.value().as_usize())
                .sum()
        })
        .unwrap_or(0)
        + plan
            .children()
            .into_iter()
            .map(|child| metric(child, name))
            .sum::<usize>()
}

/// Packed keys whose groups fit the table: warm (resident) requests are
/// completed once, at materialization, with the same answers. (Row errors of
/// uncompleted batches keep batch order: `DeviceGroupTable` tests.)
async fn deferred(executor: Executor) {
    let data = table(0);
    let expected = query_sql(None, &data, PACKED).await.unwrap();
    let cache = InputCache::new(256 << 20);
    let shared = options(&executor, &cache);
    let (cold, plan) = query_plan(Some(shared.clone()), &data, PACKED)
        .await
        .unwrap();
    assert_eq!(cold, expected);
    let text = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(text.contains("packed_keys=2,"), "{text}");
    // Uploads (here the cache misses) are left uncompleted as well.
    assert_eq!(metric(&plan, "group_deferred_completions"), 2);
    for _ in 0..2 {
        let (warm, plan) = query_plan(Some(shared.clone()), &data, PACKED)
            .await
            .unwrap();
        assert_eq!(warm, expected);
        assert_eq!(metric(&plan, "input_cache_hits"), 2);
        assert_eq!(metric(&plan, "group_deferred_completions"), 2);
    }
    let stats = cache.stats();
    assert_eq!((stats.misses, stats.hits), (2, 4), "{stats:?}");

    // Without a cache, the stream holds each uncompleted upload's bytes and
    // releases all of them by the end.
    let resources = SharedResources::new(SharedLimits::default());
    let uncached = AdapterOptions::with_resources(executor.clone(), resources.clone())
        .with_group_aggregate_placement(Placement::Device);
    let (result, plan) = query_plan(Some(uncached.clone()), &data, PACKED)
        .await
        .unwrap();
    assert_eq!(result, expected);
    assert_eq!(metric(&plan, "group_deferred_completions"), 2);
    assert_eq!(metric(&plan, "max_deferred_uploads"), 2);
    assert!(metric(&plan, "max_deferred_upload_bytes") > 0);
    let deferring = resources.snapshot();
    assert_eq!(deferring.device_bytes, 0, "{deferring:?}");

    // Ten requests: at most eight uploads are kept; each later one first
    // retires the oldest (waiting for that request only), so every request
    // is still left uncompleted.
    let long = table_of(2500, 0);
    let long_expected = query_sql(None, &long, PACKED).await.unwrap();
    let (result, plan) = query_plan(Some(uncached), &long, PACKED).await.unwrap();
    assert_eq!(result, long_expected);
    assert_eq!(metric(&plan, "group_deferred_completions"), 10);
    assert_eq!(metric(&plan, "max_deferred_uploads"), 8);
    assert_eq!(resources.snapshot().device_bytes, 0);

    // A limit without room for those holds: requests complete at once,
    // within the limit, with the same answer.
    let limit = deferring.peak_device_bytes - 1;
    let resources = SharedResources::new(SharedLimits {
        max_device_bytes: limit,
        ..SharedLimits::default()
    });
    let tight = AdapterOptions::with_resources(executor.clone(), resources.clone())
        .with_group_aggregate_placement(Placement::Device);
    let (result, plan) = query_plan(Some(tight), &data, PACKED).await.unwrap();
    assert_eq!(result, expected);
    assert!(metric(&plan, "group_deferred_completions") < 2);
    let synchronous = resources.snapshot();
    assert!(synchronous.peak_device_bytes <= limit, "{synchronous:?}");
    assert!(synchronous.rejected_reservations > 0, "{synchronous:?}");
    assert_eq!(synchronous.device_bytes, 0, "{synchronous:?}");
}

/// A GROUP BY over a join: its input is the join's new arrays on every
/// query, never a snapshot's, so the cache serves (and retains) nothing.
const JOINED: &str = "SELECT t.s, count(*) AS n, sum(t.w) AS sw, sum(k.v) AS sv FROM t \
                      JOIN k ON t.q = k.q GROUP BY t.s ORDER BY t.s";

async fn query_joined(
    options: Option<AdapterOptions>,
    batches: &[RecordBatch],
) -> (String, Arc<dyn ExecutionPlan>) {
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(BATCH_ROWS);
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    let device = options.is_some();
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let ctx = SessionContext::new_with_state(builder.build());
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(batches[0].schema(), vec![batches.to_vec()]).unwrap()),
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("q", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]));
    let keys = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values((-500..500).step_by(3))),
            Arc::new(Int32Array::from_iter_values(
                (-500..500).step_by(3).map(|q| q * 7),
            )),
        ],
    )
    .unwrap();
    ctx.register_table(
        "k",
        Arc::new(MemTable::try_new(schema, vec![vec![keys]]).unwrap()),
    )
    .unwrap();
    let plan = ctx
        .sql(JOINED)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(
        count(&plan),
        usize::from(device),
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    );
    let out = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    (pretty_format_batches(&out).unwrap().to_string(), plan)
}

async fn not_snapshot(executor: Executor) {
    let data = table(0);
    let (expected, _) = query_joined(None, &data).await;
    let cache = InputCache::new(256 << 20);
    let shared = options(&executor, &cache);
    for _ in 0..2 {
        let (rows, plan) = query_joined(Some(shared.clone()), &data).await;
        assert_eq!(rows, expected);
        assert_eq!(metric(&plan, "input_cache_misses"), 0);
        assert_eq!(metric(&plan, "input_cache_hits"), 0);
    }
    let stats = cache.stats();
    assert_eq!(
        (stats.entries, stats.misses, stats.hits, stats.bytes),
        (0, 0, 0, 0),
        "{stats:?}"
    );
}

/// A snapshot of three partitions read through four target partitions: the
/// requests are cut from the snapshot itself, never from the input stream
/// (one input batch per request), and warm queries hit every one.
async fn partitioned(executor: Executor) {
    let data = table(0);
    let thirds: Vec<Vec<RecordBatch>> = data.chunks(100).map(<[RecordBatch]>::to_vec).collect();
    let run = |options: Option<AdapterOptions>| {
        let thirds = thirds.clone();
        async move {
            let config = SessionConfig::new()
                .with_target_partitions(4)
                .with_batch_size(BATCH_ROWS);
            let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
            let device = options.is_some();
            if let Some(options) = options {
                builder = register(builder, options);
            }
            let ctx = SessionContext::new_with_state(builder.build());
            ctx.register_table(
                "t",
                Arc::new(MemTable::try_new(thirds[0][0].schema(), thirds).unwrap()),
            )
            .unwrap();
            let plan = ctx
                .sql(SQL)
                .await
                .unwrap()
                .create_physical_plan()
                .await
                .unwrap();
            assert_eq!(
                count(&plan),
                usize::from(device),
                "{}",
                datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
            );
            let out = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
            (pretty_format_batches(&out).unwrap().to_string(), plan)
        }
    };
    let (expected, _) = run(None).await;
    let cache = InputCache::new(256 << 20);
    let shared = options(&executor, &cache);
    for warm in [false, true, true] {
        let (rows, plan) = run(Some(shared.clone())).await;
        assert_eq!(rows, expected);
        assert_eq!(metric(&plan, "input_batches"), 2);
        assert_eq!(metric(&plan, "input_cache_hits"), if warm { 2 } else { 0 });
    }
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.entries),
        (2, 4, 2),
        "{stats:?}"
    );
}

async fn cases(executor: Executor) {
    let data = table(0);
    let expected = query(None, &data).await.unwrap();

    // The first query uploads both requests; later ones through the same
    // adapter upload nothing.
    let cache = InputCache::new(256 << 20);
    let shared = options(&executor, &cache);
    assert_eq!(query(Some(shared.clone()), &data).await.unwrap(), expected);
    let first = cache.stats();
    assert_eq!(
        (first.misses, first.hits, first.entries),
        (2, 0, 2),
        "{first:?}"
    );
    let uploads = executor.stats().upload_calls;
    for _ in 0..2 {
        assert_eq!(query(Some(shared.clone()), &data).await.unwrap(), expected);
    }
    let warm = cache.stats();
    assert_eq!(
        (warm.misses, warm.hits, warm.entries),
        (2, 4, 2),
        "{warm:?}"
    );
    assert_eq!(warm.bytes, first.bytes);
    assert_eq!(
        executor.stats().upload_calls,
        uploads,
        "a hit uploads nothing"
    );

    // Other arrays with the same shape (and other values) never hit.
    let other = table(5);
    let other_expected = query(None, &other).await.unwrap();
    assert_ne!(other_expected, expected);
    assert_eq!(
        query(Some(shared.clone()), &other).await.unwrap(),
        other_expected
    );
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.entries),
        (4, 4, 4),
        "{stats:?}"
    );

    // A fresh adapter has its own dictionary, so its string codes are other
    // arrays: no hit, and still the same answer.
    assert_eq!(
        query(Some(options(&executor, &cache)), &data)
            .await
            .unwrap(),
        expected
    );
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.entries),
        (6, 4, 6),
        "{stats:?}"
    );
    // Without string columns, fresh adapters hit each other's uploads.
    let numeric = query_sql(None, &data, NUMERIC).await.unwrap();
    for _ in 0..2 {
        assert_eq!(
            query_sql(Some(options(&executor, &cache)), &data, NUMERIC)
                .await
                .unwrap(),
            numeric
        );
    }
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.entries),
        (8, 6, 8),
        "{stats:?}"
    );
    // Nor do other numeric arrays of the same shape: only the arrays tell
    // the two snapshots apart.
    let other = table(5);
    let other_numeric = query_sql(None, &other, NUMERIC).await.unwrap();
    assert_ne!(other_numeric, numeric);
    assert_eq!(
        query_sql(Some(options(&executor, &cache)), &other, NUMERIC)
            .await
            .unwrap(),
        other_numeric
    );
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.entries),
        (10, 6, 10),
        "{stats:?}"
    );

    // A failing stream (its first request exceeds an explicit request cap
    // after its input was found resident) commits nothing and invalidates
    // what it used; the next query uploads that request again.
    let capped = shared
        .clone()
        .with_batch_policy(BatchPolicy::new(BATCH_ROWS, BATCH_ROWS).unwrap());
    let error = query(Some(capped), &data).await.unwrap_err().to_string();
    assert!(error.contains("max_request_rows"), "{error}");
    let failed = cache.stats();
    assert!(failed.invalidations >= 1, "{failed:?}");
    assert_eq!(failed.entries, 10 - failed.invalidations, "{failed:?}");
    assert_eq!(query(Some(shared.clone()), &data).await.unwrap(), expected);
    let after = cache.stats();
    assert_eq!(after.entries, 10, "{after:?}");
    assert_eq!(after.misses, failed.misses + failed.invalidations);

    // Requests split into pieces upload each piece, so only the requests
    // accumulated whole are retained (the first, here), and only those hit
    // when the same query comes again; answers are the same either way.
    let split = query_sql(None, &data, SPLIT).await.unwrap();
    let small_table = executor.clone().with_budget(ResourceBudget {
        max_output_rows: 65536,
        ..ResourceBudget::UNLIMITED
    });
    let spill_cache = InputCache::new(256 << 20);
    let spill_options = options(&small_table, &spill_cache);
    for _ in 0..2 {
        assert_eq!(
            query_sql(Some(spill_options.clone()), &data, SPLIT)
                .await
                .unwrap(),
            split
        );
    }
    let stats = spill_cache.stats();
    assert_eq!(
        (stats.inserts, stats.hits, stats.entries),
        (1, 1, 1),
        "{stats:?}"
    );
    assert_eq!(stats.misses, 9, "{stats:?}");

    // A stream canceled after a request completed (its upload pending in the
    // stream's cache use) inserts nothing.
    let big = table_of(1600, 3);
    let big_expected = query(None, &big).await.unwrap();
    let canceled = InputCache::new(512 << 20);
    let canceled_options = options(&executor, &canceled);
    // Upload calls of the whole uncached query (7 requests): canceling past
    // half of them is past the first request's completion and well before
    // the stream ends.
    let base = executor.stats().upload_calls;
    let fresh = options(&executor, &InputCache::new(0));
    assert_eq!(query(Some(fresh), &big).await.unwrap(), big_expected);
    let per_query = executor.stats().upload_calls - base;
    assert!(per_query >= 7, "{per_query}");
    let base = executor.stats().upload_calls;
    let task = tokio::spawn({
        let (options, big) = (canceled_options.clone(), big.clone());
        async move { query(Some(options), &big).await }
    });
    while executor.stats().upload_calls < base + per_query / 2 + 1 {
        assert!(
            !task.is_finished(),
            "the stream ended before its third request"
        );
        tokio::time::sleep(std::time::Duration::from_micros(100)).await;
    }
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    let stats = canceled.stats();
    assert_eq!(
        (stats.inserts, stats.entries, stats.bytes),
        (0, 0, 0),
        "{stats:?}"
    );
    assert_eq!(
        query(Some(canceled_options), &big).await.unwrap(),
        big_expected
    );
    assert_eq!(canceled.stats().entries, 7);

    // A cache smaller than one request retains nothing; answers are the same.
    let tiny = InputCache::new(1);
    let small = options(&executor, &tiny);
    for _ in 0..2 {
        assert_eq!(query(Some(small.clone()), &data).await.unwrap(), expected);
    }
    let stats = tiny.stats();
    assert_eq!(
        (stats.entries, stats.hits, stats.oversized),
        (0, 0, 4),
        "{stats:?}"
    );
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_deferred_completion() {
    deferred(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_deferred_completion() {
    deferred(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_group_input_cache() {
    cases(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_group_input_cache() {
    cases(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_join_input_not_cached() {
    not_snapshot(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_join_input_not_cached() {
    not_snapshot(
        Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(),
    )
    .await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_partitioned_snapshot() {
    partitioned(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_partitioned_snapshot() {
    partitioned(
        Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(),
    )
    .await;
}
