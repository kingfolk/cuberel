//! SQL-level input cache behavior against DataFusion CPU as the oracle.
use super::{InputCache, InputCacheStats};
use crate::{
    Executor,
    datafusion::{AdapterOptions, SharedResources, register},
};
use ::datafusion::{
    arrow::util::pretty::pretty_format_batches,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext},
};
use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;

const SQL: &str = "SELECT sum(y) AS total, count(*) AS n, count(y) AS valid, min(y) AS lo, \
                   max(y) AS hi FROM t WHERE x < CAST(50 AS INT)";

/// `batches` batches of `rows` rows; x cycles 0..100, y is NULL every fifth
/// row. `seed` shifts y so different seeds give different answers.
fn table(batches: usize, rows: usize, seed: i32) -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, true),
    ]));
    (0..batches)
        .map(|b| {
            let base = (b * rows) as i32;
            let x = Int32Array::from_iter((0..rows as i32).map(|i| Some((base + i) % 100)));
            let y = Int32Array::from_iter(
                (0..rows as i32).map(|i| ((base + i) % 5 != 0).then_some((base + i) * 3 + seed)),
            );
            RecordBatch::try_new(schema.clone(), vec![Arc::new(x), Arc::new(y)]).unwrap()
        })
        .collect()
}

async fn query(options: Option<AdapterOptions>, parts: &[RecordBatch]) -> String {
    query_sql(options, parts, SQL).await
}

async fn query_sql(options: Option<AdapterOptions>, parts: &[RecordBatch], sql: &str) -> String {
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(parts[0].num_rows());
    let mut builder = SessionStateBuilder::new_with_default_features().with_config(config);
    if let Some(options) = options {
        builder = register(builder, options);
    }
    let context = SessionContext::new_with_state(builder.build());
    context
        .register_table(
            "t",
            Arc::new(MemTable::try_new(parts[0].schema(), vec![parts.to_vec()]).unwrap()),
        )
        .unwrap();
    let out = context.sql(sql).await.unwrap().collect().await.unwrap();
    pretty_format_batches(&out).unwrap().to_string()
}

/// A fresh adapter per query, as a server building one session per request,
/// sharing `cache`.
fn options(executor: &Executor, cache: &InputCache) -> AdapterOptions {
    AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
        .with_min_device_rows(0)
        .with_cost_model(None)
        .with_aggregate_request_rows(4096)
        .with_input_cache(cache.clone())
}

async fn cases(executor: Executor) {
    let parts = table(6, 4096, 0);
    let expected = query(None, &parts).await;

    // Repeated queries over one table: the first uploads every batch, later
    // ones upload nothing and return the same answer as the CPU.
    let cache = InputCache::new(64 << 20);
    let first = query(Some(options(&executor, &cache)), &parts).await;
    assert_eq!(first, expected);
    let after_first = cache.stats();
    assert_eq!(after_first.misses, 6, "{after_first:?}");
    assert_eq!(after_first.hits, 0);
    assert_eq!(after_first.entries, 6);
    assert!(after_first.bytes > 0 && after_first.bytes <= 64 << 20);
    let uploads = executor.stats().upload_calls;
    for _ in 0..2 {
        assert_eq!(
            query(Some(options(&executor, &cache)), &parts).await,
            expected
        );
    }
    let after = cache.stats();
    assert_eq!(after.hits, 12, "{after:?}");
    assert_eq!(after.misses, 6);
    assert_eq!(after.entries, 6);
    assert_eq!(after.bytes, after_first.bytes);
    assert_eq!(
        executor.stats().upload_calls,
        uploads,
        "a hit uploads nothing"
    );

    // Equal shapes, different arrays (and different values): never a hit.
    let other = table(6, 4096, 7);
    let other_expected = query(None, &other).await;
    assert_ne!(other_expected, expected);
    assert_eq!(
        query(Some(options(&executor, &cache)), &other).await,
        other_expected
    );
    let stats = cache.stats();
    assert_eq!(stats.hits, 12, "{stats:?}");
    assert_eq!(stats.misses, 12);
    assert_eq!(stats.entries, 12);

    // Slices of the same buffers at another offset are other inputs.
    let shifted: Vec<_> = parts.iter().map(|b| b.slice(1, 4000)).collect();
    let shifted_expected = query(None, &shifted).await;
    assert_ne!(shifted_expected, expected);
    assert_eq!(
        query(Some(options(&executor, &cache)), &shifted).await,
        shifted_expected
    );
    assert_eq!(cache.stats().hits, 12);

    // Clearing drops every entry; the next query uploads again.
    cache.clear();
    assert_eq!(cache.stats().entries, 0);
    assert_eq!(cache.stats().bytes, 0);
    assert_eq!(
        query(Some(options(&executor, &cache)), &parts).await,
        expected
    );
    assert_eq!(cache.stats().entries, 6);

    // A capacity below the table: occupancy never exceeds it, the least
    // recently used entries go, and answers stay correct.
    let per_batch = after_first.bytes / 6;
    let small = InputCache::new(per_batch * 2 + per_batch / 2);
    for _ in 0..3 {
        assert_eq!(
            query(Some(options(&executor, &small)), &parts).await,
            expected
        );
        let stats = small.stats();
        assert!(stats.bytes <= stats.capacity_bytes, "{stats:?}");
        assert_eq!(stats.entries, 2);
    }
    let stats = small.stats();
    assert_eq!(stats.hits + stats.misses, 18, "{stats:?}");
    assert_eq!(stats.inserts - stats.evictions, 2);
    assert!(stats.evictions > 0);

    // Only the first pass churns. Both retained ranges survive until
    // the second and third scans reach them.
    assert_eq!(stats.hits, 4, "{stats:?}");
    assert_eq!(stats.evictions, 4, "{stats:?}");
    // A new scan of this prefix should retain only its invalidation
    // key. Use an earlier upload of the same snapshot as the miss.
    {
        let victim = small.lock().oldest().unwrap().clone();
        let (pin, batch) = {
            let state = cache.lock();
            let (key, entry) = state
                .entries
                .iter()
                .find(|(key, _)| key.precedes(&victim))
                .expect("earlier range in full cache");
            (
                super::Pinned {
                    key: key.clone(),
                    arrays: vec![],
                },
                entry.batch.clone(),
            )
        };
        let mut pending = super::WindowCache::new(&small);
        pending.miss(pin, batch);
        assert!(pending.pending.is_empty());
        assert_eq!(pending.used.len(), 1);
        drop(pending);
        assert_eq!(small.stats(), stats);
    }
    // The suffix belongs to this snapshot only. A different snapshot
    // must still be able to displace it and benefit on the next pass.
    let fresh = table(6, 4096, 19);
    let reference = query(None, &fresh).await;
    for hits in [4, 6] {
        assert_eq!(
            query(Some(options(&executor, &small)), &fresh).await,
            reference
        );
        assert_eq!(small.stats().hits, hits);
        assert!(small.stats().bytes <= small.stats().capacity_bytes);
    }
    // A different range width is its own scan, even on the same arrays.
    let narrower = || options(&executor, &small).with_aggregate_request_rows(2048);
    assert_eq!(query(Some(narrower()), &fresh).await, reference);
    assert_eq!(small.stats().hits, 6);
    assert_eq!(query(Some(narrower()), &fresh).await, reference);
    assert!(small.stats().hits > 6);

    // An upload larger than the capacity is not retained.
    let tiny = InputCache::new(1);
    assert_eq!(
        query(Some(options(&executor, &tiny)), &parts).await,
        expected
    );
    assert_eq!(
        tiny.stats(),
        InputCacheStats {
            capacity_bytes: 1,
            misses: 6,
            oversized: 6,
            ..InputCacheStats::default()
        }
    );
}

async fn gathered_cases(executor: Executor) {
    let parts = table(7, 4096, 0);
    let expected = query(None, &parts).await;
    let cache = InputCache::new(64 << 20);
    let make_options = |resources| {
        AdapterOptions::throughput_with_resources(executor.clone(), resources)
            .with_min_device_rows(0)
            .with_cost_model(None)
            .with_aggregate_request_rows(8192)
            .with_input_cache(cache.clone())
    };
    let cold = SharedResources::default();
    let warm = SharedResources::default();
    let opts = || make_options(warm.clone());
    assert_eq!(
        query(Some(make_options(cold.clone())), &parts).await,
        expected
    );
    assert_eq!(cache.stats().entries, 4);
    assert_eq!(cache.stats().misses, 4);
    let uploads = executor.stats().upload_calls;
    assert_eq!(query(Some(opts()), &parts).await, expected);
    assert_eq!(cache.stats().hits, 4);
    assert_eq!(executor.stats().upload_calls, uploads);
    // Hits retain their workspace but no gathered Arrow buffers.
    assert!(warm.snapshot().peak_host_bytes < cold.snapshot().peak_host_bytes);
    assert!(warm.snapshot().peak_device_bytes > 0);
    assert_eq!(warm.snapshot().active_requests, 0);
    assert_eq!(warm.snapshot().active_streams, 0);
    let other = table(7, 4096, 7);
    assert_eq!(query(Some(opts()), &other).await, query(None, &other).await);
    assert_eq!(cache.stats().hits, 4);
    assert_eq!(cache.stats().misses, 8);
    // The cached upload is reusable, the previous filter result is not.
    let changed = SQL.replace("CAST(50", "CAST(25");
    let reference = query_sql(None, &parts, &changed).await;
    assert_ne!(reference, expected);
    assert_eq!(query_sql(Some(opts()), &parts, &changed).await, reference);
    assert_eq!(cache.stats().hits, 8);
    cache.clear();
    assert_eq!(cache.stats().bytes, 0);
}

async fn row_cases(executor: Executor) {
    use crate::datafusion::Placement;
    let parts = table(7, 4096, 0);
    let sql = "SELECT x, y FROM t WHERE x < CAST(50 AS INT)";
    let expected = query_sql(None, &parts, sql).await;
    let cache = InputCache::new(64 << 20);
    let opts = || options(&executor, &cache).with_row_fragment_placement(Placement::Device);
    assert_eq!(query_sql(Some(opts()), &parts, sql).await, expected);
    let initial = cache.stats();
    assert!(initial.entries > 0);
    let uploads = executor.stats().upload_calls;
    assert_eq!(query_sql(Some(opts()), &parts, sql).await, expected);
    assert_eq!(executor.stats().upload_calls, uploads);
    assert_eq!(cache.stats().hits, initial.entries);
    let other = table(7, 4096, 9);
    assert_eq!(
        query_sql(Some(opts()), &other, sql).await,
        query_sql(None, &other, sql).await
    );
    assert_eq!(cache.stats().hits, initial.entries);
    // Same buffers, different offsets form different upload inputs.
    let slices: Vec<_> = parts.iter().map(|b| b.slice(1, 4000)).collect();
    assert_eq!(
        query_sql(Some(opts()), &slices, sql).await,
        query_sql(None, &slices, sql).await
    );
    assert_eq!(cache.stats().hits, initial.entries);
    cache.clear();
    assert_eq!(cache.stats().bytes, 0);
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_row_fragments_reuse_immutable_inputs() {
    row_cases(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_row_fragments_reuse_immutable_inputs() {
    row_cases(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_cached_global_gathers_snapshot_ranges() {
    gathered_cases(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_cached_global_gathers_snapshot_ranges() {
    gathered_cases(
        Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(),
    )
    .await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_input_cache_reuses_only_identical_arrays() {
    cases(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_input_cache_reuses_only_identical_arrays() {
    cases(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
