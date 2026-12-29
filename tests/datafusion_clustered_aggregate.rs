//! G25: aggregates over memory snapshots clustered by their group key,
//! against DataFusion's own results.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Date32Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, JoinResultCache, Placement, SharedResources, register},
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn rows(batches: &[RecordBatch]) -> Vec<String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(
                columns
                    .iter()
                    .map(|c| c.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("|"),
            );
        }
    }
    rows.sort_unstable();
    rows
}

async fn run(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, Vec<String>) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    (plan, rows(&batches))
}

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// How the fact table's key is laid out over its partitions.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// Contiguous key ranges, sorted inside each partition.
    Disjoint,
    /// Every partition sorted, ranges interleaved.
    Overlapping,
    /// Shuffled.
    Unsorted,
    /// Contiguous ranges with one NULL key.
    Null,
}

const KEYS: i64 = 3000;

/// `fact(k BIGINT, k32 INT, d DATE, v BIGINT NULL)`: every key repeats
/// 1..=6 times; `k32` and `d` follow `k`.
fn fact(layout: Layout, partitions: usize) -> (Arc<Schema>, Vec<Vec<RecordBatch>>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("k32", DataType::Int32, false),
        Field::new("d", DataType::Date32, false),
        Field::new("v", DataType::Int64, true),
    ]));
    let mut state = 0x51f1_5eedu64;
    let mut keys = vec![];
    for k in 0..KEYS {
        for _ in 0..=(next(&mut state) % 6) {
            keys.push(k * 3);
        }
    }
    if layout == Layout::Unsorted {
        for i in (1..keys.len()).rev() {
            keys.swap(i, (next(&mut state) % (i as u64 + 1)) as usize);
        }
    }
    let batch = |keys: &[i64], state: &mut u64, null: bool| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(
                    keys.iter()
                        .enumerate()
                        .map(|(i, &k)| (!(null && i == keys.len() / 2)).then_some(k))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from_iter_values(keys.iter().map(|&k| k as i32))),
                Arc::new(Date32Array::from_iter_values(
                    keys.iter().map(|&k| 10_000 + k as i32),
                )),
                Arc::new(Int64Array::from(
                    keys.iter()
                        .map(|_| {
                            (!next(state).is_multiple_of(9)).then(|| (next(state) % 100) as i64)
                        })
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };
    let mut parts = vec![vec![]; partitions];
    let batch_rows = 700;
    match layout {
        Layout::Overlapping => {
            // Batches dealt round-robin: each partition ascends, ranges
            // interleave.
            for (i, chunk) in keys.chunks(batch_rows).enumerate() {
                parts[i % partitions].push(batch(chunk, &mut state, false));
            }
        }
        _ => {
            // Partition `p` holds keys of the p-th key range (a key's rows
            // never straddle two partitions). Unsorted rows are shuffled
            // within their partition.
            let mut ranges = vec![vec![]; partitions];
            for &k in &keys {
                ranges[(k / 3 * partitions as i64 / KEYS) as usize].push(k);
            }
            for (p, range) in ranges.iter().enumerate() {
                for (i, chunk) in range.chunks(batch_rows).enumerate() {
                    let null = layout == Layout::Null && p == 0 && i == 1;
                    parts[p].push(batch(chunk, &mut state, null));
                }
            }
        }
    }
    (schema, parts)
}

fn register_tables(ctx: &SessionContext, layout: Layout, partitions: usize) {
    let (schema, parts) = fact(layout, partitions);
    ctx.register_table("fact", Arc::new(MemTable::try_new(schema, parts).unwrap()))
        .unwrap();
    let dim = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("dk", DataType::Int64, false),
            Field::new("dg", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values((0..KEYS * 3).step_by(2))),
            Arc::new(Int64Array::from_iter_values(
                (0..KEYS * 3).step_by(2).map(|k| k % 7),
            )),
        ],
    )
    .unwrap();
    let rows = dim.num_rows();
    let per = rows.div_ceil(partitions);
    let parts: Vec<Vec<RecordBatch>> = (0..partitions)
        .map(|p| {
            let start = (p * per).min(rows);
            vec![dim.slice(start, per.min(rows - start))]
        })
        .collect();
    ctx.register_table(
        "dim",
        Arc::new(MemTable::try_new(dim.schema(), parts).unwrap()),
    )
    .unwrap();
}

fn config(partitions: usize, partitioned: bool) -> SessionConfig {
    let mut config = SessionConfig::new().with_target_partitions(partitions);
    if partitioned {
        let optimizer = &mut config.options_mut().optimizer;
        optimizer.hash_join_single_partition_threshold = 0;
        optimizer.hash_join_single_partition_threshold_rows = 0;
    }
    config
}

fn adapter(
    executor: &Executor,
    resources: &SharedResources,
    partitions: usize,
    partitioned: bool,
    cache: Option<&JoinResultCache>,
) -> SessionContext {
    let options = AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
        .with_min_device_rows(0)
        .with_join_placement(Placement::Device)
        .with_partitioned_joins(true)
        .with_semi_join_pushdown(true)
        .with_clustered_aggregates(true);
    let options = match cache {
        Some(cache) => options.with_join_result_cache(cache.clone()),
        None => options,
    };
    SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(config(partitions, partitioned)),
            options,
        )
        .build(),
    )
}

/// (SQL, whether the plan collapses a two-phase aggregate when the layout
/// is disjoint)
const QUERIES: &[(&str, bool)] = &[
    // TPC-H Q18's set below a semi join pushed into an inner join.
    (
        "SELECT dg, count(*) FROM dim JOIN fact ON dk = k WHERE dk IN \
         (SELECT k FROM fact GROUP BY k HAVING sum(v) > 200) GROUP BY dg",
        true,
    ),
    // Every order-insensitive aggregate, filters on arguments, a projection.
    (
        "SELECT k, sum(v), count(v), count(*), min(v), max(v), avg(v), \
         sum(v) FILTER (WHERE v > 50), count(DISTINCT v) FROM fact GROUP BY k",
        false,
    ),
    // Int32 and Date32 keys.
    ("SELECT k32, sum(v) FROM fact GROUP BY k32", false),
    ("SELECT d, max(v) - min(v) FROM fact GROUP BY d", false),
    // A grouped aggregate below a global one.
    (
        "SELECT count(*), sum(s), max(c) FROM \
         (SELECT k, sum(v) AS s, count(*) AS c FROM fact GROUP BY k)",
        false,
    ),
];

async fn semantics(executor: Executor) {
    for (partitions, partitioned) in [(1, false), (4, false), (4, true), (3, true)] {
        for layout in [
            Layout::Disjoint,
            Layout::Overlapping,
            Layout::Unsorted,
            Layout::Null,
        ] {
            let cpu = SessionContext::new_with_config(config(partitions, partitioned));
            register_tables(&cpu, layout, partitions);
            let resources = SharedResources::default();
            let ctx = adapter(&executor, &resources, partitions, partitioned, None);
            register_tables(&ctx, layout, partitions);
            for (sql, collapses) in QUERIES {
                let (_, expected) = run(&cpu, sql).await;
                let (plan, got) = run(&ctx, sql).await;
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                let context = format!("{partitions} {partitioned} {layout:?} {sql}\n{shown}");
                assert_eq!(got, expected, "{context}");
                let clustered = shown.contains("ClusteredAggregateExec");
                let sorted = shown.contains("group_clustering_mode=Full");
                match layout {
                    Layout::Disjoint => {
                        // Every CPU aggregate over the fact scan streams;
                        // the semi join's set collapses.
                        assert!(sorted, "{context}");
                        if *collapses && partitions > 1 {
                            assert!(clustered, "{context}");
                        }
                    }
                    Layout::Overlapping => {
                        assert!(!clustered && sorted, "{context}");
                    }
                    Layout::Unsorted => {
                        assert!(!clustered && !sorted, "{context}");
                    }
                    Layout::Null => {
                        // Only `k` holds the NULL; `k32` and `d` stay sorted.
                        let by_k = !sql.contains("k32") && !sql.contains("GROUP BY d");
                        assert!(!clustered && !(by_k && sorted), "{context}");
                    }
                }
                drop(plan);
                let snap = resources.snapshot();
                assert_eq!(
                    (snap.active_streams, snap.active_requests, snap.device_bytes),
                    (0, 0, 0),
                    "{snap:?}"
                );
            }
        }
    }
}

/// A collapsed aggregate inside a cached join subtree is keyed and replayed.
async fn cached(executor: Executor) {
    let resources = SharedResources::default();
    let cache = JoinResultCache::new(64 << 20, 16);
    let ctx = adapter(&executor, &resources, 4, true, Some(&cache));
    register_tables(&ctx, Layout::Disjoint, 4);
    let cpu = SessionContext::new_with_config(config(4, true));
    register_tables(&cpu, Layout::Disjoint, 4);
    let sql = QUERIES[0].0;
    let (_, expected) = run(&cpu, sql).await;
    for attempt in 0..3 {
        let (plan, got) = run(&ctx, sql).await;
        let shown = displayable(plan.as_ref()).indent(true).to_string();
        assert_eq!(got, expected, "{shown}");
        assert!(shown.contains("ClusteredAggregateExec"), "{shown}");
        assert!(shown.contains("CachedJoinResultExec"), "{shown}");
        let stats = cache.stats();
        assert_eq!(stats.misses, 1, "{attempt} {stats:?}");
        assert_eq!(stats.hits, attempt, "{stats:?}");
    }
}

#[cfg(feature = "cpu")]
mod cpu {
    use super::*;
    fn executor() -> Executor {
        Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn semantics_cpu() {
        semantics(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cached_cpu() {
        cached(executor()).await;
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod metal {
    use super::*;
    fn executor() -> Executor {
        Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn semantics_metal() {
        semantics(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cached_metal() {
        cached(executor()).await;
    }
}
