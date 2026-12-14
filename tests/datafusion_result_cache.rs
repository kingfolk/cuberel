//! G24: cross-query join result cache against DataFusion's own results.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray, StringViewArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CachedJoinResultExec, JoinResultCache, Placement, SharedResources, register,
    },
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use futures::TryStreamExt;
use std::sync::Arc;

fn find<T: ExecutionPlan + 'static>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(find::<T>).sum::<usize>()
}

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

struct Data {
    dim: RecordBatch,
    nation: RecordBatch,
    facts: Vec<RecordBatch>,
}

fn data(seed: i64) -> Data {
    let ds = Arc::new(Schema::new(vec![
        Field::new("d_key", DataType::Int64, true),
        Field::new("d_nation", DataType::Int32, false),
        Field::new("d_name", DataType::Utf8, true),
    ]));
    let dim = RecordBatch::try_new(
        ds,
        vec![
            Arc::new(Int64Array::from(
                (0..1200i64)
                    .map(|i| (i != 7).then_some(i * 3 + seed))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from_iter_values((0..1200).map(|i| i % 25))),
            Arc::new(StringArray::from(
                (0..1200)
                    .map(|i| (i % 13 != 0).then(|| format!("name{}", i % 41)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let ns = Arc::new(Schema::new(vec![
        Field::new("n_key", DataType::Int32, false),
        Field::new("n_region", DataType::Int32, false),
    ]));
    let nation = RecordBatch::try_new(
        ns,
        vec![
            Arc::new(Int32Array::from_iter_values(0..25)),
            Arc::new(Int32Array::from_iter_values((0..25).map(|i| i % 5))),
        ],
    )
    .unwrap();
    let fs = Arc::new(Schema::new(vec![
        Field::new("f_key", DataType::Int64, true),
        Field::new("f_val", DataType::Int32, true),
        Field::new("f_qty", DataType::Int64, false),
    ]));
    let mut facts = vec![];
    let mut state = 0x2545_f491u64;
    for b in 0..12 {
        let mut key = vec![];
        let mut val = vec![];
        let mut qty = vec![];
        for i in 0..2500 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            key.push((i % 31 != 0).then_some((state % 4000) as i64));
            val.push((i % 17 != 0).then_some((state >> 20) as i32 % 1000));
            qty.push((b * 2500 + i) as i64 % 50);
        }
        facts.push(
            RecordBatch::try_new(
                fs.clone(),
                vec![
                    Arc::new(Int64Array::from(key)),
                    Arc::new(Int32Array::from(val)),
                    Arc::new(Int64Array::from(qty)),
                ],
            )
            .unwrap(),
        );
    }
    Data { dim, nation, facts }
}

fn register_data(ctx: &SessionContext, d: &Data, partitions: usize) {
    for name in ["dim", "nation", "fact"] {
        let _ = ctx.deregister_table(name);
    }
    ctx.register_table(
        "dim",
        Arc::new(MemTable::try_new(d.dim.schema(), vec![vec![d.dim.clone()]]).unwrap()),
    )
    .unwrap();
    ctx.register_table(
        "nation",
        Arc::new(MemTable::try_new(d.nation.schema(), vec![vec![d.nation.clone()]]).unwrap()),
    )
    .unwrap();
    let mut parts = vec![vec![]; partitions];
    for (i, b) in d.facts.iter().enumerate() {
        parts[i % partitions].push(b.clone());
    }
    ctx.register_table(
        "fact",
        Arc::new(MemTable::try_new(d.facts[0].schema(), parts).unwrap()),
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

fn device(
    executor: &Executor,
    resources: &SharedResources,
    cache: &JoinResultCache,
    partitions: usize,
    partitioned: bool,
    chains: bool,
    joins: Placement,
) -> SessionContext {
    SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(config(partitions, partitioned)),
            AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                .with_min_device_rows(0)
                .with_join_placement(joins)
                .with_partitioned_joins(true)
                .with_row_fragment_placement(Placement::Device)
                .with_join_chains(chains)
                .with_join_result_cache(cache.clone()),
        )
        .build(),
    )
}

const QUERIES: &[&str] = &[
    "SELECT f_val, d_name FROM fact JOIN dim ON f_key = d_key WHERE f_val < 300",
    "SELECT n_region, count(*), sum(f_qty) FROM fact JOIN dim ON f_key = d_key \
     JOIN nation ON d_nation = n_key WHERE d_name LIKE 'name1%' GROUP BY n_region",
    "SELECT d_name, f_val * 2 + 1 AS v FROM fact JOIN dim ON f_key = d_key \
     JOIN nation ON d_nation = n_key WHERE n_region IN (1, 3) AND f_qty > 10",
    "SELECT d_key FROM dim WHERE EXISTS (SELECT 1 FROM fact WHERE f_key = d_key AND f_val > 900)",
    "SELECT d_key FROM dim WHERE NOT EXISTS (SELECT 1 FROM fact WHERE f_key = d_key)",
    "SELECT d_key, f_val FROM dim LEFT JOIN fact ON f_key = d_key AND f_val > 990",
    "SELECT d_nation, sum(f_val) FROM fact JOIN dim ON f_key = d_key \
     WHERE CAST(f_val AS BIGINT) + f_qty > 500 GROUP BY d_nation",
    // G25: an aggregate inside the join (TPC-H Q18's set).
    "SELECT d_key, d_name FROM dim WHERE d_key IN \
     (SELECT f_key FROM fact GROUP BY f_key HAVING sum(f_qty) > 60)",
    "SELECT d_nation, c, m FROM dim JOIN (SELECT f_key, count(DISTINCT f_val) AS c, \
     max(f_qty) AS m FROM fact WHERE f_val > 10 GROUP BY f_key) t ON f_key = d_key",
];

async fn semantics(executor: Executor) {
    let d = data(0);
    for (partitions, partitioned, chains, joins) in [
        (1, false, true, Placement::Device),
        (4, false, true, Placement::Device),
        (4, false, false, Placement::Device),
        (4, true, true, Placement::Device),
        (4, false, true, Placement::Cpu),
    ] {
        let cpu = SessionContext::new_with_config(config(partitions, partitioned));
        register_data(&cpu, &d, partitions);
        let resources = SharedResources::default();
        let cache = JoinResultCache::new(64 << 20, 64);
        let ctx = device(
            &executor,
            &resources,
            &cache,
            partitions,
            partitioned,
            chains,
            joins,
        );
        register_data(&ctx, &d, partitions);
        for sql in QUERIES {
            let (_, expected) = run(&cpu, sql).await;
            for attempt in 0..3 {
                let before = cache.stats();
                let (plan, got) = run(&ctx, sql).await;
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                assert_eq!(
                    got, expected,
                    "{partitions} {partitioned} {chains} {joins:?} {sql} #{attempt}\n{shown}"
                );
                assert!(find::<CachedJoinResultExec>(&plan) > 0, "{sql}\n{shown}");
                let after = cache.stats();
                if attempt == 0 {
                    assert!(after.misses > before.misses, "{sql} {after:?}");
                } else {
                    assert!(after.hits > before.hits, "{sql}\n{shown}\n{after:?}");
                    assert_eq!(after.misses, before.misses, "{sql}\n{shown}");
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
        let s = cache.stats();
        assert!(s.host_bytes <= s.max_host_bytes && s.entries <= s.max_entries);
        assert_eq!(s.refused, 0, "{s:?}");
        cache.clear();
        assert_eq!((cache.stats().entries, cache.stats().host_bytes), (0, 0));
        assert_eq!(resources.snapshot().host_bytes, 0);
    }
}

async fn invalidation(executor: Executor) {
    let resources = SharedResources::default();
    let cache = JoinResultCache::new(64 << 20, 64);
    let ctx = device(
        &executor,
        &resources,
        &cache,
        4,
        false,
        true,
        Placement::Device,
    );
    let cpu = SessionContext::new_with_config(config(4, false));
    // Integer columns only: the adapter's string dictionaries pin their arrays.
    let sql = "SELECT f_val, d_nation FROM fact JOIN dim ON f_key = d_key \
               JOIN nation ON d_nation = n_key WHERE n_region IN (1, 3) AND f_qty > 10";
    let first = data(0);
    register_data(&ctx, &first, 4);
    register_data(&cpu, &first, 4);
    let (_, expected) = run(&cpu, sql).await;
    assert_eq!(run(&ctx, sql).await.1, expected);
    assert_eq!(run(&ctx, sql).await.1, expected);
    assert_eq!(cache.stats().hits, 1);
    // New values: a different source array misses and is correct.
    let changed = data(1);
    register_data(&ctx, &changed, 4);
    register_data(&cpu, &changed, 4);
    let (_, expected_changed) = run(&cpu, sql).await;
    assert_ne!(expected, expected_changed);
    let before = cache.stats();
    assert_eq!(run(&ctx, sql).await.1, expected_changed);
    assert_eq!(cache.stats().misses, before.misses + 1);
    // A slice of the same allocation is a different array.
    let sliced = Data {
        dim: changed.dim.slice(1, changed.dim.num_rows() - 1),
        nation: changed.nation.clone(),
        facts: changed.facts.clone(),
    };
    register_data(&ctx, &sliced, 4);
    register_data(&cpu, &sliced, 4);
    let before = cache.stats();
    assert_eq!(run(&ctx, sql).await.1, run(&cpu, sql).await.1);
    assert_eq!(cache.stats().misses, before.misses + 1);
    // Staleness after a source is released is covered by the unit tests:
    // placement's lineage caches pin snapshot arrays process-wide.
    drop(first);
}

async fn boundaries(executor: Executor) {
    let d = data(0);
    let resources = SharedResources::default();
    let cache = JoinResultCache::new(64 << 20, 64);
    let ctx = device(
        &executor,
        &resources,
        &cache,
        4,
        false,
        true,
        Placement::Device,
    );
    register_data(&ctx, &d, 4);
    let cpu = SessionContext::new_with_config(config(4, false));
    register_data(&cpu, &d, 4);
    // A limit, a volatile filter and an order-sensitive aggregate inside the
    // join are boundaries (array_agg element order is not compared).
    for sql in [
        "SELECT f_val, d_name FROM (SELECT * FROM fact LIMIT 100) JOIN dim ON f_key = d_key",
        "SELECT f_val, d_name FROM fact JOIN dim ON f_key = d_key WHERE random() < 2.0",
        // An order-sensitive aggregate inside the join.
        "SELECT d_key, a FROM dim JOIN (SELECT f_key, array_agg(f_val) AS a FROM fact \
         GROUP BY f_key) t ON f_key = d_key",
    ] {
        let (plan, got) = run(&ctx, sql).await;
        assert_eq!(find::<CachedJoinResultExec>(&plan), 0, "{sql}");
        if !sql.contains("LIMIT") && !sql.contains("array_agg") {
            assert_eq!(got, run(&cpu, sql).await.1);
        }
    }
    // A limit above the join may stop its streams early.
    let sql = "SELECT f_val FROM fact JOIN dim ON f_key = d_key LIMIT 3";
    for _ in 0..2 {
        assert_eq!(run(&ctx, sql).await.1.len(), 3);
    }
    // Partial execution never publishes.
    let sql = QUERIES[0];
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let before = cache.stats();
    let mut stream = plan.execute(0, ctx.task_ctx()).unwrap();
    let _ = stream.try_next().await.unwrap();
    drop(stream);
    drop(plan);
    assert_eq!(cache.stats().inserts, before.inserts);
    // A failing execution never publishes and later runs still fail.
    let bad = "SELECT f_val, d_name FROM fact JOIN dim ON f_key = d_key WHERE f_val / (f_qty - f_qty) > 0";
    for _ in 0..2 {
        let plan = ctx
            .sql(bad)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        assert!(collect(plan, ctx.task_ctx()).await.is_err());
    }
    assert_eq!(cache.stats().inserts, before.inserts);
    // Concurrent executions of one plan in separate task contexts.
    let (_, expected) = run(&cpu, sql).await;
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let runs = (0..4).map(|_| collect(plan.clone(), ctx.task_ctx()));
    for result in futures::future::join_all(runs).await {
        assert_eq!(rows(&result.unwrap()), expected);
    }
    assert_eq!(
        rows(&collect(plan.clone(), ctx.task_ctx()).await.unwrap()),
        expected
    );
    // Clearing during a replay keeps the replay valid.
    assert!(cache.stats().entries > 0);
    let mut stream = plan.execute(0, ctx.task_ctx()).unwrap();
    let first = stream.try_next().await.unwrap();
    cache.clear();
    let rest: Vec<RecordBatch> = stream.try_collect().await.unwrap();
    drop((first, rest));
    // An oversized result fails open.
    let small = JoinResultCache::new(4096, 4);
    let ctx = device(
        &executor,
        &resources,
        &small,
        4,
        false,
        true,
        Placement::Device,
    );
    register_data(&ctx, &d, 4);
    for _ in 0..2 {
        assert_eq!(run(&ctx, sql).await.1, expected);
    }
    let s = small.stats();
    assert_eq!((s.entries, s.inserts, s.host_bytes), (0, 0, 0));
    assert!(s.refused >= 2, "{s:?}");
    // Zero quota disables wrapping.
    let off = JoinResultCache::new(0, 4);
    let ctx = device(
        &executor,
        &resources,
        &off,
        4,
        false,
        true,
        Placement::Device,
    );
    register_data(&ctx, &d, 4);
    let (plan, got) = run(&ctx, sql).await;
    assert_eq!(got, expected);
    assert_eq!(find::<CachedJoinResultExec>(&plan), 0);
    drop(plan);
    let snap = resources.snapshot();
    assert_eq!(
        (
            snap.active_streams,
            snap.active_requests,
            snap.device_bytes,
            snap.host_bytes
        ),
        (0, 0, 0, 0),
        "{snap:?}"
    );
}

async fn lru(executor: Executor) {
    let d = data(0);
    let resources = SharedResources::default();
    let cache = JoinResultCache::new(64 << 20, 2);
    let ctx = device(
        &executor,
        &resources,
        &cache,
        4,
        false,
        true,
        Placement::Device,
    );
    register_data(&ctx, &d, 4);
    for sql in [QUERIES[0], QUERIES[1], QUERIES[2], QUERIES[0]] {
        run(&ctx, sql).await;
    }
    let s = cache.stats();
    assert_eq!(s.entries, 2);
    assert!(s.evictions >= 2, "{s:?}");
    assert_eq!(s.hits, 0, "{s:?}");
}

async fn compact_strings(executor: Executor) {
    let resources = SharedResources::default();
    let cache = JoinResultCache::new_compact(1 << 20, 8);
    let ctx = device(
        &executor,
        &resources,
        &cache,
        1,
        false,
        false,
        Placement::Device,
    );
    let mut state = ctx.state();
    state
        .config_mut()
        .options_mut()
        .optimizer
        .enable_join_dynamic_filter_pushdown = false;
    let ctx = SessionContext::new_with_state(state);
    let strings = StringViewArray::from(vec![
        Some("unused"),
        Some("a long string beyond inline storage"),
        None,
        Some("短字符"),
        Some("inline"),
    ])
    .slice(1, 4);
    let input = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from(vec![1, 1, 2, 3])) as arrow_array::ArrayRef,
        ),
        ("s", Arc::new(strings) as arrow_array::ArrayRef),
    ])
    .unwrap();
    let dim = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from(vec![1, 1, 2])) as arrow_array::ArrayRef,
    )])
    .unwrap();
    ctx.register_table(
        "x",
        Arc::new(MemTable::try_new(input.schema(), vec![vec![input]]).unwrap()),
    )
    .unwrap();
    ctx.register_table(
        "y",
        Arc::new(MemTable::try_new(dim.schema(), vec![vec![dim]]).unwrap()),
    )
    .unwrap();
    let sql = "SELECT x.id, x.s FROM x JOIN y ON x.id=y.id";
    let expected = vec![
        "1|NULL",
        "1|NULL",
        "1|a long string beyond inline storage",
        "1|a long string beyond inline storage",
        "2|短字符",
    ];
    for hits in 0..3 {
        let (plan, values) = run(&ctx, sql).await;
        assert_eq!(values, expected);
        assert_eq!(
            find::<CachedJoinResultExec>(&plan),
            1,
            "{}",
            displayable(plan.as_ref()).indent(true)
        );
        assert_eq!(cache.stats().hits, hits);
        assert_eq!(cache.stats().entries, 1);
    }
    cache.clear();
    assert_eq!(run(&ctx, sql).await.1, expected);
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(run(&ctx, sql).await.1, expected);
    assert_eq!(cache.stats().hits, 3);
}

macro_rules! backends {
    ($($name:ident),*) => {
        #[cfg(feature = "cpu")]
        mod cpu {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
                }
            )*
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        mod metal {
            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    super::$name(cuberel::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
                }
            )*
        }
    };
}
backends!(semantics, invalidation, boundaries, lru, compact_strings);
