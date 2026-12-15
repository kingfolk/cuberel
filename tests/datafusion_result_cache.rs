//! G24: cross-query join result cache against DataFusion's own results.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{
    Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StringViewArray,
};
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

fn scalar_table(ctx: &SessionContext, name: &str, values: Vec<Option<i128>>) {
    ctx.deregister_table(name).unwrap();
    let a = Decimal128Array::from(values)
        .with_precision_and_scale(12, 2)
        .unwrap();
    let batch = RecordBatch::try_from_iter(vec![("balance", Arc::new(a) as _)]).unwrap();
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}
fn scalar_data(ctx: &SessionContext) {
    scalar_data_partitioned(ctx, 1);
}
fn scalar_data_partitioned(ctx: &SessionContext, partitions: usize) {
    fn split(batch: &RecordBatch, n: usize) -> Vec<Vec<RecordBatch>> {
        let mut parts = vec![vec![]; n];
        for i in 0..batch.num_rows() {
            parts[i % n].push(batch.slice(i, 1));
        }
        parts
    }
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as _,
        ),
        (
            "region",
            Arc::new(StringArray::from(vec!["a", "a", "b", "b", "c", "c"])) as _,
        ),
        (
            "balance",
            Arc::new(
                Decimal128Array::from(vec![
                    Some(10000),
                    Some(20000),
                    Some(30000),
                    Some(40000),
                    None,
                    Some(60000),
                ])
                .with_precision_and_scale(12, 2)
                .unwrap(),
            ) as _,
        ),
    ])
    .unwrap();
    ctx.register_table(
        "customer",
        Arc::new(MemTable::try_new(batch.schema(), split(&batch, partitions)).unwrap()),
    )
    .unwrap();
    let batch =
        RecordBatch::try_from_iter(vec![("id", Arc::new(Int64Array::from(vec![3])) as _)]).unwrap();
    ctx.register_table(
        "orders",
        Arc::new(MemTable::try_new(batch.schema(), split(&batch, partitions)).unwrap()),
    )
    .unwrap();
    scalar_table(ctx, "threshold", vec![Some(10000), Some(30000), None]);
}
const SCALAR_SQL: &str = "SELECT region, count(*), sum(balance) FROM customer c WHERE balance > (SELECT avg(balance) FROM threshold) AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.id=c.id) GROUP BY region";

fn scalar_wrappers(p: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(p.downcast_ref::<CachedJoinResultExec>().is_some_and(|c| {
        c.input()
            .is::<datafusion::physical_plan::joins::NestedLoopJoinExec>()
    })) + p.children().into_iter().map(scalar_wrappers).sum::<usize>()
}

async fn scalar_cache(executor: Executor) {
    for partitions in [1, 4] {
        let cache = JoinResultCache::new_compact(8 << 20, 8);
        let ctx = device(
            &executor,
            &SharedResources::default(),
            &cache,
            partitions,
            partitions > 1,
            true,
            Placement::Cpu,
        );
        let cpu = SessionContext::new_with_config(config(partitions, partitions > 1));
        scalar_data_partitioned(&ctx, partitions);
        scalar_data_partitioned(&cpu, partitions);
        let expected = vec!["b|1|400.00".to_string(), "c|1|600.00".to_string()];
        assert_eq!(run(&cpu, SCALAR_SQL).await.1, expected);
        for hit in 0..3 {
            let (plan, got) = run(&ctx, SCALAR_SQL).await;
            assert_eq!(got, expected);
            assert_eq!(
                find::<CachedJoinResultExec>(&plan),
                1,
                "{}",
                displayable(plan.as_ref()).indent(true)
            );
            let text = displayable(plan.as_ref()).indent(true).to_string();
            assert_eq!(scalar_wrappers(&plan), 1, "{text}");
            assert_eq!(cache.stats().hits, hit);
            assert_eq!(cache.stats().entries, 1);
        }
        // A different scalar expression over the same arrays has a new key.
        let changed = SCALAR_SQL.replace("avg(balance)", "avg(balance+CAST(300 AS DECIMAL(12,2)))");
        let before = cache.stats();
        let (changed_plan, changed_rows) = run(&ctx, &changed).await;
        assert_eq!(changed_rows, vec!["c|1|600.00"]);
        assert_eq!(
            cache.stats().misses,
            before.misses + 1,
            "{}",
            displayable(changed_plan.as_ref()).indent(true)
        );
        // Retain the main tables and replace only the scalar producer.
        scalar_table(&ctx, "threshold", vec![Some(30000), Some(50000)]);
        scalar_table(&cpu, "threshold", vec![Some(30000), Some(50000)]);
        let before = cache.stats();
        assert_eq!(run(&ctx, SCALAR_SQL).await.1, vec!["c|1|600.00"]);
        assert_eq!(run(&ctx, SCALAR_SQL).await.1, run(&cpu, SCALAR_SQL).await.1);
        assert_eq!(cache.stats().misses, before.misses + 1);
        assert_eq!(cache.stats().hits, before.hits + 1);
        // NULL and empty global AVG must keep SQL's unknown comparison.
        for values in [vec![None, None], vec![]] {
            scalar_table(&ctx, "threshold", values.clone());
            scalar_table(&cpu, "threshold", values);
            assert_eq!(run(&ctx, SCALAR_SQL).await.1, run(&cpu, SCALAR_SQL).await.1);
            assert!(run(&ctx, SCALAR_SQL).await.1.is_empty());
        }
        scalar_table(&ctx, "threshold", vec![Some(10000), Some(30000), None]);
        cache.clear();
        assert_eq!(run(&ctx, SCALAR_SQL).await.1, expected);
        let before = cache.stats();
        assert_eq!(run(&ctx, SCALAR_SQL).await.1, expected);
        assert_eq!(cache.stats().hits, before.hits + 1);
    }
    // Unordered join output under round-robin stays outside the scalar cache.
    let cache = JoinResultCache::new_compact(8 << 20, 8);
    let ctx = device(
        &executor,
        &SharedResources::default(),
        &cache,
        4,
        false,
        true,
        Placement::Cpu,
    );
    scalar_data(&ctx);
    let (plan, got) = run(&ctx, SCALAR_SQL).await;
    assert_eq!(got, vec!["b|1|400.00", "c|1|600.00"]);
    assert_eq!(
        scalar_wrappers(&plan),
        0,
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
}

async fn scalar_boundaries(executor: Executor) {
    let cache = JoinResultCache::new_compact(8 << 20, 8);
    let ctx = device(
        &executor,
        &SharedResources::default(),
        &cache,
        4,
        false,
        true,
        Placement::Cpu,
    );
    let cpu = SessionContext::new_with_config(config(4, false));
    scalar_data(&ctx);
    scalar_data(&cpu);
    for ctx in [&ctx, &cpu] {
        let batch = RecordBatch::try_from_iter(vec![(
            "v",
            Arc::new(Float64Array::from(vec![100.0, 300.0])) as _,
        )])
        .unwrap();
        ctx.register_table(
            "floats",
            Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap()),
        )
        .unwrap();
    }
    for sql in [
        "SELECT c.id FROM customer c JOIN threshold t ON c.balance > t.balance",
        "SELECT id FROM customer WHERE balance > (SELECT max(balance) FROM threshold)",
        "SELECT id FROM customer WHERE balance > (SELECT sum(balance) FROM threshold)",
        "SELECT id FROM customer WHERE CAST(balance AS DOUBLE) > (SELECT avg(v) FROM floats)",
        "SELECT n FROM (SELECT count(*) AS n FROM customer) c WHERE n > (SELECT avg(v) FROM floats)",
        "SELECT id FROM customer WHERE balance > (SELECT avg(CAST(s AS DECIMAL(12,2))) FROM (SELECT sum(v) AS s FROM floats) z)",
        "SELECT id FROM customer WHERE balance > (SELECT CAST(avg(v) AS DECIMAL(12,2)) FROM floats)",
        "SELECT id FROM customer WHERE balance > (SELECT CAST(max(random()) AS DECIMAL(12,2)) FROM threshold)",
        "SELECT c.id FROM customer c JOIN (SELECT sum(balance) AS v FROM threshold GROUP BY GROUPING SETS ((),())) t ON c.balance > t.v",
    ] {
        let (plan, got) = run(&ctx, sql).await;
        assert_eq!(
            find::<CachedJoinResultExec>(&plan),
            0,
            "{sql}\n{}",
            displayable(plan.as_ref()).indent(true)
        );
        if sql.contains("SELECT max(balance)") || sql.contains("SELECT sum(balance)") {
            // The vendor may fold a scalar from exact statistics. Compare
            // the caller's optimized logical shape instead of requiring an
            // operator that its original rules can legitimately remove.
            let baseline = cpu.sql(sql).await.unwrap().into_optimized_plan().unwrap();
            let candidate = ctx.sql(sql).await.unwrap().into_optimized_plan().unwrap();
            assert_eq!(
                candidate.display_indent().to_string(),
                baseline.display_indent().to_string(),
                "{sql}"
            );
        }
        if sql.contains("random()") {
            assert!(
                displayable(plan.as_ref())
                    .indent(true)
                    .to_string()
                    .contains("ScalarSubqueryExec")
            );
        }
        if !sql.contains("random()") {
            assert_eq!(got, run(&cpu, sql).await.1, "{sql}");
        }
    }
    assert_eq!(cache.stats().entries, 0);
    // A multi-row scalar query must still error, on every attempt.
    for bad in [
        "SELECT id FROM customer WHERE balance > (SELECT balance FROM threshold)",
        "SELECT (SELECT avg(balance) FROM threshold), (SELECT balance FROM threshold) FROM customer",
        "SELECT id FROM customer WHERE balance > (SELECT avg(balance / CAST(0 AS DECIMAL(12,2))) FROM threshold)",
    ] {
        for _ in 0..2 {
            let result = ctx.sql(bad).await.unwrap().collect().await;
            assert!(result.is_err(), "{bad}");
        }
    }
    assert_eq!(cache.stats().entries, 0);
}

async fn scalar_early_probe(executor: Executor) {
    let cache = JoinResultCache::new_compact(8 << 20, 8);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config(4, true)),
            AdapterOptions::throughput(executor)
                .with_min_device_rows(u64::MAX)
                .with_group_aggregate_placement(Placement::Cpu)
                .with_join_placement(Placement::Cpu)
                .with_join_result_cache(cache.clone()),
        )
        .build(),
    );
    scalar_data_partitioned(&ctx, 4);
    let expected = vec!["b|1|400.00".to_string(), "c|1|600.00".to_string()];
    assert_eq!(run(&ctx, SCALAR_SQL).await.1, expected);
    assert_eq!(run(&ctx, SCALAR_SQL).await.1, expected);
    assert_eq!(cache.stats().hits, 1);
    let before = cache.stats();
    let plan = ctx
        .sql(SCALAR_SQL)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(scalar_wrappers(&plan), 1);
    // Planning does not pin a cache entry, touch the LRU or count a hit.
    assert_eq!(cache.stats(), before);
    cache.clear();
    // Eviction after the planning hint must execute the native fallback.
    assert_eq!(
        rows(&collect(plan, ctx.task_ctx()).await.unwrap()),
        expected
    );
    assert_eq!(cache.stats().misses, before.misses + 1);
    assert_eq!(cache.stats().hits, before.hits);
    assert_eq!(run(&ctx, SCALAR_SQL).await.1, expected);
    assert_eq!(cache.stats().hits, before.hits + 1);
}

async fn scalar_options(executor: Executor) {
    for (enabled, quota, policy, expected) in [
        (true, None, true, true),
        (true, Some(0), true, true),
        (true, Some(1024), false, true),
        (true, Some(1024), true, true),
        (false, Some(1024), true, true),
    ] {
        let mut options =
            AdapterOptions::throughput(executor.clone()).with_scalar_subquery_joins(policy);
        options.enabled = enabled;
        if let Some(quota) = quota {
            options = options.with_join_result_cache(JoinResultCache::new(quota, 1));
        }
        let mut config = SessionConfig::new().with_target_partitions(3);
        config = config.with_batch_size(1234);
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        );
        assert_eq!(
            ctx.state()
                .config_options()
                .optimizer
                .enable_physical_uncorrelated_scalar_subquery,
            expected
        );
        assert_eq!(
            ctx.state()
                .optimizers()
                .iter()
                .any(|r| r.name() == "cuberel_scalar_aggregate_joins"),
            enabled && policy && quota.is_some_and(|q| q > 0)
        );
        assert_eq!(ctx.state().config().batch_size(), 1234);
        assert_eq!(ctx.state().config_options().execution.target_partitions, 3);
    }
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_optimizer_rules(vec![]),
            AdapterOptions::throughput(executor.clone())
                .with_join_result_cache(JoinResultCache::new(1024, 1)),
        )
        .build(),
    );
    assert!(ctx.state().optimizers().is_empty());
    // An explicit caller policy survives the option being disabled.
    let mut config = SessionConfig::new();
    config
        .options_mut()
        .optimizer
        .enable_physical_uncorrelated_scalar_subquery = false;
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            AdapterOptions::throughput(executor.clone()).with_scalar_subquery_joins(false),
        )
        .build(),
    );
    assert!(
        !ctx.state()
            .config_options()
            .optimizer
            .enable_physical_uncorrelated_scalar_subquery
    );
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
backends!(
    semantics,
    invalidation,
    boundaries,
    lru,
    compact_strings,
    scalar_cache,
    scalar_boundaries,
    scalar_options,
    scalar_early_probe
);
