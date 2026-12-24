//! Key domains passed through a chain of dimensions, and builds addressed
//! directly for their probe side, against DataFusion's own results (`docs/experiments/roadmap-2026-12.md`, Q5、Q7、Q8).
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CachedJoinResultExec, DirectBuildExec, JoinResultCache, Placement,
        SharedResources, register,
    },
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    physical_plan::{ExecutionPlan, collect, displayable, joins::HashJoinExec},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const PARTITIONS: usize = 4;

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
            let cells: Vec<_> = columns.iter().map(|c| c.value(row).to_string()).collect();
            rows.push(cells.join("|"));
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

fn shown(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(true).to_string()
}

fn add(ctx: &SessionContext, name: &str, columns: Vec<(&str, Vec<Option<i64>>)>) {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(
            columns
                .iter()
                .map(|(name, _)| Field::new(*name, DataType::Int64, true))
                .collect::<Vec<_>>(),
        )),
        columns
            .into_iter()
            .map(|(_, v)| Arc::new(Int64Array::from(v)) as _)
            .collect(),
    )
    .unwrap();
    let rows = batch.num_rows();
    let chunk = rows.div_ceil(PARTITIONS * 3);
    let mut parts = vec![vec![]; PARTITIONS];
    for (i, start) in (0..rows).step_by(chunk).enumerate() {
        parts[i % PARTITIONS].push(batch.slice(start, chunk.min(rows - start)));
    }
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(batch.schema(), parts).unwrap()),
    )
    .unwrap();
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(PARTITIONS)
}

fn adapter(
    executor: &Executor,
    config: SessionConfig,
    set: impl Fn(AdapterOptions) -> AdapterOptions,
) -> SessionContext {
    // An aggregate would take the joins below it into its own operator.
    let options =
        AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
            .with_cost_model(None)
            .with_fused_aggregates(0);
    SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            set(options),
        )
        .build(),
    )
}

/// sale (20,000) -> supplier (500) -> nation (25) -> region (5), joined in
/// that order: the filter on region reaches supplier as its five nations.
async fn domains(executor: &Executor) {
    let tables = |ctx: &SessionContext| {
        let key = |n: i64| (0..n).map(Some).collect::<Vec<_>>();
        add(ctx, "region", vec![("r_key", key(5)), ("r_name", key(5))]);
        add(
            ctx,
            "nation",
            vec![
                ("n_key", key(25)),
                ("n_region", (0..25).map(|i| Some(i % 5)).collect()),
            ],
        );
        add(
            ctx,
            "supplier",
            vec![
                ("s_key", key(500)),
                (
                    "s_nation",
                    (0..500).map(|i| (i % 41 != 0).then_some(i % 25)).collect(),
                ),
            ],
        );
        add(
            ctx,
            "sale",
            vec![
                (
                    "v_supp",
                    (0..20_000)
                        .map(|i| (i % 37 != 0).then_some(i * 7 % 510))
                        .collect(),
                ),
                ("v_price", key(20_000)),
            ],
        );
    };
    let sql = |filter: &str| {
        format!(
            "SELECT n_key, count(*), sum(v_price) FROM sale, supplier, nation, region \
             WHERE r_key = n_region AND n_key = s_nation AND s_key = v_supp {filter} \
             GROUP BY n_key"
        )
    };
    let cpu = SessionContext::new_with_config(config());
    // The plan's shape, with every join left on CPU.
    let on = adapter(executor, config(), |o| {
        o.with_join_placement(Placement::Device)
            .with_min_device_rows(1 << 40)
    });
    let host = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            AdapterOptions::throughput_cpu(),
        )
        .build(),
    );
    tables(&cpu);
    tables(&on);
    tables(&host);
    for (filter, expect) in [
        ("AND r_name = 2", Some(vec![2, 7, 12, 17, 22])),
        ("", None),
        ("AND r_name = 9", None),
    ] {
        let sql = sql(filter);
        let (_, expected) = run(&cpu, &sql).await;
        for ctx in [&on, &host] {
            let (plan, got) = run(ctx, &sql).await;
            let text = shown(&plan);
            assert_eq!(got, expected, "{sql}\n{text}");
            let lists: Vec<_> = text
                .lines()
                .filter(|l| l.contains("s_nation") && l.contains("IN (SET)"))
                .collect();
            match &expect {
                // Once, though the rewrite runs before and after distribution.
                Some(nations) => {
                    assert_eq!(lists.len(), 1, "{text}");
                    let list = lists[0].split_once("([").unwrap().1;
                    let mut kept: Vec<i64> = list
                        .split_once("])")
                        .unwrap()
                        .0
                        .split(", ")
                        .map(|v| v.parse().unwrap())
                        .collect();
                    kept.sort_unstable();
                    assert_eq!(&kept, nations, "{text}");
                    assert_eq!(lists[0].matches("IN (SET)").count(), 1, "{text}");
                }
                // Every nation, or none: nothing to pass on.
                None => assert!(!text.contains("[0, 1, 2, 3"), "{text}"),
            }
        }
    }
}

/// Joins of the executed plan that addressed their build directly.
fn direct(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let own = plan.downcast_ref::<HashJoinExec>().map_or(0, |j| {
        j.metrics()
            .and_then(|m| m.sum_by_name("array_map_created_count"))
            .map_or(0, |v| v.as_usize())
    });
    own + plan.children().into_iter().map(direct).sum::<usize>()
}

fn count<T: ExecutionPlan>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(count::<T>).sum::<usize>()
}

/// 10,000 orders 50 keys apart: 2% of their range, under the preset's 4%.
fn sparse(ctx: &SessionContext) {
    add(
        ctx,
        "orders",
        vec![
            ("o_key", (0..10_000).map(|i| Some(i * 50)).collect()),
            ("o_day", (0..10_000).map(|i| Some(i % 30)).collect()),
        ],
    );
    let n = 300_000i64;
    add(
        ctx,
        "line",
        vec![
            (
                "l_key",
                (0..n)
                    .map(|i| (i % 11 != 0).then_some(i * 7919 % 10_500 * 25))
                    .collect(),
            ),
            ("l_qty", (0..n).map(Some).collect()),
        ],
    );
    for (name, n) in [("few", 15_000), ("dense", 40_000)] {
        add(
            ctx,
            name,
            vec![
                (
                    "w_key",
                    (0..n).map(|i| Some(i * 13 % 10_100 * 50)).collect(),
                ),
                ("w_qty", (0..n).map(Some).collect()),
            ],
        );
    }
}

async fn direct_builds(executor: &Executor) {
    let cpu = SessionContext::new_with_config(config());
    sparse(&cpu);
    let cached = |o: AdapterOptions| o.with_join_result_cache(JoinResultCache::new(64 << 20, 16));
    let on = adapter(executor, config(), cached);
    sparse(&on);
    let wide = "SELECT o_day, count(*), sum(l_qty) FROM orders JOIN line ON o_key = l_key \
                GROUP BY o_day";
    // The probe is too small to pay for the array.
    let narrow = "SELECT o_day, count(*), sum(w_qty) FROM orders JOIN few ON o_key = w_key \
                  GROUP BY o_day";
    // The same join inside a direct join's build and outside it.
    let nested = "WITH j AS (SELECT o_key, o_day, sum(l_qty) AS q FROM orders JOIN line \
                  ON o_key = l_key GROUP BY o_key, o_day) \
                  SELECT a.o_day, count(*), sum(l_qty) FROM j a JOIN line ON a.o_key = l_key \
                  WHERE a.q > (SELECT avg(q) / 2 FROM j) GROUP BY a.o_day";
    for (sql, expect) in [(wide, true), (narrow, false), (nested, true)] {
        let (plain, expected) = run(&cpu, sql).await;
        assert_eq!(direct(&plain), 0);
        for round in 0..2 {
            let (plan, got) = run(&on, sql).await;
            let context = format!("{round} {sql}\n{}", shown(&plan));
            assert_eq!(got, expected, "{context}");
            assert_eq!(count::<DirectBuildExec>(&plan) > 0, expect, "{context}");
            if round == 0 {
                assert_eq!(direct(&plan) > 0, expect, "{context}");
            }
            // The wrapper does not hide the join from the result cache.
            if sql == wide {
                assert_eq!(count::<CachedJoinResultExec>(&plan), 1, "{context}");
                assert_eq!(direct(&plan), usize::from(round == 0), "{context}");
            }
        }
    }
    // The larger input, dense enough for an array, is the cheaper build than
    // the smaller one's hash table.
    let larger = "SELECT o_day, w_qty FROM orders JOIN dense ON o_key = w_key";
    let (plan, got) = run(&on, larger).await;
    assert_eq!(got, run(&cpu, larger).await.1);
    assert_eq!(direct(&plan), 1, "{}", shown(&plan));
    assert!(shown(&plan).contains("on=[(w_key@0, o_key@0)]"));
    // Switched off; a session with its own setting; a limited pool.
    let mut own = config();
    own.options_mut()
        .execution
        .perfect_hash_join_small_build_threshold = 100;
    let limited = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(config())
                .with_runtime_env(
                    RuntimeEnvBuilder::new()
                        .with_memory_limit(1 << 30, 1.0)
                        .build_arc()
                        .unwrap(),
                ),
            AdapterOptions::throughput(executor.clone()).with_fused_aggregates(0),
        )
        .build(),
    );
    for ctx in [
        adapter(executor, config(), |o| o.with_direct_join_density(0.0)),
        adapter(executor, own, |o| o),
        limited,
    ] {
        sparse(&ctx);
        let (plan, got) = run(&ctx, wide).await;
        assert_eq!(count::<DirectBuildExec>(&plan), 0, "{}", shown(&plan));
        assert_eq!(got, run(&cpu, wide).await.1);
    }
}

async fn all(executor: Executor) {
    domains(&executor).await;
    direct_builds(&executor).await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn join_chains_cpu() {
    all(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn join_chains_metal() {
    all(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
}
