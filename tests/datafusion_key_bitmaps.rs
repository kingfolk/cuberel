//! Hash joins that test their probe rows against a bitmap of the build's keys
//! first, against DataFusion's own results (`docs/experiments/roadmap-2026-12.md`, Q7).
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CachedJoinResultExec, JoinResultCache, KeyBitmapJoinExec, KeyFilterExec,
        Placement, SharedResources, register,
    },
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    common::tree_node::{Transformed, TreeNode},
    datasource::MemTable,
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    physical_plan::{
        ExecutionPlan, coalesce_partitions::CoalescePartitionsExec, collect, displayable,
        execution_plan::reset_plan_states,
    },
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

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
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

/// `dim` (1,000 keys), and `fact` of 40,000 rows with NULL keys, keys of no
/// dim row, and NULL filter columns.
fn star(ctx: &SessionContext) {
    let mut state = 0x9e37_79b9u64;
    add(
        ctx,
        "dim",
        vec![
            ("d_key", (0..1000).map(Some).collect()),
            ("d_sub", (0..1000).map(|i| Some(i % 7)).collect()),
            ("d_tag", (0..1000).map(|i| Some(i % 10)).collect()),
        ],
    );
    let n = 40_000;
    let mut column = |range: u64| -> Vec<Option<i64>> {
        (0..n)
            .map(|_| {
                let value = (next(&mut state) % range) as i64;
                (!next(&mut state).is_multiple_of(16)).then_some(value)
            })
            .collect()
    };
    let (key, sub, day, price) = (column(1200), column(7), column(100), column(1000));
    add(
        ctx,
        "fact",
        vec![
            ("f_id", (0..n).map(Some).collect()),
            ("f_key", key),
            ("f_sub", sub),
            ("f_day", day),
            ("f_price", price),
        ],
    );
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(PARTITIONS)
}

/// Every join on CPU, whatever the number of rows.
fn adapter(executor: &Executor, set: impl Fn(AdapterOptions) -> AdapterOptions) -> SessionContext {
    let options =
        AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
            .with_cost_model(None)
            .with_join_placement(Placement::Cpu)
            // Isolate bitmap propagation from the independent exact-domain
            // rewrite, so this fixture still exercises each bitmap in the chain.
            .with_join_domains(false)
            .with_min_device_rows(1 << 40)
            .with_key_bitmaps(1);
    SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            set(options),
        )
        .build(),
    )
}

fn count<T: ExecutionPlan>(plan: &Arc<dyn ExecutionPlan>) -> usize {
    usize::from(plan.is::<T>()) + plan.children().into_iter().map(count::<T>).sum::<usize>()
}

/// Rows the bitmaps of the executed plan dropped.
fn dropped(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let own = plan.downcast_ref::<KeyFilterExec>().map_or(0, |f| {
        f.metrics()
            .and_then(|m| m.sum_by_name("bitmap_dropped_rows"))
            .map_or(0, |v| v.as_usize())
    });
    own + plan.children().into_iter().map(dropped).sum::<usize>()
}

/// (SQL over `star`, whether a join notes its keys)
const JOINS: &[(&str, bool)] = &[
    (
        "SELECT f_id, f_price, d_sub FROM dim, fact WHERE d_key = f_key AND d_tag = 3",
        true,
    ),
    // With a filter, whose columns the output has in part, and not the key.
    (
        "SELECT f_id, f_sub, f_day FROM dim, fact \
         WHERE d_key = f_key AND d_tag = 3 AND f_day BETWEEN 20 AND 70 AND f_price > 100",
        true,
    ),
    // A filter that is NULL for NULL days, and one that keeps only them.
    (
        "SELECT f_id, f_key, f_price FROM dim, fact \
         WHERE d_key = f_key AND d_tag = 3 AND NOT (f_day >= 50)",
        true,
    ),
    (
        "SELECT f_id, f_key, f_price FROM dim, fact \
         WHERE d_key = f_key AND d_tag = 3 AND f_day IS NULL",
        true,
    ),
    // Two keys, and a join filter over both sides.
    (
        "SELECT f_id, f_price, d_key FROM dim, fact \
         WHERE d_key = f_key AND d_sub = f_sub AND d_tag < 4 AND f_price + d_sub > f_day * 9",
        true,
    ),
    // Only fact rows come out, each once.
    (
        "SELECT f_id, f_day FROM fact WHERE f_day < 50 \
         AND f_key IN (SELECT d_key FROM dim WHERE d_tag = 3)",
        true,
    ),
    // Dim rows with a match, without one, with a mark, and all of them.
    (
        "SELECT d_key FROM dim WHERE d_tag = 3 AND d_key IN (SELECT f_key FROM fact)",
        true,
    ),
    (
        "SELECT d_key FROM dim WHERE d_tag = 3 AND NOT EXISTS \
         (SELECT 1 FROM fact WHERE f_key = d_key AND f_day < 3)",
        true,
    ),
    (
        "SELECT d_key FROM dim WHERE d_tag = 3 AND (d_sub = 2 OR EXISTS \
         (SELECT 1 FROM fact WHERE f_key = d_key AND f_day < 3))",
        true,
    ),
    (
        "SELECT d_key, f_id FROM (SELECT * FROM dim WHERE d_tag = 3) \
         LEFT JOIN (SELECT * FROM fact WHERE f_day < 3) ON f_key = d_key",
        true,
    ),
    // Volatile (and here always true): the filter stays, below the test.
    (
        "SELECT f_id, f_price FROM dim, fact \
         WHERE d_key = f_key AND d_tag = 3 AND f_day < 50 AND f_id * random() < 1e9",
        true,
    ),
    // The key is an expression, which a projection computes.
    (
        "SELECT f_id FROM dim, fact WHERE d_key = f_key + 1 AND d_tag = 3",
        true,
    ),
    // Unmatched fact rows come out.
    (
        "SELECT f_id, d_key FROM (SELECT * FROM fact WHERE f_day < 50) \
         LEFT JOIN (SELECT * FROM dim WHERE d_tag = 3) ON d_key = f_key",
        false,
    ),
    (
        "SELECT f_id, f_price FROM fact WHERE f_day < 50 AND NOT EXISTS \
         (SELECT 1 FROM dim WHERE d_tag = 3 AND d_key = f_key)",
        false,
    ),
    // NOT IN: a NULL key decides about every row.
    (
        "SELECT d_key FROM dim WHERE d_tag = 3 \
         AND d_key NOT IN (SELECT f_key FROM fact WHERE f_key IS NOT NULL)",
        false,
    ),
    // NULL keys match.
    (
        "SELECT f_id, d_key FROM (SELECT * FROM dim WHERE d_tag = 3) \
         JOIN fact ON d_key IS NOT DISTINCT FROM f_key",
        false,
    ),
    // Most rows match.
    (
        "SELECT f_id, f_price FROM dim, fact WHERE d_key = f_key AND d_tag < 9",
        false,
    ),
];

async fn joins(executor: &Executor) {
    let cpu = SessionContext::new_with_config(config());
    let on = adapter(executor, |o| o);
    let off = adapter(executor, |o| o.with_key_bitmaps(0));
    let few = adapter(executor, |o| o.with_key_bitmaps(1 << 20));
    for ctx in [&cpu, &on, &off, &few] {
        star(ctx);
    }
    for (sql, expect) in JOINS {
        let (_, expected) = run(&cpu, sql).await;
        let (plan, got) = run(&on, sql).await;
        let context = format!("{sql}\n{}", shown(&plan));
        assert_eq!(got, expected, "{context}");
        assert_eq!(count::<KeyBitmapJoinExec>(&plan) > 0, *expect, "{context}");
        assert_eq!(dropped(&plan) > 0, *expect, "{context}");
        for ctx in [&off, &few] {
            let (plan, got) = run(ctx, sql).await;
            assert_eq!(got, expected, "{sql}");
            assert_eq!(count::<KeyBitmapJoinExec>(&plan), 0, "{sql}");
        }
    }
}

/// Keys of both types, around zero, at the type's ends and too far apart.
async fn ranges(executor: &Executor) {
    let cpu = SessionContext::new_with_config(config());
    let on = adapter(executor, |o| o.with_key_filtered_builds(0));
    let n = 30_000i64;
    let tables: Vec<(String, i64, i64)> = [-200, i64::MIN, i64::MAX - 999, i32::MIN as i64]
        .into_iter()
        .flat_map(|low| [(low, 1), (low / 3, 5_000_000)])
        .enumerate()
        .map(|(i, (low, step))| (format!("t{i}"), low, step))
        .collect();
    for ctx in [&cpu, &on] {
        for (name, low, step) in &tables {
            let key = |i: i64| low.wrapping_add(i.wrapping_mul(*step));
            add(
                ctx,
                &format!("{name}d"),
                vec![
                    ("d_key", (0..1000).map(|i| Some(key(i))).collect()),
                    ("d_tag", (0..1000).map(|i| Some(i % 10)).collect()),
                ],
            );
            add(
                ctx,
                &format!("{name}f"),
                vec![
                    (
                        "f_key",
                        (0..n)
                            .map(|i| (i % 9 != 0).then_some(key(i * 7 % 1300)))
                            .collect(),
                    ),
                    ("f_id", (0..n).map(Some).collect()),
                ],
            );
        }
        for (name, rows, step) in [("i32d", 1000i32, 1), ("i32f", 30_000, 7)] {
            let keys: Int32Array = (0..rows)
                .map(|i| (i % 11 != 5).then_some(i * step % 1300 - 600))
                .collect();
            let tags: Int32Array = (0..rows).map(|i| Some(i % 10)).collect();
            let schema = Arc::new(Schema::new(vec![
                Field::new(format!("{}_key", &name[3..]), DataType::Int32, true),
                Field::new(format!("{}_tag", &name[3..]), DataType::Int32, true),
            ]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![Arc::new(keys), Arc::new(tags)]).unwrap();
            // Slices that start inside a byte of the validity bitmap.
            let split = rows as usize / 2 - 3;
            let parts = vec![
                vec![batch.slice(0, split)],
                vec![batch.slice(split, rows as usize - split)],
            ];
            ctx.register_table(name, Arc::new(MemTable::try_new(schema, parts).unwrap()))
                .unwrap();
        }
    }
    let mut noted = 0;
    for (name, ..) in &tables {
        let sql =
            format!("SELECT f_id, d_key FROM {name}d, {name}f WHERE d_key = f_key AND d_tag = 4");
        let (plan, got) = run(&on, &sql).await;
        let expected = run(&cpu, &sql).await.1;
        assert!(!expected.is_empty());
        assert_eq!(got, expected, "{sql}\n{}", shown(&plan));
        noted += usize::from(dropped(&plan) > 0);
    }
    // All but those whose keys are five million apart.
    assert_eq!(noted, tables.len() / 2);
    for (tag, some) in [(4, true), (11, false)] {
        let sql =
            format!("SELECT d_key, f_tag FROM i32d, i32f WHERE d_key = f_key AND d_tag = {tag}");
        let (plan, got) = run(&on, &sql).await;
        assert_eq!(got, run(&cpu, &sql).await.1, "{sql}\n{}", shown(&plan));
        assert_eq!(!got.is_empty(), some);
    }
}

/// customer (2,000) -> orders (20,000) -> line (80,000) <- supplier (400).
fn chain(ctx: &SessionContext) {
    let key = |n: i64| (0..n).map(Some).collect::<Vec<_>>();
    let mut state = 0x9e37_79b9u64;
    let mut scattered = |n: i64, range: u64| -> Vec<Option<i64>> {
        (0..n)
            .map(|i| {
                let value = (next(&mut state) % (range + range / 20)) as i64;
                (i % 53 != 0).then_some(value)
            })
            .collect()
    };
    add(
        ctx,
        "customer",
        vec![
            ("c_key", key(2000)),
            ("c_nation", (0..2000).map(|i| Some(i % 25)).collect()),
        ],
    );
    add(
        ctx,
        "supplier",
        vec![
            ("s_key", key(400)),
            ("s_nation", (0..400).map(|i| Some(i % 25)).collect()),
        ],
    );
    add(
        ctx,
        "orders",
        vec![
            ("o_key", (0..20_000).map(|i| Some(i * 4)).collect()),
            ("o_cust", scattered(20_000, 2000)),
        ],
    );
    add(
        ctx,
        "line",
        vec![
            (
                "l_order",
                scattered(80_000, 20_000)
                    .into_iter()
                    .map(|k| k.map(|k| k * 4))
                    .collect(),
            ),
            ("l_supp", scattered(80_000, 400)),
            ("l_day", (0..80_000).map(|i| Some(i * 31 % 100)).collect()),
            ("l_price", key(80_000)),
            ("l_disc", (0..80_000).map(|i| Some(i % 9)).collect()),
        ],
    );
}

const CHAIN: &str = "SELECT s_nation, c_nation, count(*), sum(l_price * l_disc) \
     FROM supplier, line, orders, customer \
     WHERE s_key = l_supp AND o_key = l_order AND c_key = o_cust AND l_day < 60 \
     AND s_nation IN (3, 4) AND c_nation IN (3, 5) GROUP BY s_nation, c_nation";

async fn chains(executor: &Executor) {
    let cpu = SessionContext::new_with_config(config());
    let cached = |o: AdapterOptions| o.with_join_result_cache(JoinResultCache::new(64 << 20, 16));
    let on = adapter(executor, cached);
    let off = adapter(executor, |o| cached(o).with_key_bitmaps(0));
    for ctx in [&cpu, &on, &off] {
        chain(ctx);
    }
    let expected = run(&cpu, CHAIN).await.1;
    assert!(!expected.is_empty());
    for round in 0..2 {
        assert_eq!(run(&off, CHAIN).await.1, expected);
        let (plan, got) = run(&on, CHAIN).await;
        let text = shown(&plan);
        assert_eq!(got, expected, "{text}");
        assert_eq!(count::<KeyBitmapJoinExec>(&plan), 3, "{text}");
        // The customers' bitmap reaches orders, and theirs lineitem.
        assert!(text.contains("KeyFilterExec: keys=[o_cust]"), "{text}");
        assert!(
            text.contains("KeyFilterExec: keys=[l_supp, l_order], predicate="),
            "{text}"
        );
        // The joins below a cached result stay cached.
        assert_eq!(count::<CachedJoinResultExec>(&plan), 1, "{text}");
        assert_eq!(dropped(&plan) > 0, round == 0, "{text}");
    }
    // The tests of no join are lost or doubled when the plan is rebuilt, and
    // no bitmap is read by another execution.
    let plan = on.sql(CHAIN).await.unwrap();
    let plain = adapter(executor, |o| o);
    chain(&plain);
    let first = plain
        .execute_logical_plan(plan.logical_plan().clone())
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let rebuilt = first
        .clone()
        .transform_up(|p| {
            Ok(match p.downcast_ref::<CoalescePartitionsExec>() {
                Some(c) => Transformed::yes(
                    Arc::new(CoalescePartitionsExec::new(c.input().clone())) as Arc<_>,
                ),
                None => Transformed::no(p),
            })
        })
        .unwrap()
        .data;
    assert_eq!(shown(&rebuilt), shown(&first));
    let reset = |plan: &Arc<dyn ExecutionPlan>| reset_plan_states(plan.clone()).unwrap();
    assert_eq!(shown(&reset(&first)), shown(&first));
    for plan in [&first, &rebuilt, &reset(&first), &reset(&rebuilt)] {
        let batches = collect(plan.clone(), plain.task_ctx()).await.unwrap();
        assert_eq!(rows(&batches), expected);
        // Each ran with its own bitmaps.
        assert!(dropped(plan) > 10_000, "{}", shown(plan));
    }
}

/// Without memory for the bitmap the join runs as before.
async fn limited(executor: &Executor) {
    let cpu = SessionContext::new_with_config(config());
    let ctx = |bytes: usize| {
        SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features()
                    .with_config(config())
                    .with_runtime_env(
                        RuntimeEnvBuilder::new()
                            .with_memory_limit(bytes, 1.0)
                            .build_arc()
                            .unwrap(),
                    ),
                AdapterOptions::throughput(executor.clone())
                    .with_cost_model(None)
                    .with_join_placement(Placement::Cpu)
                    .with_min_device_rows(1 << 40)
                    .with_key_bitmaps(1),
            )
            .build(),
        )
    };
    // 20 keys over 200M values: a 25 MB bitmap.
    let sql = "SELECT f_id, d_key FROM wide, probe WHERE d_key = f_key AND d_tag = 3";
    for (bytes, expect) in [(256 << 20, true), (8 << 20, false)] {
        let on = ctx(bytes);
        for ctx in [&cpu, &on] {
            let _ = ctx.deregister_table("wide");
            let _ = ctx.deregister_table("probe");
            add(
                ctx,
                "wide",
                vec![
                    ("d_key", (0..200).map(|i| Some(i * 1_000_000)).collect()),
                    ("d_tag", (0..200).map(|i| Some(i % 10)).collect()),
                ],
            );
            add(
                ctx,
                "probe",
                vec![
                    (
                        "f_key",
                        (0..20_000).map(|i| Some(i % 230 * 1_000_000)).collect(),
                    ),
                    ("f_id", (0..20_000).map(Some).collect()),
                ],
            );
        }
        let (plan, got) = run(&on, sql).await;
        assert_eq!(got, run(&cpu, sql).await.1);
        assert_eq!(count::<KeyBitmapJoinExec>(&plan), 1, "{}", shown(&plan));
        assert_eq!(dropped(&plan) > 0, expect, "{}", shown(&plan));
    }
}

async fn all(executor: Executor) {
    joins(&executor).await;
    ranges(&executor).await;
    chains(&executor).await;
    limited(&executor).await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_bitmaps_cpu() {
    all(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_bitmaps_metal() {
    all(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
}
