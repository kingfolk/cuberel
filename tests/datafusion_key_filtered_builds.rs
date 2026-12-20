//! Joins built on an input filtered by another table's keys, and collected
//! builds addressed directly, against DataFusion's own results
//! (`docs/experiments/roadmap-2026-12.md`, Q9).
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, SharedResources, register},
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

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn table(columns: Vec<(&str, Vec<Option<i64>>)>) -> RecordBatch {
    RecordBatch::try_new(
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
    .unwrap()
}

/// 400 parts with NULL names, `per_part` supplies of each part, and 30,000
/// lines. Both referencing tables have NULL keys, keys of no part, and the
/// same (part, supplier) pair more than once.
fn tables(per_part: i64) -> Vec<(&'static str, RecordBatch)> {
    let mut state = 0x2545_f491u64;
    let mut key = |range: u64| match next(&mut state) % 40 {
        0 => None,
        _ => Some((next(&mut state) % range) as i64),
    };
    let part = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("p_key", DataType::Int64, false),
            Field::new("p_name", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..400)),
            Arc::new(StringArray::from(
                (0..400)
                    .map(|i| (i % 13 != 0).then(|| format!("b{}", i % 20)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let supplies = 420 * per_part;
    let supply = table(vec![
        ("s_part", (0..supplies).map(|_| key(420)).collect()),
        ("s_supp", (0..supplies).map(|_| key(5)).collect()),
        ("s_cost", (0..supplies).map(Some).collect()),
    ]);
    let lines = 30_000;
    let line = table(vec![
        ("l_part", (0..lines).map(|_| key(450)).collect()),
        ("l_supp", (0..lines).map(|_| key(5)).collect()),
        ("l_qty", (0..lines).map(Some).collect()),
    ]);
    vec![("part", part), ("supply", supply), ("line", line)]
}

fn register_tables(ctx: &SessionContext, per_part: i64) {
    for (name, batch) in tables(per_part) {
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
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(PARTITIONS)
}

fn adapter(
    executor: &Executor,
    config: SessionConfig,
    per_part: i64,
    joins: Placement,
    set: impl Fn(AdapterOptions) -> AdapterOptions,
) -> SessionContext {
    let options =
        AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
            .with_min_device_rows(0)
            .with_cost_model(None)
            .with_join_placement(joins);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config),
            set(options),
        )
        .build(),
    );
    register_tables(&ctx, per_part);
    ctx
}

/// (SQL, whether `supply` is filtered by the keys of `part` and built on)
const QUERIES: &[(&str, bool)] = &[
    // TPC-H Q9's shape: the join with supply has two keys, one of them the
    // filtered part's.
    (
        "SELECT p_key, l_qty, s_cost FROM part, line, supply WHERE p_key = l_part \
         AND s_part = l_part AND s_supp = l_supp AND p_name = 'b7'",
        true,
    ),
    // The key from the part table itself, and a join filter.
    (
        "SELECT l_qty, s_cost FROM part, line, supply WHERE p_key = l_part \
         AND s_part = p_key AND s_supp = l_supp AND p_name = 'b7' AND s_cost < l_qty",
        true,
    ),
    // A filter that keeps nothing.
    (
        "SELECT l_qty, s_cost FROM part, line, supply WHERE p_key = l_part \
         AND s_part = l_part AND s_supp = l_supp AND p_name = 'none'",
        false,
    ),
    // No filter on part: its keys say nothing.
    (
        "SELECT l_qty, s_cost FROM part, line, supply WHERE p_key = l_part \
         AND s_part = l_part AND s_supp = l_supp AND l_qty < 3000",
        false,
    ),
    // A filter that keeps most parts.
    (
        "SELECT l_qty, s_cost FROM part, line, supply WHERE p_key = l_part \
         AND s_part = l_part AND s_supp = l_supp AND p_name <> 'b3' AND l_qty < 3000",
        false,
    ),
    // A volatile filter (here always true) may keep other rows when read again.
    (
        "SELECT l_qty, s_cost FROM part, line, supply WHERE p_key = l_part \
         AND s_part = l_part AND s_supp = l_supp AND p_name = 'b7' AND random() < 2.0",
        false,
    ),
    // Unmatched lines are kept.
    (
        "SELECT l_part, l_qty, s_cost FROM (SELECT l_part, l_supp, l_qty FROM part, line \
         WHERE p_key = l_part AND p_name = 'b7') l LEFT JOIN supply \
         ON s_part = l_part AND s_supp = l_supp",
        false,
    ),
];

fn filtered(plan: &Arc<dyn ExecutionPlan>) -> bool {
    displayable(plan.as_ref())
        .indent(true)
        .to_string()
        .contains("RightSemi")
}

async fn same_rows(executor: Executor) {
    // Lines, then supplies, are the larger input.
    for per_part in [4, 120] {
        let cpu = SessionContext::new_with_config(config());
        register_tables(&cpu, per_part);
        for joins in [Placement::Cpu, Placement::Device] {
            let on = adapter(&executor, config(), per_part, joins, |o| {
                o.with_key_filtered_builds(1)
            });
            let off = adapter(&executor, config(), per_part, joins, |o| {
                o.with_key_filtered_builds(0)
            });
            for (sql, expect) in QUERIES {
                let (_, expected) = run(&cpu, sql).await;
                let (plain, before) = run(&off, sql).await;
                let (plan, got) = run(&on, sql).await;
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                let context = format!("{per_part} {joins:?} {sql}\n{shown}");
                assert_eq!(got, expected, "{context}");
                assert_eq!(before, expected, "{context}");
                assert!(!filtered(&plain), "{context}");
                if *expect {
                    assert!(!expected.is_empty(), "{context}");
                }
                // With 120 supplies per part the filtered supplies are not
                // smaller than the filtered lines.
                if per_part == 4 && !sql.contains("'none'") {
                    assert_eq!(filtered(&plan), *expect, "{context}");
                }
            }
        }
    }
}

async fn options(executor: Executor) {
    let sql = QUERIES[0].0;
    // A build under the minimum, and collected builds off.
    for set in [
        (|o: AdapterOptions| o.with_key_filtered_builds(1 << 20))
            as fn(AdapterOptions) -> AdapterOptions,
        |o| o.with_key_filtered_builds(1).with_collected_builds(0),
    ] {
        let ctx = adapter(&executor, config(), 4, Placement::Cpu, set);
        assert!(!filtered(&run(&ctx, sql).await.0));
    }
    // A session that keeps its joins' sides.
    let mut keep = config();
    keep.options_mut().optimizer.join_reordering = false;
    let ctx = adapter(&executor, keep, 4, Placement::Cpu, |o| {
        o.with_key_filtered_builds(1)
    });
    assert!(!filtered(&run(&ctx, sql).await.0));
}

/// How many joins of the executed plan addressed their build directly.
fn direct(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let own = plan.downcast_ref::<HashJoinExec>().map_or(0, |j| {
        j.metrics()
            .and_then(|m| m.sum_by_name("array_map_created_count"))
            .map_or(0, |v| v.as_usize())
    });
    own + plan.children().into_iter().map(direct).sum::<usize>()
}

async fn direct_joins(executor: Executor) {
    // 1500 keys 20 apart, over the 1024 values DataFusion always addresses.
    let sql = "SELECT count(*), sum(l_qty) FROM line JOIN \
               (SELECT l_qty AS k FROM line WHERE l_qty % 20 = 7) t ON l_qty = k";
    let density = |ctx: &SessionContext| {
        ctx.state()
            .config_options()
            .execution
            .perfect_hash_join_min_key_density
    };
    let cpu = SessionContext::new_with_config(config());
    register_tables(&cpu, 4);
    let (plain, expected) = run(&cpu, sql).await;
    assert_eq!(direct(&plain), 0);
    let on = adapter(&executor, config(), 4, Placement::Cpu, |o| o);
    let (plan, got) = run(&on, sql).await;
    assert_eq!(got, expected);
    assert_eq!(
        direct(&plan),
        1,
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
    let off = adapter(&executor, config(), 4, Placement::Cpu, |o| {
        o.with_direct_join_density(0.0)
    });
    assert_eq!(density(&off), density(&cpu));
    // A limited memory pool keeps the smaller hash tables.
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
            AdapterOptions::throughput(executor.clone()),
        )
        .build(),
    );
    assert_eq!(density(&limited), density(&cpu));
    // A session's own setting wins.
    let mut own = config();
    own.options_mut()
        .execution
        .perfect_hash_join_min_key_density = 0.5;
    let own = adapter(&executor, own, 4, Placement::Cpu, |o| o);
    assert_eq!(density(&own), 0.5);
}

async fn all(executor: Executor) {
    same_rows(executor.clone()).await;
    options(executor.clone()).await;
    direct_joins(executor).await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_filtered_builds_cpu() {
    all(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_filtered_builds_metal() {
    all(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
}
