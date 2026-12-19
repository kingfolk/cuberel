//! G25: semi joins pushed to where their key enters the plan, against
//! DataFusion's own results.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, SharedResources, register},
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    common::JoinType,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable, joins::HashJoinExec},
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

/// customers, orders and order lines with NULL keys, duplicate keys and
/// orders without lines.
fn tables() -> [(&'static str, RecordBatch); 3] {
    let mut state = 0x9e37_79b9u64;
    let cust = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("c_key", DataType::Int64, false),
            Field::new("c_name", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..500)),
            Arc::new(StringArray::from(
                (0..500)
                    .map(|i| (i % 11 != 0).then(|| format!("c{}", i % 97)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let orders = 6000i64;
    let ord = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("o_key", DataType::Int64, true),
            Field::new("o_cust", DataType::Int64, false),
            Field::new("o_price", DataType::Int32, false),
        ])),
        vec![
            Arc::new(Int64Array::from(
                (0..orders)
                    .map(|i| (i % 401 != 5).then_some(i * 4))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..orders).map(|_| (next(&mut state) % 520) as i64),
            )),
            Arc::new(Int32Array::from_iter_values(
                (0..orders).map(|_| (next(&mut state) % 1000) as i32),
            )),
        ],
    )
    .unwrap();
    let mut key = vec![];
    let mut qty = vec![];
    for o in 0..orders {
        for _ in 0..(next(&mut state) % 7) {
            // Lines of missing orders, and NULL order keys.
            key.push(match next(&mut state) % 50 {
                0 => None,
                1 => Some(o * 4 + 1),
                _ => Some(o * 4),
            });
            qty.push((next(&mut state) % 50) as i64 + 1);
        }
    }
    let line = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("l_order", DataType::Int64, true),
            Field::new("l_qty", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(key)),
            Arc::new(Int64Array::from(qty)),
        ],
    )
    .unwrap();
    [("cust", cust), ("ord", ord), ("line", line)]
}

fn register_tables(ctx: &SessionContext, partitions: usize) {
    for (name, batch) in tables() {
        let rows = batch.num_rows();
        let chunk = rows.div_ceil(partitions * 3);
        let mut parts = vec![vec![]; partitions];
        for (i, start) in (0..rows).step_by(chunk).enumerate() {
            parts[i % partitions].push(batch.slice(start, chunk.min(rows - start)));
        }
        ctx.register_table(
            name,
            Arc::new(MemTable::try_new(batch.schema(), parts).unwrap()),
        )
        .unwrap();
    }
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
    joins: Placement,
    push: bool,
) -> SessionContext {
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(config(partitions, partitioned)),
            AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                .with_min_device_rows(0)
                .with_join_placement(joins)
                .with_partitioned_joins(true)
                .with_row_fragment_placement(Placement::Device)
                .with_group_aggregate_placement(Placement::Device)
                .with_semi_join_pushdown(push),
        )
        .build(),
    );
    register_tables(&ctx, partitions);
    ctx
}

/// (SQL, whether the semi join must leave the top of its join tree)
const QUERIES: &[(&str, bool)] = &[
    // TPC-H Q18 shape: the key comes from the middle input.
    (
        "SELECT c_name, c_key, o_key, o_price, sum(l_qty) FROM cust JOIN ord ON c_key = o_cust \
         JOIN line ON o_key = l_order WHERE o_key IN \
         (SELECT l_order FROM line GROUP BY l_order HAVING sum(l_qty) > 150) \
         GROUP BY c_name, c_key, o_key, o_price ORDER BY o_price DESC, o_key LIMIT 40",
        true,
    ),
    // The key named from the line side, the set with NULLs and duplicates.
    (
        "SELECT o_key, l_qty FROM ord JOIN line ON o_key = l_order \
         WHERE l_order IN (SELECT l_order FROM line WHERE l_qty < 3)",
        true,
    ),
    // Correlated EXISTS with a filtered set.
    (
        "SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust \
         WHERE EXISTS (SELECT 1 FROM line WHERE l_order = o_key AND l_qty > 48)",
        true,
    ),
    // A join filter on the inner join and an empty set.
    (
        "SELECT o_key, l_qty FROM ord JOIN line ON o_key = l_order AND l_qty > o_price % 50 \
         WHERE o_key IN (SELECT l_order FROM line WHERE l_qty > 1000)",
        true,
    ),
    // The key is an expression: not a plain column above the joins.
    (
        "SELECT c_key, o_key FROM cust JOIN ord ON c_key = o_cust \
         WHERE o_key + 1 IN (SELECT l_order FROM line WHERE l_qty > 45)",
        false,
    ),
    // The other input of the join is filtered: the join already drops
    // most rows, so the semi join stays above it.
    (
        "SELECT c_key, o_key FROM cust JOIN ord ON c_key = o_cust \
         WHERE c_name LIKE 'c1%' AND o_key IN (SELECT l_order FROM line WHERE l_qty > 45)",
        false,
    ),
    // Over an outer join, a NOT IN and a NOT EXISTS: not moved.
    (
        "SELECT o_key, c_name FROM ord LEFT JOIN cust ON c_key = o_cust \
         WHERE o_key IN (SELECT l_order FROM line WHERE l_qty > 45)",
        false,
    ),
    (
        "SELECT c_key, o_key FROM cust JOIN ord ON c_key = o_cust \
         WHERE NOT EXISTS (SELECT 1 FROM line WHERE l_order = o_key)",
        false,
    ),
];

fn semi_at_top(shown: &str) -> bool {
    // A semi join whose filtered child (the first of LeftSemi, the second of
    // RightSemi) is a join, directly or under CoalescePartitionsExec /
    // RepartitionExec nodes.
    let lines: Vec<&str> = shown.lines().collect();
    let depth = |l: &str| l.len() - l.trim_start().len();
    let join = |l: &str| l.contains("join_type=Inner") || l.contains("join_type=Left,");
    let wrapper = |l: &str| {
        let l = l.trim_start();
        l.starts_with("CoalescePartitionsExec") || l.starts_with("RepartitionExec")
    };
    lines.iter().enumerate().any(|(i, l)| {
        let child = if l.contains("join_type=LeftSemi") {
            0
        } else if l.contains("join_type=RightSemi") {
            1
        } else {
            return false;
        };
        let below = &lines[i + 1..];
        let end = below
            .iter()
            .position(|b| depth(b) <= depth(l))
            .unwrap_or(below.len());
        (0..end)
            .filter(|&c| depth(below[c]) == depth(l) + 2)
            .nth(child)
            .and_then(|c| below[c..end].iter().find(|l| !wrapper(l)))
            .is_some_and(|l| join(l))
    })
}

async fn semantics(executor: Executor) {
    for (partitions, partitioned, joins) in [
        (1, false, Placement::Device),
        (4, false, Placement::Device),
        (4, true, Placement::Device),
        (4, true, Placement::Cpu),
        (3, false, Placement::Cpu),
    ] {
        let cpu = SessionContext::new_with_config(config(partitions, partitioned));
        register_tables(&cpu, partitions);
        let resources = SharedResources::default();
        let pushed = adapter(&executor, &resources, partitions, partitioned, joins, true);
        let plain = adapter(&executor, &resources, partitions, partitioned, joins, false);
        for (sql, moved) in QUERIES {
            let ordered = sql.contains("ORDER BY");
            let (_, mut expected) = run(&cpu, sql).await;
            let (plain_plan, mut before) = run(&plain, sql).await;
            let (plan, mut got) = run(&pushed, sql).await;
            if !ordered {
                expected.sort_unstable();
                before.sort_unstable();
                got.sort_unstable();
            }
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            let context = format!("{partitions} {partitioned} {joins:?} {sql}\n{shown}");
            assert_eq!(got, expected, "{context}");
            assert_eq!(before, expected, "{context}");
            let plain_shown = displayable(plain_plan.as_ref()).indent(true).to_string();
            if *moved {
                assert!(semi_at_top(&plain_shown), "{context}\n{plain_shown}");
                assert!(!semi_at_top(&shown), "{context}");
            } else {
                assert_eq!(
                    shown.matches("Semi").count(),
                    plain_shown.matches("Semi").count(),
                    "{context}\n{plain_shown}"
                );
            }
            drop((plan, plain_plan));
            let snap = resources.snapshot();
            assert_eq!(
                (snap.active_streams, snap.active_requests, snap.device_bytes),
                (0, 0, 0),
                "{snap:?}"
            );
        }
    }
}

/// The set side is built once however many partitions read the filtered
/// input.
async fn set_runs_once(executor: Executor) {
    let resources = SharedResources::default();
    let ctx = adapter(&executor, &resources, 4, true, Placement::Cpu, true);
    let cpu = SessionContext::new_with_config(config(4, true));
    register_tables(&cpu, 4);
    let (_, count) = run(
        &cpu,
        "SELECT count(*) FROM (SELECT l_order FROM line GROUP BY l_order \
         HAVING sum(l_qty) > 150)",
    )
    .await;
    let (plan, _) = run(&ctx, QUERIES[0].0).await;
    fn semis(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<usize>) {
        if let Some(join) = plan.downcast_ref::<HashJoinExec>()
            && *join.join_type() == JoinType::RightSemi
        {
            let metrics = plan.metrics().unwrap();
            out.push(metrics.sum_by_name("build_input_rows").unwrap().as_usize());
        }
        for c in plan.children() {
            semis(c, out);
        }
    }
    let mut built = vec![];
    semis(&plan, &mut built);
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    assert_eq!(built, vec![count[0].parse::<usize>().unwrap()], "{shown}");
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
    async fn set_runs_once_cpu() {
        set_runs_once(executor()).await;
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
    async fn set_runs_once_metal() {
        set_runs_once(executor()).await;
    }
}
