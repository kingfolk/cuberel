//! Limited GROUP BYs that look up the columns their key determines after the
//! limit, against DataFusion's own results
//! (`docs/experiments/roadmap-2026-12.md`, Q10).
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringViewArray};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, SharedResources, register},
};
use datafusion::{
    arrow::util::pretty::pretty_format_batches,
    common::tree_node::{TreeNode, TreeNodeRecursion},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

const PARTITIONS: usize = 4;

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn add(ctx: &SessionContext, name: &str, columns: Vec<(&str, ArrayRef)>) {
    let batch = RecordBatch::try_from_iter_with_nullable(
        columns.into_iter().map(|(name, array)| (name, array, true)),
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

fn ints(values: impl Iterator<Item = Option<i64>>) -> ArrayRef {
    Arc::new(values.collect::<Int64Array>())
}

fn strings(values: impl Iterator<Item = Option<String>>) -> ArrayRef {
    Arc::new(values.collect::<StringViewArray>())
}

/// `nation`, `cust` and `ord`, whose customers may be NULL or missing.
/// `twice` is `cust` with two rows of one key, `holes` with two NULL keys.
fn tables(ctx: &SessionContext) {
    let mut state = 0x9e37_79b9u64;
    add(
        ctx,
        "nation",
        vec![
            ("n_key", ints((0..10).map(Some))),
            (
                "n_name",
                strings((0..10).map(|i| Some(format!("nation {i}")))),
            ),
        ],
    );
    let n = 400i64;
    for (table, key) in [
        ("cust", (|i| Some(i * 3)) as fn(i64) -> Option<i64>),
        ("twice", |i| Some(if i == 7 { 24 } else { i * 3 })),
        ("holes", |i| (i != 7 && i != 8).then_some(i * 3)),
    ] {
        let name = |i: i64| (i % 13 != 0).then(|| format!("customer number {}", i % 97));
        let note = |i: i64| Some(format!("a comment long enough to have a buffer, {i}"));
        add(
            ctx,
            table,
            vec![
                // A customer of no nation, and one of an unknown one.
                (
                    "c_nation",
                    ints((0..n).map(|i| (i % 50 != 1).then_some(i % 11))),
                ),
                ("c_key", ints((0..n).map(key))),
                ("c_name", strings((0..n).map(name))),
                ("c_bal", ints((0..n).map(|i| Some(i * i % 1000)))),
                ("c_note", strings((0..n).map(note))),
            ],
        );
    }
    let rows = 20_000;
    let mut column = |range: u64| -> ArrayRef {
        ints((0..rows).map(|_| {
            let value = (next(&mut state) % range) as i64;
            (!next(&mut state).is_multiple_of(16)).then_some(value)
        }))
    };
    let (cust, price, day) = (column(1300), column(1000), column(100));
    add(
        ctx,
        "ord",
        vec![
            ("o_key", ints((0..rows).map(Some))),
            ("o_cust", cust),
            ("o_price", price),
            ("o_day", day),
        ],
    );
}

fn config() -> SessionConfig {
    SessionConfig::new().with_target_partitions(PARTITIONS)
}

fn adapter(executor: &Executor, set: impl Fn(AdapterOptions) -> AdapterOptions) -> SessionContext {
    let options =
        AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
            .with_cost_model(None)
            .with_join_placement(Placement::Cpu)
            .with_min_device_rows(1 << 40)
            .with_late_columns(1);
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config()),
            set(options),
        )
        .build(),
    );
    tables(&ctx);
    ctx
}

/// The plan, its rows in order, and the group keys of its last aggregate.
async fn run(ctx: &SessionContext, sql: &str) -> (String, String, usize) {
    let plan = ctx.sql(sql).await.unwrap();
    let plan = plan.create_physical_plan().await.unwrap();
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    let mut keys = 0;
    plan.apply(|p: &Arc<dyn ExecutionPlan>| {
        Ok(match p.downcast_ref::<AggregateExec>() {
            Some(a) => {
                keys = a.group_expr().expr().len();
                TreeNodeRecursion::Stop
            }
            // It shows the aggregate it runs; these keys are plain columns.
            None if p.name() == "RadixAggregateExec" => {
                let shown = displayable(p.as_ref()).one_line().to_string();
                let groups = shown
                    .split("gby=[")
                    .nth(1)
                    .and_then(|g| g.split(']').next());
                keys = groups.map_or(0, |g| g.split(", ").count());
                TreeNodeRecursion::Stop
            }
            None => TreeNodeRecursion::Continue,
        })
    })
    .unwrap();
    let batches = collect(plan, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{sql}\n{shown}"));
    (
        shown,
        pretty_format_batches(&batches).unwrap().to_string(),
        keys,
    )
}

/// (SQL, the group keys left)
const QUERIES: &[(&str, usize)] = &[
    // TPC-H Q10.
    (
        "SELECT c_key, c_name, sum(o_price * (100 - o_day)) AS v, c_bal, n_name, c_note \
         FROM cust, ord, nation WHERE c_key = o_cust AND o_day < 60 AND c_nation = n_key \
         GROUP BY c_key, c_name, c_bal, c_note, n_name ORDER BY v DESC, c_key LIMIT 20",
        1,
    ),
    // Grouped by the orders' copy of the key.
    (
        "SELECT o_cust, n_name, c_note, count(*) AS n FROM cust, ord, nation \
         WHERE c_key = o_cust AND c_nation = n_key \
         GROUP BY n_name, o_cust, c_note ORDER BY n DESC, o_cust LIMIT 7 OFFSET 3",
        1,
    ),
    // Without the nation's name, its join still drops customers.
    (
        "SELECT c_key, c_note, min(o_price) AS v FROM cust, ord, nation \
         WHERE c_key = o_cust AND c_nation = n_key \
         GROUP BY c_key, c_note ORDER BY v, c_key DESC LIMIT 30",
        1,
    ),
    // A column that orders the rows stays.
    (
        "SELECT c_name, c_key, c_note, max(o_day) AS d FROM cust, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_note, c_name ORDER BY c_name DESC NULLS LAST, c_key LIMIT 25",
        2,
    ),
    // So does one the customer does not determine.
    (
        "SELECT c_key, o_day, c_note, sum(o_price) AS v FROM cust, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_note, o_day ORDER BY v DESC, c_key, o_day LIMIT 25",
        2,
    ),
    // Expressions above, filters and other aggregates inside.
    (
        "SELECT upper(c_name) AS u, c_key + c_bal AS s, c_note, \
         avg(o_price) FILTER (WHERE o_day > 50) AS v, count(DISTINCT o_day) AS n, \
         max(c_name) AS m FROM cust, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_bal, c_note, c_name ORDER BY n * 2 DESC, c_key LIMIT 11",
        1,
    ),
    // Both sides decide about a pair of rows, and a semi join below.
    (
        "SELECT c_key, c_note, count(*) AS n FROM cust JOIN ord \
         ON c_key = o_cust AND o_price > c_bal \
         WHERE o_day IN (SELECT n_key FROM nation WHERE n_name <> 'nation 3') \
         GROUP BY c_key, c_note ORDER BY n DESC, c_key LIMIT 10",
        1,
    ),
    // No group at all.
    (
        "SELECT c_key, c_note, count(*) AS n FROM cust, ord WHERE c_key = o_cust \
         AND o_price + c_bal < 0 GROUP BY c_key, c_note ORDER BY n DESC, c_key LIMIT 10",
        1,
    ),
    // Two customers of one key, and customers without one.
    (
        "SELECT c_key, c_note, count(*) AS n FROM twice, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_note ORDER BY n DESC, c_key, c_note LIMIT 400",
        2,
    ),
    (
        "SELECT c_key, c_note, count(*) AS n FROM holes, ord WHERE c_bal = o_price \
         GROUP BY c_key, c_note ORDER BY c_key NULLS FIRST, n LIMIT 10",
        2,
    ),
    // An order without a customer has NULLs for it.
    (
        "SELECT o_cust, c_note, count(*) AS n FROM ord LEFT JOIN cust ON c_key = o_cust \
         GROUP BY o_cust, c_note ORDER BY n DESC, o_cust LIMIT 10",
        2,
    ),
    // Every group is shown, or too many to look up.
    (
        "SELECT c_key, c_note, count(*) AS n FROM cust, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_note ORDER BY n DESC, c_key",
        2,
    ),
    (
        "SELECT c_key, c_note, count(*) AS n FROM cust, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_note ORDER BY n DESC, c_key LIMIT 5000",
        2,
    ),
    // No string to leave out.
    (
        "SELECT c_key, c_bal, count(*) AS n FROM cust, ord WHERE c_key = o_cust \
         GROUP BY c_key, c_bal ORDER BY n DESC, c_key LIMIT 10",
        2,
    ),
];

async fn all(executor: Executor) {
    let plain = SessionContext::new_with_config(config());
    tables(&plain);
    let late = adapter(&executor, |o| o);
    let off = adapter(&executor, |o| o.with_late_columns(0));
    let few = adapter(&executor, |o| o.with_late_columns(1 << 20));
    for (sql, left) in QUERIES {
        let (_, expected, keys) = run(&plain, sql).await;
        let (plan, got, grouped) = run(&late, sql).await;
        assert_eq!(got, expected, "{sql}\n{plan}");
        assert_eq!(grouped, *left, "{sql}\n{plan}");
        for ctx in [&off, &few] {
            let (plan, got, grouped) = run(ctx, sql).await;
            assert_eq!((got, grouped), (expected.clone(), keys), "{sql}\n{plan}");
        }
    }
    // The strings are read by the lookup alone.
    let (plan, ..) = run(&late, QUERIES[0].0).await;
    let below = plan.split("AggregateExec").last().unwrap();
    for column in ["c_name", "c_note", "c_bal", "n_name"] {
        assert!(!below.contains(column), "{column}\n{plan}");
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn late_columns_cpu() {
    all(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn late_columns_metal() {
    all(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap()).await;
}
