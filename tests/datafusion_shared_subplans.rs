//! G26: repeated subplans of one query run once, against DataFusion's own
//! results.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{AdapterOptions, Placement, SharedResources, SharedSubplanExec, register},
};
use datafusion::{
    arrow::util::display::{ArrayFormatter, FormatOptions},
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{sync::Arc, time::Duration};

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
    let batches = collect(plan.clone(), ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{e}\n{sql}\n{}", displayable(plan.as_ref()).indent(true)));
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
    max_bytes: u64,
) -> SessionContext {
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features()
                .with_config(config(partitions, partitioned)),
            AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                .with_min_device_rows(0)
                // Placement is pinned by the switches; the cost model would
                // keep the small test tables on CPU.
                .with_cost_model(None)
                .with_join_placement(joins)
                .with_partitioned_joins(true)
                .with_row_fragment_placement(Placement::Device)
                .with_group_aggregate_placement(Placement::Device)
                .with_shared_subplans(max_bytes),
        )
        .build(),
    );
    register_tables(&ctx, partitions);
    ctx
}

/// (SQL, whether it must share a subplan)
const QUERIES: &[(&str, bool)] = &[
    // TPC-H Q11 shape: the subquery's join reads fewer columns.
    (
        "SELECT o_cust, sum(o_price * l_qty) AS v FROM cust JOIN ord ON c_key = o_cust \
         JOIN line ON o_key = l_order WHERE c_name LIKE 'c1%' GROUP BY o_cust \
         HAVING sum(o_price * l_qty) > (SELECT sum(o_price * l_qty) * 0.01 FROM cust \
         JOIN ord ON c_key = o_cust JOIN line ON o_key = l_order WHERE c_name LIKE 'c1%') \
         ORDER BY v DESC, o_cust",
        true,
    ),
    // TPC-H Q15 shape: one aggregate view read twice.
    (
        "WITH rev AS (SELECT l_order, sum(l_qty) AS total FROM line WHERE l_qty > 3 \
         GROUP BY l_order) SELECT o_key, o_price, total FROM ord JOIN rev ON o_key = l_order \
         WHERE total = (SELECT max(total) FROM rev) ORDER BY o_key",
        true,
    ),
    // Both inputs of one join: the consumers run at the same time.
    (
        "WITH a AS (SELECT o_cust, count(*) AS n, sum(o_price) AS p FROM ord GROUP BY o_cust) \
         SELECT x.o_cust, x.n, x.p, y.n, y.p FROM a x JOIN a y ON x.o_cust = y.o_cust + 1",
        true,
    ),
    (
        "SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust WHERE o_price > 900 \
         UNION ALL SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust \
         WHERE o_price > 900",
        true,
    ),
    // All three joins have equal output schemas. Only the two identical
    // predicates can share, even with an unrelated branch between them.
    (
        "SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust WHERE o_price > 900 \
         UNION ALL SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust WHERE o_price > 901 \
         UNION ALL SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust WHERE o_price > 900",
        true,
    ),
    // The optimizer computes the casts below each aggregate, and numbers
    // them through the query. The second reader drops most columns.
    (
        "WITH m AS (SELECT o_cust, stddev(CAST(o_price AS DOUBLE)) AS sd, \
         avg(CAST(o_price AS DOUBLE)) AS mean FROM ord GROUP BY o_cust) \
         SELECT x.o_cust, round(x.sd / x.mean, 6), y.o_cust FROM m x \
         JOIN m y ON x.o_cust = y.o_cust + 1 WHERE x.sd > 1 AND y.sd / y.mean > 0.5",
        true,
    ),
    // Different filters: nothing to share.
    (
        "SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust WHERE o_price > 900 \
         UNION ALL SELECT c_key, o_price FROM cust JOIN ord ON c_key = o_cust \
         WHERE o_price > 901",
        false,
    ),
    (
        "SELECT o_cust, sum(o_price * l_qty) AS v FROM cust JOIN ord ON c_key = o_cust \
         JOIN line ON o_key = l_order WHERE c_name LIKE 'c1%' GROUP BY o_cust \
         HAVING sum(o_price * l_qty) > (SELECT sum(o_price * l_qty) * 0.01 FROM cust \
         JOIN ord ON c_key = o_cust JOIN line ON o_key = l_order WHERE c_name LIKE 'c2%') \
         ORDER BY v DESC, o_cust",
        false,
    ),
];

/// Groups of `SharedSubplanExec`: the rows each consumer's input produced
/// and the rows each consumer read, over every execution so far.
type Group = (String, Vec<(usize, usize)>, Vec<usize>);

fn groups(plan: &Arc<dyn ExecutionPlan>) -> Vec<Group> {
    fn walk(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<Group>) {
        if let Some(s) = plan.downcast_ref::<SharedSubplanExec>() {
            let shown = displayable(plan.as_ref()).one_line().to_string();
            let group = shown.split(", consumer").next().unwrap().to_string();
            // Consumers may hold one input node: count each node once.
            let node = Arc::as_ptr(s.input()) as *const () as usize;
            let input = s
                .input()
                .metrics()
                .and_then(|m| m.output_rows())
                .unwrap_or(0);
            let read = plan.metrics().and_then(|m| m.output_rows()).unwrap_or(0);
            match out.iter_mut().find(|g| g.0 == group) {
                Some(g) => {
                    if g.1.iter().all(|(n, _)| *n != node) {
                        g.1.push((node, input));
                    }
                    g.2.push(read);
                }
                None => out.push((group, vec![(node, input)], vec![read])),
            }
        }
        for c in plan.children() {
            walk(c, out);
        }
    }
    let mut out = vec![];
    walk(plan, &mut out);
    out
}

#[allow(dead_code)]
async fn probe(executor: Executor) {
    let resources = SharedResources::default();
    let ctx = adapter(&executor, &resources, 1, false, Placement::Device, 64 << 20);
    let plan = ctx
        .sql(QUERIES[0].0)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    fn each(p: &Arc<dyn ExecutionPlan>, out: &mut Vec<Arc<dyn ExecutionPlan>>) {
        out.push(p.clone());
        for c in p.children() {
            each(c, out);
        }
    }
    let mut all = vec![];
    each(&plan, &mut all);
    for p in all.iter().rev() {
        let r = collect(p.clone(), ctx.task_ctx()).await;
        eprintln!(
            "PROBE {} -> {:?}",
            displayable(p.as_ref())
                .one_line()
                .to_string()
                .chars()
                .take(150)
                .collect::<String>(),
            r.map(|b| b.iter().map(|b| b.num_rows()).sum::<usize>())
                .map_err(|e| e.to_string())
        );
    }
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
        let shared = adapter(
            &executor,
            &resources,
            partitions,
            partitioned,
            joins,
            64 << 20,
        );
        let plain = adapter(&executor, &resources, partitions, partitioned, joins, 0);
        for (sql, shares) in QUERIES {
            let ordered = sql.contains("ORDER BY");
            let (_, mut expected) = run(&cpu, sql).await;
            let (plain_plan, mut before) = run(&plain, sql).await;
            let (plan, mut got) = tokio::time::timeout(Duration::from_secs(60), run(&shared, sql))
                .await
                .expect("shared consumers must not wait on each other");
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
            assert!(!plain_shown.contains("SharedSubplanExec"), "{plain_shown}");
            let found = groups(&plan);
            assert_eq!(!found.is_empty(), *shares, "{context}");
            for (group, inputs, reads) in &found {
                // Every consumer read the same rows. DataFusion's own
                // operators keep their metrics when rebuilt, so only
                // device copies show that a single input ran.
                assert!(reads.len() >= 2, "{group} {context}");
                assert!(
                    reads.iter().all(|&r| r == reads[0]),
                    "{group} {reads:?} {context}"
                );
                if joins == Placement::Device {
                    let ran: Vec<_> = inputs.iter().map(|(_, n)| *n).filter(|&n| n > 0).collect();
                    assert!(ran.len() <= 1, "{group} {inputs:?} {context}");
                    assert_eq!(
                        ran.iter().sum::<usize>(),
                        reads[0],
                        "{group} {inputs:?} {context}"
                    );
                }
            }
            drop((plan, plain_plan));
            let snap = resources.snapshot();
            assert_eq!(
                (snap.active_streams, snap.active_requests, snap.device_bytes),
                (0, 0, 0),
                "{snap:?}"
            );
            assert_eq!(shared.runtime_env().memory_pool.reserved(), 0, "{context}");
        }
    }
}

/// Limits that the output turns out to exceed, or not: some consumers then run
/// copies of their own, and the rows stay the same.
async fn limits(executor: Executor) {
    let cpu = SessionContext::new_with_config(config(4, false));
    register_tables(&cpu, 4);
    let mut expected = vec![];
    for (sql, _) in QUERIES {
        let (_, mut rows) = run(&cpu, sql).await;
        rows.sort_unstable();
        expected.push(rows);
    }
    let resources = SharedResources::default();
    for joins in [Placement::Cpu, Placement::Device] {
        let mut shared = 0;
        for limit in (8..=20).map(|bits| 1 << bits) {
            let ctx = adapter(&executor, &resources, 4, false, joins, limit);
            for ((sql, _), expected) in QUERIES.iter().zip(&expected) {
                let (plan, mut got) = tokio::time::timeout(Duration::from_secs(60), run(&ctx, sql))
                    .await
                    .expect("consumers must not wait on each other");
                got.sort_unstable();
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                assert_eq!(&got, expected, "{limit} {sql}\n{shown}");
                shared += groups(&plan).len();
                drop(plan);
                assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0, "{limit} {sql}");
            }
        }
        assert!(shared > 0);
    }
}

/// An error in the shared subtree reaches every consumer once; nothing
/// waits for a consumer that stopped.
async fn errors(executor: Executor) {
    let resources = SharedResources::default();
    let ctx = adapter(&executor, &resources, 4, false, Placement::Device, 64 << 20);
    let sql = "WITH a AS (SELECT o_cust, sum(o_price / (o_price - o_price)) AS p FROM ord \
               GROUP BY o_cust) SELECT x.o_cust, x.p, y.p FROM a x JOIN a y ON x.o_cust = y.o_cust";
    let cpu = SessionContext::new_with_config(config(4, false));
    register_tables(&cpu, 4);
    assert!(cpu.sql(sql).await.unwrap().collect().await.is_err());
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let shown = displayable(plan.as_ref()).indent(true).to_string();
    assert!(shown.contains("SharedSubplanExec"), "{shown}");
    let result = tokio::time::timeout(
        Duration::from_secs(60),
        collect(plan.clone(), ctx.task_ctx()),
    )
    .await
    .expect("no consumer waits after an error");
    assert!(result.is_err(), "{shown}");
    drop(plan);
    // DataFusion aborts the spawned input tasks of a failed query
    // asynchronously; their streams end, and free their memory, shortly after.
    let pool = &ctx.runtime_env().memory_pool;
    for _ in 0..200 {
        if resources.snapshot().active_streams == 0 && pool.reserved() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let snap = resources.snapshot();
    assert_eq!(
        (snap.active_streams, snap.active_requests, snap.device_bytes),
        (0, 0, 0),
        "{snap:?}"
    );
    assert_eq!(pool.reserved(), 0);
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
    async fn limits_cpu() {
        limits(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn errors_cpu() {
        errors(executor()).await;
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
    async fn limits_metal() {
        limits(executor()).await;
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn errors_metal() {
        errors(executor()).await;
    }
}
