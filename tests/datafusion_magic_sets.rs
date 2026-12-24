//! Phase 2 of `docs/experiments/roadmap-2026-12.md`: a GROUP BY's input filtered by the
//! keys its join looks up, against DataFusion's own results.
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

/// Parts with NULL brands, supplies, and lines with NULL part keys and part
/// keys of no part.
fn tables() -> [(&'static str, RecordBatch); 3] {
    let mut state = 0x2545_f491u64;
    let part = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("p_key", DataType::Int64, false),
            Field::new("p_brand", DataType::Utf8, true),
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
    let supply = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("s_part", DataType::Int64, false),
            Field::new("s_supp", DataType::Int64, false),
            Field::new("s_avail", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values((0..1600).map(|i| i / 4))),
            Arc::new(Int64Array::from_iter_values((0..1600).map(|i| i % 4))),
            Arc::new(Int64Array::from_iter_values(
                (0..1600).map(|_| (next(&mut state) % 120) as i64),
            )),
        ],
    )
    .unwrap();
    let n = 20_000;
    let line = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("l_part", DataType::Int64, true),
            Field::new("l_supp", DataType::Int64, false),
            Field::new("l_qty", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(
                (0..n)
                    .map(|_| match next(&mut state) % 40 {
                        0 => None,
                        _ => Some((next(&mut state) % 450) as i64),
                    })
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|_| (next(&mut state) % 4) as i64),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|_| (next(&mut state) % 50) as i64 + 1),
            )),
        ],
    )
    .unwrap();
    [("part", part), ("supply", supply), ("line", line)]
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

fn config(partitions: usize) -> SessionConfig {
    SessionConfig::new().with_target_partitions(partitions)
}

fn adapter(
    executor: &Executor,
    resources: &SharedResources,
    partitions: usize,
    joins: Placement,
    magic: bool,
) -> SessionContext {
    let ctx = SessionContext::new_with_state(
        register(
            SessionStateBuilder::new_with_default_features().with_config(config(partitions)),
            AdapterOptions::throughput_with_resources(executor.clone(), resources.clone())
                .with_min_device_rows(0)
                .with_join_placement(joins)
                .with_group_aggregate_placement(Placement::Device)
                .with_magic_sets(magic),
        )
        .build(),
    );
    register_tables(&ctx, partitions);
    ctx
}

/// (SQL, whether a GROUP BY's input gets a semi join)
const QUERIES: &[(&str, bool)] = &[
    // TPC-H Q17 shape: a correlated scalar subquery over a filtered part.
    (
        "SELECT sum(l_qty) FROM line, part WHERE p_key = l_part AND p_brand = 'b3' \
         AND l_qty < (SELECT 0.5 * avg(l_qty) FROM line WHERE l_part = p_key)",
        true,
    ),
    // TPC-H Q20 shape: the key reaches the filtered part through a semi
    // join, and the GROUP BY has two keys.
    (
        "SELECT s_supp, count(*) FROM supply WHERE s_part IN \
         (SELECT p_key FROM part WHERE p_brand LIKE 'b1%') AND s_avail > \
         (SELECT 0.02 * sum(l_qty) FROM line WHERE l_part = s_part AND l_supp = s_supp) \
         GROUP BY s_supp",
        true,
    ),
    // An inner join with a derived table, and with HAVING.
    (
        "SELECT p_key, s FROM part JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON p_key = l_part WHERE p_brand = 'b7'",
        true,
    ),
    (
        "SELECT p_key, s FROM part JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part HAVING sum(l_qty) > 1200) t ON p_key = l_part WHERE p_brand = 'b7'",
        true,
    ),
    // The groups on the side a left join does not preserve.
    (
        "SELECT p_key, s FROM part LEFT JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON p_key = l_part WHERE p_brand = 'b9'",
        true,
    ),
    // The groups preserved by the left join: unchanged.
    (
        "SELECT l_part, s, p_key FROM (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t LEFT JOIN (SELECT p_key FROM part WHERE p_brand = 'b9') p \
         ON p_key = l_part",
        false,
    ),
    // An unfiltered key side, a grouping expression and NOT IN: unchanged.
    (
        "SELECT p_key, s FROM part JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON p_key = l_part",
        false,
    ),
    (
        "SELECT p_key, s FROM part JOIN (SELECT l_part + 1 AS k, sum(l_qty) AS s FROM line \
         GROUP BY l_part + 1) t ON p_key = k WHERE p_brand = 'b7'",
        false,
    ),
    // A volatile filter (here always true) may keep other rows when read again.
    (
        "SELECT p_key, s FROM part JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON p_key = l_part WHERE p_brand = 'b7' AND random() < 2.0",
        false,
    ),
    (
        "SELECT p_key FROM part WHERE p_brand = 'b2' AND p_key NOT IN \
         (SELECT l_part FROM line WHERE l_part IS NOT NULL GROUP BY l_part \
         HAVING sum(l_qty) > 1300)",
        false,
    ),
];

/// (rows, SQL). A filter by the keys reads the key side a second time. If that
/// gives other rows, it drops groups that the join still looks up. Every key
/// here has a group, so the query returns every row of its key side.
const READ_ONCE: &[(&str, &str)] = &[
    // A volatile key: 369 parts have a brand.
    (
        "369",
        "SELECT count(*) FROM (SELECT CAST(floor(random() * 400) AS BIGINT) AS k FROM part \
         WHERE p_brand IS NOT NULL) b JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON k = l_part",
    ),
    // The rows that a limit picks, and those that a window numbers.
    (
        "100",
        "SELECT count(*) FROM (SELECT p_key FROM (SELECT * FROM part LIMIT 100) \
         WHERE p_key >= 0) b JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON p_key = l_part",
    ),
    (
        "100",
        "SELECT count(*) FROM (SELECT p_key FROM (SELECT p_key, row_number() OVER () AS n \
         FROM part) WHERE n <= 100) b JOIN (SELECT l_part, sum(l_qty) AS s FROM line \
         GROUP BY l_part) t ON p_key = l_part",
    ),
];

async fn semantics(executor: Executor) {
    for (partitions, joins) in [
        (1, Placement::Device),
        (4, Placement::Device),
        (4, Placement::Cpu),
    ] {
        let cpu = SessionContext::new_with_config(config(partitions));
        register_tables(&cpu, partitions);
        let resources = SharedResources::default();
        let magic = adapter(&executor, &resources, partitions, joins, true);
        let plain = adapter(&executor, &resources, partitions, joins, false);
        for (rows, sql) in READ_ONCE {
            for _ in 0..3 {
                assert_eq!(
                    run(&magic, sql).await.1,
                    [*rows],
                    "{partitions} {joins:?} {sql}"
                );
            }
        }
        for (sql, filtered) in QUERIES {
            let (_, expected) = run(&cpu, sql).await;
            let (plain_plan, before) = run(&plain, sql).await;
            let (plan, got) = run(&magic, sql).await;
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            let plain_shown = displayable(plain_plan.as_ref()).indent(true).to_string();
            let context = format!("{partitions} {joins:?} {sql}\n{shown}");
            assert!(!expected.is_empty(), "{context}");
            assert_eq!(got, expected, "{context}");
            assert_eq!(before, expected, "{context}");
            let semis = |s: &str| s.matches("RightSemi").count();
            if *filtered {
                assert!(
                    semis(&shown) > semis(&plain_shown),
                    "{context}\n{plain_shown}"
                );
            } else {
                assert_eq!(semis(&shown), semis(&plain_shown), "{context}");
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

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn magic_sets_cpu() {
    semantics(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn magic_sets_metal() {
    semantics(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
