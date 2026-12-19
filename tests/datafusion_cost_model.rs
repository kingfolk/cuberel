//! Phases 3 and 4 of `docs/roadmap-2026-12.md`: GROUP BY regions, hash
//! joins (inner, and semi and anti without a join filter) and global
//! aggregates over a streamed input placed by estimated cost, with the
//! estimates in the plan and the placement report, and results unchanged
//! either way.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CostModel, GroupPoint, Linear, Placement, SharedResources, Sides,
        placement_report, register,
    },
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

const FACT_ROWS: i64 = 40_000;
const DIM_ROWS: i64 = 1_000;

/// A fact table with keys of every dimension row, and a dimension table
/// whose `x < 10` keeps a tenth of its rows.
fn register_tables(ctx: &SessionContext, partitions: usize) {
    let f = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..FACT_ROWS).map(|i| i * 7 % DIM_ROWS),
            )),
            Arc::new(Int64Array::from_iter_values((0..FACT_ROWS).map(|i| i % 97))),
        ],
    )
    .unwrap();
    let d = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("w", DataType::Int64, false),
            Field::new("x", DataType::Int32, false),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..DIM_ROWS)),
            Arc::new(Int64Array::from_iter_values((0..DIM_ROWS).map(|i| i * 3))),
            Arc::new(Int32Array::from_iter_values(
                (0..DIM_ROWS as i32).map(|i| i % 100),
            )),
        ],
    )
    .unwrap();
    for (name, batch) in [("f", f), ("d", d)] {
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

/// Every operator costs `device_ms` on the device and `cpu_ms` on CPU.
fn flat(device_ms: f64, cpu_ms: f64) -> CostModel {
    let sides = Sides {
        device: Linear {
            fixed_ms: device_ms,
            per_million: [0.0; 3],
        },
        cpu: Linear {
            fixed_ms: cpu_ms,
            per_million: [0.0; 3],
        },
    };
    CostModel {
        group: vec![GroupPoint { groups: 1, sides }],
        collect_left_join: sides,
        partitioned_join: sides,
        collect_left_semi_join: sides,
        partitioned_semi_join: sides,
        streamed_global: sides,
        device_margin: 1.0,
        partitions: 1,
    }
}

fn options(executor: &Executor, model: CostModel) -> AdapterOptions {
    AdapterOptions::throughput_with_resources(executor.clone(), SharedResources::default())
        .with_join_placement(Placement::Device)
        .with_group_aggregate_placement(Placement::Device)
        .with_magic_sets(false)
        // Collected builds would undo the partitioned layout under test.
        .with_collected_builds(0)
        // Above every table here: only the model places what it covers.
        .with_min_device_rows(1 << 20)
        .with_cost_model(Some(model))
}

const JOIN: &str = "SELECT f.v, d.w FROM f JOIN d ON f.k = d.k WHERE d.x < 10";
const GROUP: &str = "SELECT k, sum(v), count(*) FROM f GROUP BY k";
const SEMI: &str = "SELECT f.v FROM f WHERE EXISTS (SELECT 1 FROM d WHERE d.k = f.k AND d.x < 10)";
const ANTI: &str =
    "SELECT f.v FROM f WHERE NOT EXISTS (SELECT 1 FROM d WHERE d.k = f.k AND d.x < 10)";
/// A global aggregate over a join's rows: streamed, not a table snapshot.
const STREAMED: &str = "SELECT sum(f.v), count(*) FROM f JOIN d ON f.k = d.k WHERE d.x < 10";
/// A global aggregate over a table snapshot, which the model does not cover:
/// the rows threshold keeps it on CPU either way.
const SNAPSHOT: &str = "SELECT sum(v), count(*) FROM f WHERE v < 50";

async fn semantics(executor: Executor) {
    for (partitions, partitioned) in [(1, false), (4, false), (4, true)] {
        let cpu = SessionContext::new_with_config(config(partitions, partitioned));
        register_tables(&cpu, partitions);
        for device in [true, false] {
            let model = if device {
                flat(1.0, 2.0)
            } else {
                flat(2.0, 1.0)
            };
            let options = options(&executor, model);
            let ctx = SessionContext::new_with_state(
                register(
                    SessionStateBuilder::new_with_default_features()
                        .with_config(config(partitions, partitioned)),
                    options.clone(),
                )
                .build(),
            );
            register_tables(&ctx, partitions);
            let (_, expected) = run(&cpu, SNAPSHOT).await;
            let (plan, got) = run(&ctx, SNAPSHOT).await;
            assert_eq!(got, expected);
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert!(!shown.contains("CubeAggregateExec"), "{shown}");
            let report = placement_report(plan.clone(), &options).unwrap();
            assert!(
                report
                    .decisions
                    .iter()
                    .all(|d| d.reason.code != "cost_model"),
                "{report:?}"
            );
            for (sql, node) in [
                (JOIN, "CubeHashJoinExec"),
                (GROUP, "CubeGroupAggregateExec"),
                (SEMI, "CubeHashJoinExec"),
                (ANTI, "CubeHashJoinExec"),
                (STREAMED, "CubeAggregateExec"),
            ] {
                let (_, expected) = run(&cpu, sql).await;
                let (plan, got) = run(&ctx, sql).await;
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                let context = format!("{partitions} {partitioned} {device} {sql}\n{shown}");
                assert!(!expected.is_empty(), "{context}");
                assert_eq!(got, expected, "{context}");
                if sql == JOIN {
                    assert_eq!(
                        shown.contains("mode=Partitioned") || shown.contains("builds=partitioned"),
                        partitioned,
                        "{context}"
                    );
                }
                assert_eq!(shown.contains(node), device, "{context}");
                assert_eq!(
                    shown.contains("cost=device 1.0 ms / cpu 2.0 ms"),
                    device,
                    "{context}"
                );
                let report = placement_report(plan.clone(), &options).unwrap();
                let kept: Vec<_> = report
                    .decisions
                    .iter()
                    .filter(|d| d.reason.code == "cost_model")
                    .collect();
                assert_eq!(kept.is_empty(), device, "{context}\n{report:?}");
                if let Some(decision) = kept.first()
                    && sql == JOIN
                {
                    // Exact here: every snapshot batch is sampled whole.
                    let detail = &decision.reason.detail;
                    for part in [
                        "\"probe_rows\":40000",
                        "\"build_rows\":100",
                        "\"output_rows\":4000",
                    ] {
                        assert!(detail.contains(part), "{detail}\n{context}");
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cost_model_cpu() {
    semantics(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cost_model_metal() {
    semantics(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap())
        .await;
}
