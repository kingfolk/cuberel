//! Phases 3 and 4 of `docs/experiments/roadmap-2026-12.md`: GROUP BY regions, hash
//! joins (inner, and most semi and anti joins) and global aggregates placed
//! by estimated cost, with the estimates in the plan and the placement report, and results unchanged
//! either way.
#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    Executor,
    datafusion::{
        AdapterOptions, CostModel, GroupPoint, Linear, Placement, ScanSides, SharedResources,
        Sides, placement_report, register,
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
    let scan = ScanSides {
        device: sides.device,
        resident: sides.device,
        cpu: sides.cpu,
    };
    CostModel {
        group: vec![GroupPoint {
            groups: 1,
            sides: scan,
        }],
        collect_left_join: sides,
        partitioned_join: sides,
        collect_left_semi_join: sides,
        partitioned_semi_join: sides,
        streamed_global: sides,
        snapshot_global: scan,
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
const FILTERED_SEMI: &str = "SELECT f.v FROM f \
     WHERE EXISTS (SELECT 1 FROM d WHERE d.k = f.k AND d.x < 10 AND d.w > f.v)";
const FILTERED_ANTI: &str = "SELECT f.v FROM f \
     WHERE NOT EXISTS (SELECT 1 FROM d WHERE d.k = f.k AND d.x < 10 AND d.w > f.v)";
/// A global aggregate over a join's rows: streamed, not a table snapshot.
const STREAMED: &str = "SELECT sum(f.v), count(*) FROM f JOIN d ON f.k = d.k WHERE d.x < 10";
/// A global aggregate over a table snapshot.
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
            for (sql, node) in [
                (JOIN, "CubeHashJoinExec"),
                (GROUP, "CubeGroupAggregateExec"),
                (SEMI, "CubeHashJoinExec"),
                (ANTI, "CubeHashJoinExec"),
                (STREAMED, "CubeAggregateExec"),
                (SNAPSHOT, "CubeAggregateExec"),
                (FILTERED_SEMI, "CubeHashJoinExec"),
                (FILTERED_ANTI, "CubeHashJoinExec"),
            ] {
                // A `Partitioned` semi or anti join with a join filter keeps
                // the thresholds.
                if partitioned && [FILTERED_SEMI, FILTERED_ANTI].contains(&sql) {
                    continue;
                }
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

/// Uploading loses to the CPU and finding the input resident wins: only an
/// input cache that can hold enough of a table snapshot places an aggregate
/// on the device, and one over a join's rows never goes there.
async fn residency(executor: Executor) {
    use cuberel::datafusion::InputCache;
    let mut model = flat(3.0, 2.0);
    let resident = Linear {
        fixed_ms: 1.0,
        per_million: [0.0; 3],
    };
    model.group[0].sides.resident = resident;
    model.snapshot_global.resident = resident;
    let cpu = SessionContext::new_with_config(config(4, false));
    register_tables(&cpu, 4);
    for (cache, device) in [
        (None, false),
        // `f` as read takes at least 40000 * 8 bytes.
        (Some(1 << 10), false),
        (Some(64 << 20), true),
    ] {
        let mut options = options(&executor, model.clone());
        if let Some(bytes) = cache {
            options = options.with_input_cache(InputCache::new(bytes));
        }
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config(4, false)),
                options.clone(),
            )
            .build(),
        );
        register_tables(&ctx, 4);
        for (sql, node, device) in [
            (GROUP, "CubeGroupAggregateExec", device),
            (SNAPSHOT, "CubeAggregateExec", device),
            (STREAMED, "CubeAggregateExec", false),
        ] {
            let (_, expected) = run(&cpu, sql).await;
            // The second run finds what the cache kept.
            for _ in 0..2 {
                let (plan, got) = run(&ctx, sql).await;
                assert_eq!(got, expected, "{cache:?} {sql}");
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                assert_eq!(shown.contains(node), device, "{cache:?} {sql}\n{shown}");
                let report = placement_report(plan, &options).unwrap();
                let kept = report
                    .decisions
                    .iter()
                    .any(|d| d.reason.code == "cost_model" && d.node.contains("Aggregate"));
                assert_eq!(kept, !device, "{cache:?} {sql}\n{report:?}");
            }
        }
    }
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cost_model_cpu() {
    let executor = Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    semantics(executor.clone()).await;
    residency(executor).await;
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cost_model_metal() {
    let device = cubecl::Device::metal(Default::default()).unwrap();
    let executor = Executor::new(device.client()).unwrap();
    semantics(executor.clone()).await;
    residency(executor).await;
}
