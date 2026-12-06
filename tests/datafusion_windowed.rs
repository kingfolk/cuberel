#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use arrow_array::{Array, Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    AggregateReductionMode, Executor, InputUploadMode, InputValidityMode, ResourceBudget,
    datafusion::{AdapterOptions, AggregateCompletionMode, SharedResources, register},
};
use datafusion::{
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect},
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]))
}

fn batch(values: Vec<Option<i32>>) -> RecordBatch {
    RecordBatch::try_new(schema(), vec![Arc::new(Int32Array::from(values))]).unwrap()
}

fn render(batches: &[RecordBatch]) -> (Arc<Schema>, Vec<Vec<String>>) {
    let schema = batches[0].schema();
    let rows = batches
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(move |row| {
                batch
                    .columns()
                    .iter()
                    .map(|column| {
                        if column.is_null(row) {
                            "NULL".to_owned()
                        } else {
                            datafusion::arrow::util::display::array_value_to_string(
                                column.as_ref(),
                                row,
                            )
                            .unwrap()
                        }
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    (schema, rows)
}

async fn source(
    parts: Vec<Vec<RecordBatch>>,
    sql: &str,
    partitions: usize,
) -> (SessionContext, Arc<dyn ExecutionPlan>) {
    let ctx = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(partitions)
            .with_batch_size(1024),
    );
    ctx.register_table("t", Arc::new(MemTable::try_new(schema(), parts).unwrap()))
        .unwrap();
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    (ctx, plan)
}

fn optimize(
    plan: Arc<dyn ExecutionPlan>,
    executor: Executor,
    mode: AggregateCompletionMode,
) -> Arc<dyn ExecutionPlan> {
    let state = register(
        SessionStateBuilder::new_with_default_features(),
        AdapterOptions::with_executor(executor).with_aggregate_completion_mode(mode),
    )
    .build();
    let rule = state
        .physical_optimizers()
        .iter()
        .find(|rule| rule.name() == "cuberel")
        .unwrap();
    let plan = rule.optimize(plan, state.config_options()).unwrap();
    state
        .physical_optimizers()
        .last()
        .unwrap()
        .optimize(plan, state.config_options())
        .unwrap()
}

async fn compare_modes(
    executor: &Executor,
    parts: Vec<Vec<RecordBatch>>,
    sql: &str,
    partitions: usize,
    expected: Vec<String>,
) {
    let (ctx, plan) = source(parts, sql, partitions).await;
    let cpu = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    let cpu_rendered = render(&cpu);
    assert_eq!(
        cpu_rendered.1,
        vec![expected.clone()],
        "independent SQL row oracle"
    );
    let per_batch = optimize(
        plan.clone(),
        executor.clone(),
        AggregateCompletionMode::PerBatch,
    );
    let windowed = optimize(plan, executor.clone(), AggregateCompletionMode::Windowed);
    let p = render(&collect(per_batch, ctx.task_ctx()).await.unwrap());
    let w = render(&collect(windowed, ctx.task_ctx()).await.unwrap());
    assert_eq!(p, w);
    assert_eq!(p.0, cpu_rendered.0);
    assert_eq!(p.1, vec![expected]);
}

async fn semantics(executor: Executor) {
    let executor = executor
        .with_aggregate_readback_mode(cuberel::AggregateReadbackMode::Batched)
        .with_input_upload_mode(InputUploadMode::Batched)
        .with_input_validity_mode(InputValidityMode::Compact);
    let cases = [
        vec![
            Some(i32::MIN),
            None,
            Some(-3),
            Some(0),
            Some(9),
            Some(i32::MAX),
        ],
        vec![None, None],
        vec![],
        vec![Some(1), Some(2), Some(3)],
    ];
    for rows in cases {
        let n = rows.len();
        let b = batch(rows.clone());
        let split = n / 2;
        let parts = vec![vec![
            b.slice(0, split),
            batch(vec![]),
            b.slice(split, n - split),
        ]];
        for (suffix, predicate) in [
            ("", Box::new(|_: i32| true) as Box<dyn Fn(i32) -> bool>),
            (" WHERE x > CAST(0 AS INT)", Box::new(|x: i32| x > 0)),
            (
                " WHERE x > CAST(2147483647 AS INT)",
                Box::new(|_: i32| false),
            ),
        ] {
            let selected: Vec<i32> = rows
                .iter()
                .flatten()
                .copied()
                .filter(|x| predicate(*x))
                .collect();
            let count_rows = if suffix.is_empty() {
                rows.len()
            } else {
                selected.len()
            };
            let sum: i64 = selected.iter().map(|x| i64::from(*x)).sum();
            let min = selected
                .iter()
                .min()
                .map_or("NULL".to_string(), ToString::to_string);
            let max = selected
                .iter()
                .max()
                .map_or("NULL".to_string(), ToString::to_string);
            let sum = if selected.is_empty() {
                "NULL".to_string()
            } else {
                sum.to_string()
            };
            let expected = vec![
                count_rows.to_string(),
                selected.len().to_string(),
                min,
                max,
                sum,
            ];
            for partitions in [1, 2] {
                compare_modes(
                    &executor,
                    parts.clone(),
                    &format!("SELECT count(*), count(x), min(x), max(x), sum(x) FROM t{suffix}"),
                    partitions,
                    expected.clone(),
                )
                .await;
            }
        }
    }
    // A real source partition with no batches exercises global empty identity.
    compare_modes(
        &executor,
        vec![vec![]],
        "SELECT count(*), count(x), min(x), max(x), sum(x) FROM t",
        1,
        vec![
            "0".into(),
            "0".into(),
            "NULL".into(),
            "NULL".into(),
            "NULL".into(),
        ],
    )
    .await;
    let pairwise = executor
        .clone()
        .with_aggregate_reduction_mode(AggregateReductionMode::Pairwise);
    let multirow = executor
        .clone()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    let parts = vec![vec![
        batch((0..65).map(Some).collect()),
        batch((65..130).map(Some).collect()),
        batch(vec![]),
    ]];
    for reduction in [&pairwise, &multirow] {
        compare_modes(
            reduction,
            parts.clone(),
            "SELECT count(*), count(x), min(x), max(x), sum(x) FROM t WHERE x >= CAST(0 AS INT)",
            1,
            vec![
                "130".into(),
                "130".into(),
                "0".into(),
                "129".into(),
                "8385".into(),
            ],
        )
        .await;
    }
}

async fn physical_window(executor: Executor) {
    use cuberel::AggregateReadbackMode;
    let executor = executor
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow)
        .with_input_upload_mode(InputUploadMode::Batched)
        .with_input_validity_mode(InputValidityMode::Compact)
        .with_aggregate_readback_mode(AggregateReadbackMode::Batched);
    let parts = vec![vec![
        batch((0..513).map(Some).collect()),
        batch((513..1026).map(Some).collect()),
        batch(vec![]),
    ]];
    let sql = "SELECT count(*), count(x), min(x), max(x), sum(x) FROM t WHERE x >= CAST(0 AS INT)";
    let (ctx, plan) = source(parts.clone(), sql, 1).await;
    let baseline_resources = SharedResources::default();
    let (baseline_ctx, baseline_plan) = source(parts, sql, 1).await;
    let baseline_options =
        AdapterOptions::with_resources(executor.clone(), baseline_resources.clone())
            .with_aggregate_completion_mode(AggregateCompletionMode::PerBatch);
    let baseline_state = register(
        SessionStateBuilder::new_with_default_features(),
        baseline_options,
    )
    .build();
    let baseline_rule = baseline_state
        .physical_optimizers()
        .iter()
        .find(|rule| rule.name() == "cuberel")
        .unwrap();
    let baseline_plan = baseline_rule
        .optimize(baseline_plan, baseline_state.config_options())
        .unwrap();
    let baseline_before = executor.stats();
    let baseline_output = collect(baseline_plan, baseline_ctx.task_ctx())
        .await
        .unwrap();
    let baseline_after = executor.stats();
    assert_eq!(
        baseline_after.kernel_launches - baseline_before.kernel_launches,
        4
    );
    assert_eq!(
        baseline_after.readback_calls - baseline_before.readback_calls,
        6
    );
    assert_eq!(
        baseline_after.readback_bytes - baseline_before.readback_bytes,
        72
    );
    assert_eq!(
        baseline_after.upload_calls - baseline_before.upload_calls,
        2
    );
    let baseline_peak_device = baseline_resources.snapshot().peak_device_bytes;
    assert_eq!(baseline_resources.snapshot().peak_requests, 1);
    drop(baseline_output);

    let resources = SharedResources::default();
    let options = AdapterOptions::with_resources(executor.clone(), resources.clone())
        .with_aggregate_completion_mode(AggregateCompletionMode::Windowed);
    let state = register(SessionStateBuilder::new_with_default_features(), options).build();
    let rule = state
        .physical_optimizers()
        .iter()
        .find(|rule| rule.name() == "cuberel")
        .unwrap();
    let device = rule.optimize(plan, state.config_options()).unwrap();
    let before = executor.stats();
    let output = collect(device, ctx.task_ctx()).await.unwrap();
    let after = executor.stats();
    assert_eq!(
        render(&output).1,
        vec![vec!["1026", "1026", "0", "1025", "525825"]]
    );
    assert_eq!(after.kernel_launches - before.kernel_launches, 4);
    assert_eq!(after.readback_calls - before.readback_calls, 1);
    assert_eq!(after.readback_bytes - before.readback_bytes, 72);
    assert_eq!(after.upload_calls - before.upload_calls, 2);
    assert_eq!(
        after.allocation_calls - before.allocation_calls,
        baseline_after.allocation_calls - baseline_before.allocation_calls
    );
    assert_eq!(
        after.allocation_bytes - before.allocation_bytes,
        baseline_after.allocation_bytes - baseline_before.allocation_bytes
    );
    let snapshot = resources.snapshot();
    assert_eq!(snapshot.peak_requests, 2);
    assert_eq!(snapshot.peak_device_bytes, baseline_peak_device * 2);
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.device_bytes, 0);
    drop(output);
    assert_eq!(resources.snapshot().host_bytes, 0);
}

async fn budgets_and_errors(base: Executor) {
    let parts = vec![vec![
        batch(vec![Some(i32::MAX)]),
        batch(vec![Some(i32::MIN)]),
    ]];
    let executor = base.clone().with_budget(ResourceBudget {
        max_device_bytes: 1,
        ..ResourceBudget::UNLIMITED
    });
    let (ctx, plan) = source(parts.clone(), "SELECT count(*), sum(x) FROM t", 1).await;
    let resources = SharedResources::default();
    let state = register(
        SessionStateBuilder::new_with_default_features(),
        AdapterOptions::with_resources(executor, resources.clone())
            .with_aggregate_completion_mode(AggregateCompletionMode::Windowed),
    )
    .build();
    let rule = state
        .physical_optimizers()
        .iter()
        .find(|rule| rule.name() == "cuberel")
        .unwrap();
    let p = rule.optimize(plan, state.config_options()).unwrap();
    assert!(
        collect(p, ctx.task_ctx())
            .await
            .unwrap_err()
            .to_string()
            .contains("budget")
    );
    assert_eq!(resources.snapshot().active_requests, 0);

    // The first batch's aggregate argument overflows; a later checked filter
    // expression would also overflow, so the original first error must win.
    let (ctx, source_plan) = source(parts.clone(), "SELECT * FROM t", 1).await;
    let filter_x = Arc::new(datafusion::physical_expr::expressions::Column::new("x", 0));
    let checked_filter_arithmetic = Arc::new(
        datafusion::physical_expr::expressions::BinaryExpr::new(
            filter_x.clone(),
            datafusion::logical_expr::Operator::Plus,
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                datafusion::common::ScalarValue::Int32(Some(-1)),
            )),
        )
        .with_fail_on_overflow(true),
    );
    let filter_predicate: Arc<dyn datafusion::physical_expr::PhysicalExpr> =
        Arc::new(datafusion::physical_expr::expressions::BinaryExpr::new(
            checked_filter_arithmetic,
            datafusion::logical_expr::Operator::Gt,
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                datafusion::common::ScalarValue::Int32(Some(0)),
            )),
        ));
    let filtered_input: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::filter::FilterExec::try_new(
            filter_predicate,
            source_plan.clone(),
        )
        .unwrap(),
    );
    let checked: Arc<dyn datafusion::physical_expr::PhysicalExpr> = Arc::new(
        datafusion::physical_expr::expressions::BinaryExpr::new(
            filter_x,
            datafusion::logical_expr::Operator::Plus,
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                datafusion::common::ScalarValue::Int32(Some(1)),
            )),
        )
        .with_fail_on_overflow(true),
    );
    let agg = datafusion::physical_expr::aggregate::AggregateExprBuilder::new(
        datafusion::functions_aggregate::min_max::min_udaf(),
        vec![checked],
    )
    .schema(filtered_input.schema())
    .alias("checked_min")
    .build()
    .unwrap();
    let failed: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::aggregates::AggregateExec::try_new(
            datafusion::physical_plan::aggregates::AggregateMode::Single,
            datafusion::physical_plan::aggregates::PhysicalGroupBy::new_single(vec![]),
            vec![Arc::new(agg)],
            vec![None],
            filtered_input.clone(),
            filtered_input.schema(),
        )
        .unwrap(),
    );
    let state = register(
        SessionStateBuilder::new_with_default_features(),
        AdapterOptions::with_resources(base.clone(), resources.clone())
            .with_aggregate_completion_mode(AggregateCompletionMode::Windowed),
    )
    .build();
    let rule = state
        .physical_optimizers()
        .iter()
        .find(|rule| rule.name() == "cuberel")
        .unwrap();
    cuberel::datafusion::inspect_global_aggregate(failed.clone()).unwrap();
    let failed = rule.optimize(failed, state.config_options()).unwrap();
    assert!(
        failed.is::<cuberel::datafusion::CubeAggregateExec>(),
        "{}",
        datafusion::physical_plan::displayable(failed.as_ref()).indent(true)
    );
    let mut stream = failed.execute(0, ctx.task_ctx()).unwrap();
    let error = futures::TryStreamExt::try_next(&mut stream)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("overflow") && error.contains("batch=0"),
        "{error}"
    );
    assert!(
        futures::TryStreamExt::try_next(&mut stream)
            .await
            .unwrap()
            .is_none()
    );
    drop(stream);
    let snapshot = resources.snapshot();
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.active_streams, 0);
    let (healthy_ctx, healthy_plan) =
        source(parts, "SELECT count(*), min(x), max(x) FROM t", 1).await;
    let healthy = rule.optimize(healthy_plan, state.config_options()).unwrap();
    assert_eq!(
        render(&collect(healthy, healthy_ctx.task_ctx()).await.unwrap()).1,
        vec![vec![
            "2".to_string(),
            i32::MIN.to_string(),
            i32::MAX.to_string()
        ]]
    );
    assert_eq!(resources.snapshot().active_requests, 0);
    assert_eq!(resources.snapshot().active_streams, 0);
}

#[cfg(feature = "cpu")]
fn cpu() -> Executor {
    Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap()
}
#[cfg(feature = "metal")]
fn metal() -> Executor {
    Executor::with_cube_size(
        cubecl::Device::metal(Default::default()).unwrap().client(),
        64,
    )
    .unwrap()
}
#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_window_semantics() {
    semantics(cpu()).await;
}
#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_window_semantics() {
    semantics(metal()).await;
}
#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_window_physical_work() {
    physical_window(cpu()).await;
}
#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_window_physical_work() {
    physical_window(metal()).await;
}
#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_window_budgets_and_error_precedence() {
    budgets_and_errors(cpu()).await;
    shared_caps(cpu()).await;
}
#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_window_budgets_and_error_precedence() {
    budgets_and_errors(metal()).await;
    shared_caps(metal()).await;
}

async fn shared_caps(executor: Executor) {
    use cuberel::datafusion::SharedLimits;
    for (limits, label) in [
        (
            SharedLimits {
                max_requests: 1,
                ..SharedLimits::default()
            },
            "requests",
        ),
        (
            SharedLimits {
                max_host_bytes: 15000,
                ..SharedLimits::default()
            },
            "host_bytes",
        ),
        (
            SharedLimits {
                max_device_bytes: 1,
                ..SharedLimits::default()
            },
            "device_bytes",
        ),
    ] {
        let (ctx, plan) = source(
            vec![vec![batch(vec![Some(1)]), batch(vec![Some(2)])]],
            "SELECT count(*),sum(x) FROM t",
            1,
        )
        .await;
        let resources = SharedResources::new(limits);
        let state = register(
            SessionStateBuilder::new_with_default_features(),
            AdapterOptions::with_resources(executor.clone(), resources.clone())
                .with_aggregate_completion_mode(AggregateCompletionMode::Windowed),
        )
        .build();
        let rule = state
            .physical_optimizers()
            .iter()
            .find(|r| r.name() == "cuberel")
            .unwrap();
        let p = rule.optimize(plan, state.config_options()).unwrap();
        let error = collect(p, ctx.task_ctx()).await.unwrap_err().to_string();
        assert!(error.contains(label), "{label}: {error}");
        let snapshot = resources.snapshot();
        assert_eq!(snapshot.active_requests, 0);
        assert_eq!(snapshot.active_streams, 0);
        assert_eq!(snapshot.host_bytes, 0);
        assert_eq!(snapshot.device_bytes, 0);
        assert!(snapshot.peak_device_bytes <= limits.max_device_bytes);
        assert!(snapshot.peak_host_bytes <= limits.max_host_bytes);
        assert!(snapshot.peak_requests <= limits.max_requests);
        assert!(!snapshot.poisoned);
    }
}

async fn diagnostics(executor: Executor) {
    use cuberel::{AggregateReadbackMode, ExecutionStats, datafusion::CubeAggregateExec};
    let executor = executor
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow)
        .with_aggregate_readback_mode(AggregateReadbackMode::Batched)
        .with_input_upload_mode(InputUploadMode::Batched)
        .with_input_validity_mode(InputValidityMode::Compact);
    fn delta(a: ExecutionStats, b: ExecutionStats) -> [u64; 8] {
        [
            b.upload_calls - a.upload_calls,
            b.upload_bytes - a.upload_bytes,
            b.readback_calls - a.readback_calls,
            b.readback_bytes - a.readback_bytes,
            b.allocation_calls - a.allocation_calls,
            b.allocation_bytes - a.allocation_bytes,
            b.kernel_launches - a.kernel_launches,
            b.count_readbacks - a.count_readbacks,
        ]
    }
    let mut reference = None;
    for enabled in [false, true] {
        let trace = cuberel::trace::QueryTrace::new(512);
        let root = trace.context().span("window diagnostics query");
        let resources = SharedResources::default();
        let mut options = AdapterOptions::with_resources(executor.clone(), resources.clone())
            .with_aggregate_completion_mode(AggregateCompletionMode::Windowed);
        if enabled {
            options = options
                .with_stage_graph_capture(2)
                .with_trace_context(root.context());
        }
        let (ctx, source) = source(
            vec![vec![
                batch((0..513).map(Some).collect()),
                batch((513..1026).map(Some).collect()),
                batch(vec![]),
            ]],
            "SELECT count(*), count(x), min(x), max(x), sum(x) FROM t WHERE x >= CAST(0 AS INT)",
            1,
        )
        .await;
        let state = register(SessionStateBuilder::new_with_default_features(), options).build();
        let rule = state
            .physical_optimizers()
            .iter()
            .find(|r| r.name() == "cuberel")
            .unwrap();
        let plan = rule.optimize(source, state.config_options()).unwrap();
        fn find_global(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
            if plan.is::<CubeAggregateExec>() {
                return Some(plan.clone());
            }
            plan.children().into_iter().find_map(find_global)
        }
        let global = find_global(&plan).expect("actual global placement");
        let aggregate = global.downcast_ref::<CubeAggregateExec>().unwrap();
        let before = executor.stats();
        let output = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let actual = (render(&output), delta(before, executor.stats()));
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        } else {
            reference = Some(actual);
        }
        if enabled {
            let captures = aggregate.captured_stage_graphs();
            assert_eq!(captures.len(), 1);
            assert_eq!(captures[0].requests.len(), 2);
            assert_eq!(captures[0].omitted_requests, 1);
            assert!(
                captures[0]
                    .requests
                    .iter()
                    .all(|r| r.input_rows == 513 && r.graph.is_fused())
            );
        } else {
            assert!(aggregate.captured_stage_graphs().is_empty());
        }
        drop(output);
        drop(global);
        drop(plan);
        drop(state);
        drop(root);
        trace.seal();
        let snapshot = trace.snapshot();
        assert_eq!(snapshot["open_spans"], 0);
        assert_eq!(snapshot["containment_violations"], 0);
        assert_eq!(snapshot["dropped"], 0);
        if enabled {
            let spans = snapshot["spans"].as_array().unwrap();
            assert!(spans.len() > 5);
            let prepare = spans
                .iter()
                .find(|s| s["name"] == "窗口批次准备")
                .expect("window preparation source");
            assert_eq!(prepare["source"]["file"], "src/datafusion/global/window.rs");
            assert!(
                prepare["source"]["function"]
                    .as_str()
                    .unwrap()
                    .contains("submit_window_batch")
            );
            assert!(prepare["source"]["line"].as_u64().unwrap() > 0);
            let merge = spans
                .iter()
                .find(|s| s["name"] == "主机窗口全局聚合合并")
                .expect("window merge source");
            assert_eq!(
                merge["source"]["operation"],
                "cuberel::datafusion::global::merge"
            );
        }
        assert_eq!(resources.snapshot().active_requests, 0);
        assert_eq!(resources.snapshot().host_bytes, 0);
        assert_eq!(resources.snapshot().device_bytes, 0);
    }
}
#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_window_capture_and_trace_are_observational() {
    diagnostics(cpu()).await;
}
#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_window_capture_and_trace_are_observational() {
    diagnostics(metal()).await;
}
