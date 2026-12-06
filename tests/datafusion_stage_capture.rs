#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use arrow_array::{Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    AggregateReductionMode, Executor,
    datafusion::{
        AdapterOptions, CubeAggregateExec, CubeExec, SharedResources, SnapshotMetadata,
        execution_snapshot, register,
    },
};
use datafusion::{
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{SessionConfig, SessionContext},
};
use std::{sync::Arc, time::Duration};

fn context(
    executor: Executor,
    resources: SharedResources,
    capture_limit: Option<usize>,
) -> SessionContext {
    let mut options = AdapterOptions::with_resources(executor, resources);
    if let Some(limit) = capture_limit {
        options = options.with_stage_graph_capture(limit);
    }
    let state = register(
        SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1)),
        options,
    )
    .build();
    let ctx = SessionContext::new_with_state(state);
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
    let first = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![Some(10), None]))],
    )
    .unwrap();
    let second = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![Some(30), Some(40)]))],
    )
    .unwrap();
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(schema, vec![vec![first, second]]).unwrap()),
    )
    .unwrap();
    ctx
}

fn large_aggregate_context(
    executor: Executor,
    resources: SharedResources,
    capture_limit: Option<usize>,
) -> SessionContext {
    let mut options = AdapterOptions::with_resources(executor, resources);
    if let Some(limit) = capture_limit {
        options = options.with_stage_graph_capture(limit);
    }
    let state = register(
        SessionStateBuilder::new_with_default_features().with_config(
            SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(1024),
        ),
        options,
    )
    .build();
    let ctx = SessionContext::new_with_state(state);
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
    let values = (0..513)
        .map(|row| (row % 17 != 0).then_some(row - 256))
        .collect::<Vec<_>>();
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(values))]).unwrap();
    ctx.register_table(
        "large_t",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

fn find_global(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    find_global_optional(plan).unwrap_or_else(|| {
        panic!(
            "missing CubeAggregateExec: {}",
            displayable(plan.as_ref()).indent(true)
        )
    })
}

fn find_global_optional(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.is::<CubeAggregateExec>() {
        return Some(plan.clone());
    }
    plan.children().into_iter().find_map(find_global_optional)
}

fn find_fragment(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.is::<CubeExec>() {
        return Some(plan.clone());
    }
    plan.children().into_iter().find_map(find_fragment)
}

fn execution_delta(
    a: cuberel::ExecutionStats,
    b: cuberel::ExecutionStats,
) -> cuberel::ExecutionStats {
    cuberel::ExecutionStats {
        upload_calls: a.upload_calls - b.upload_calls,
        upload_bytes: a.upload_bytes - b.upload_bytes,
        readback_calls: a.readback_calls - b.readback_calls,
        readback_bytes: a.readback_bytes - b.readback_bytes,
        kernel_launches: a.kernel_launches - b.kernel_launches,
        count_readbacks: a.count_readbacks - b.count_readbacks,
        allocation_calls: a.allocation_calls - b.allocation_calls,
        allocation_bytes: a.allocation_bytes - b.allocation_bytes,
    }
}

fn assert_profiling_off(plan: &Arc<dyn ExecutionPlan>) {
    if let Some(metrics) = plan.metrics() {
        assert!(
            metrics
                .iter()
                .all(|m| !m.value().name().starts_with("profile_"))
        );
    }
    assert!(
        displayable(plan.as_ref())
            .indent(true)
            .to_string()
            .contains("profiling=Off")
    );
}

async fn check_capture_limits(executor: Executor, mode: AggregateReductionMode) {
    let mut baseline_schema = None;
    let mut baseline_delta = None;
    let mut captures = Vec::new();
    let mut launch_deltas = Vec::new();
    let mut first_limited_graph = None;

    // None checks the public default; Some(0) checks the explicit disabled limit.
    for limit in [None, Some(0), Some(1), Some(8)] {
        let resources = SharedResources::default();
        let ctx = context(executor.clone(), resources.clone(), limit);
        let frame = ctx
            .sql("SELECT SUM(x) AS total, COUNT(*) AS n FROM t WHERE x >= 30")
            .await
            .unwrap();
        let plan = frame.create_physical_plan().await.unwrap();
        let node = find_global(&plan);
        let capture_node = node.as_ref().downcast_ref::<CubeAggregateExec>().unwrap();
        assert!(
            displayable(node.as_ref())
                .indent(true)
                .to_string()
                .contains(&format!("aggregate_reduction={mode:?}"))
        );
        let source_text = displayable(capture_node.source_plan().as_ref())
            .indent(true)
            .to_string();
        assert!(source_text.contains("AggregateExec"), "{source_text}");
        assert!(source_text.contains("FilterExec"), "{source_text}");
        assert_profiling_off(&node);

        let expected_schema = plan.schema().clone();
        let before = executor.stats();
        let result = collect(plan, ctx.task_ctx()).await.unwrap();
        let delta = execution_delta(executor.stats(), before);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].schema().as_ref(), expected_schema.as_ref());
        assert!(!result[0].column(0).is_null(0));
        assert!(!result[0].column(1).is_null(0));
        assert_eq!(result[0].column(0).data_type(), &DataType::Int64);
        assert_eq!(result[0].column(1).data_type(), &DataType::Int64);
        assert_eq!(
            result[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            70
        );
        assert_eq!(
            result[0]
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            2
        );

        if let Some(schema) = &baseline_schema {
            assert_eq!(&result[0].schema(), schema);
            assert_eq!(delta, baseline_delta.unwrap());
        } else {
            baseline_schema = Some(result[0].schema());
            baseline_delta = Some(delta);
        }
        let captured = capture_node.captured_stage_graphs();
        match limit {
            None | Some(0) => assert!(captured.is_empty(), "limit={limit:?}: {captured:?}"),
            Some(1) => {
                assert_eq!(captured.len(), 1, "{captured:?}");
                assert_eq!(captured[0].requests.len(), 1);
                assert_eq!(captured[0].requests[0].input_rows, 2);
                assert_eq!(captured[0].omitted_requests, 1);
                first_limited_graph = Some(captured[0].requests[0].graph.clone());
                captures = captured.clone();
            }
            Some(8) => {
                assert_eq!(captured.len(), 1, "{captured:?}");
                assert_eq!(captured[0].requests.len(), 2, "{captured:?}");
                assert_eq!(captured[0].omitted_requests, 0);
                assert_eq!(
                    Some(&captured[0].requests[0].graph),
                    first_limited_graph.as_ref()
                );
                assert!(
                    captured[0]
                        .requests
                        .iter()
                        .all(|request| request.input_rows == 2)
                );
                let launches: usize = captured[0]
                    .requests
                    .iter()
                    .map(|request| {
                        let graph = &request.graph;
                        for (index, stage) in graph.stages().iter().enumerate() {
                            assert!(
                                stage
                                    .dependencies
                                    .iter()
                                    .all(|&dependency| dependency < index)
                            );
                        }
                        graph.kernel_launches()
                    })
                    .sum();
                assert_eq!(launches as u64, delta.kernel_launches);
                launch_deltas.push(delta.kernel_launches);
                captures = captured;
            }
            _ => unreachable!(),
        }

        drop(result);
        let live = resources.snapshot();
        assert_eq!(live.active_requests, 0, "limit={limit:?}: {live:?}");
        assert_eq!(live.active_streams, 0, "limit={limit:?}: {live:?}");
        assert_eq!(live.host_bytes, 0, "limit={limit:?}: {live:?}");
        assert_eq!(live.device_bytes, 0, "limit={limit:?}: {live:?}");
    }
    assert_eq!(captures[0].requests.len(), 2);
    assert_eq!(launch_deltas.len(), 1);
}

async fn check_filter_project_capture(executor: Executor, mode: AggregateReductionMode) {
    let resources = SharedResources::default();
    let ctx = context(executor.clone(), resources.clone(), Some(8));
    let frame = ctx
        .sql("SELECT x AS value FROM t WHERE x >= 30")
        .await
        .unwrap();
    let plan = frame.create_physical_plan().await.unwrap();
    let node = find_fragment(&plan).expect("CubeExec for filter/project query");
    let cube = node.as_ref().downcast_ref::<CubeExec>().unwrap();
    assert!(
        displayable(node.as_ref())
            .indent(true)
            .to_string()
            .contains(&format!("aggregate_reduction={mode:?}"))
    );
    let source_text = displayable(cube.source_plan().as_ref())
        .indent(true)
        .to_string();
    assert!(source_text.contains("ProjectionExec"), "{source_text}");
    assert!(source_text.contains("FilterExec"), "{source_text}");
    assert_profiling_off(&node);

    let result = collect(plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(result.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let mut values = result
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    values.sort_unstable();
    assert_eq!(values, [30, 40]);
    let captures = cube.captured_stage_graphs();
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].requests.len(), 2);
    assert!(
        captures[0]
            .requests
            .iter()
            .all(|request| request.input_rows == 2)
    );
    drop(result);
    let live = resources.snapshot();
    assert_eq!(live.active_requests, 0, "{live:?}");
    assert_eq!(live.active_streams, 0, "{live:?}");
    assert_eq!(live.host_bytes, 0, "{live:?}");
    assert_eq!(live.device_bytes, 0, "{live:?}");
}

fn aggregate_values(batch: &RecordBatch) -> (Option<i64>, i64, i64, Option<i32>, Option<i32>) {
    assert_eq!(batch.num_rows(), 1);
    (
        batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .iter()
            .next()
            .unwrap(),
        batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        batch
            .column(3)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .iter()
            .next()
            .unwrap(),
        batch
            .column(4)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .iter()
            .next()
            .unwrap(),
    )
}

async fn check_large_multirow_aggregate_capture(executor: Executor) {
    let mut outputs = Vec::new();
    let mut deltas = Vec::new();
    let mut captured_plan = None;
    for capture_limit in [Some(0), Some(8)] {
        let resources = SharedResources::default();
        let ctx = large_aggregate_context(executor.clone(), resources.clone(), capture_limit);
        let frame = ctx
            .sql(
                "SELECT SUM(x) AS total, COUNT(*) AS row_count, COUNT(x) AS valid, MIN(x) AS lo, MAX(x) AS hi FROM large_t WHERE x >= 0",
            )
            .await
            .unwrap();
        let plan = frame.create_physical_plan().await.unwrap();
        let node = find_global(&plan);
        assert!(
            displayable(node.as_ref())
                .indent(true)
                .to_string()
                .contains("aggregate_reduction=MultiRow")
        );
        let before = executor.stats();
        let result = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let delta = execution_delta(executor.stats(), before);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].num_rows(), 1);
        outputs.push(aggregate_values(&result[0]));
        deltas.push(delta);

        let capture_node = node.as_ref().downcast_ref::<CubeAggregateExec>().unwrap();
        let captures = capture_node.captured_stage_graphs();
        match capture_limit {
            Some(0) => assert!(captures.is_empty(), "{captures:?}"),
            Some(8) => {
                assert_eq!(captures.len(), 1, "{captures:?}");
                assert_eq!(captures[0].requests.len(), 1, "{captures:?}");
                let request = &captures[0].requests[0];
                assert_eq!(request.input_rows, 513);
                assert_eq!(request.graph.kernel_launches(), 2);
                assert!(request.graph.is_fused());
                captured_plan = Some(plan.clone());
            }
            _ => unreachable!(),
        }

        drop(result);
        let live = resources.snapshot();
        assert_eq!(live.active_requests, 0, "{live:?}");
        assert_eq!(live.active_streams, 0, "{live:?}");
        assert_eq!(live.host_bytes, 0, "{live:?}");
        assert_eq!(live.device_bytes, 0, "{live:?}");
    }
    assert_eq!(deltas[0], deltas[1]);
    assert_eq!(outputs[0], outputs[1]);

    let expected = (0..513)
        .filter_map(|row| (row % 17 != 0).then_some(row - 256))
        .filter(|&value| value >= 0)
        .collect::<Vec<_>>();
    let expected_sum = expected.iter().map(|&value| i64::from(value)).sum::<i64>();
    assert_eq!(
        outputs[0],
        (
            Some(expected_sum),
            expected.len() as i64,
            expected.len() as i64,
            expected.iter().copied().min(),
            expected.iter().copied().max(),
        )
    );

    let plan = captured_plan.expect("capture-enabled plan");
    let before_export = executor.stats();
    let snapshot = execution_snapshot(
        &plan,
        SnapshotMetadata {
            backend: "test-device",
            sql: "SELECT SUM/COUNT/MIN/MAX FROM large_t WHERE x >= 0",
            logical_plan: "filtered global aggregate",
            original_plan: "captured DataFusion physical plan",
            result: "success",
            query_wall: Duration::ZERO,
        },
    )
    .unwrap();
    assert!(!snapshot.json().is_empty());
    assert_eq!(before_export, executor.stats());
}

async fn exercise(executor: Executor) {
    for mode in [
        AggregateReductionMode::Pairwise,
        AggregateReductionMode::MultiRow,
    ] {
        let executor = executor.clone().with_aggregate_reduction_mode(mode);
        // Each check creates its own baselines so the mode deltas remain independent.
        check_capture_limits(executor.clone(), mode).await;
        check_filter_project_capture(executor.clone(), mode).await;
    }
    check_large_multirow_aggregate_capture(
        executor.with_aggregate_reduction_mode(AggregateReductionMode::MultiRow),
    )
    .await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_stage_graph_capture_is_bounded_and_observational() {
    exercise(Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap()).await;
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_stage_graph_capture_is_bounded_and_observational() {
    exercise(
        Executor::with_cube_size(
            cubecl::Device::metal(Default::default()).unwrap().client(),
            64,
        )
        .unwrap(),
    )
    .await;
}
