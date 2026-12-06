#![cfg(all(feature = "datafusion", any(feature = "cpu", feature = "metal")))]

use arrow_array::{Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use cuberel::{
    AggregateReductionMode, Executor,
    datafusion::{AdapterOptions, SharedResources, register},
    trace::QueryTrace,
};
use datafusion::{
    common::ScalarValue,
    datasource::MemTable,
    execution::session_state::SessionStateBuilder,
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, Literal},
    },
    physical_plan::{ExecutionPlan, collect, projection::ProjectionExec},
    prelude::{SessionConfig, SessionContext},
};
use std::{collections::BTreeSet, sync::Arc};

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]))
}

fn batch(schema: &Arc<Schema>, values: impl IntoIterator<Item = Option<i32>>) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(
            values.into_iter().collect::<Vec<_>>(),
        ))],
    )
    .unwrap()
}

fn session(
    executor: Executor,
    resources: SharedResources,
    trace: Option<cuberel::trace::TraceContext>,
    partitions: Vec<Vec<RecordBatch>>,
    target_partitions: usize,
) -> SessionContext {
    let mut options = AdapterOptions::with_resources(executor, resources);
    if let Some(trace) = trace {
        options = options.with_trace_context(trace);
    }
    let state = register(
        SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(target_partitions)),
        options,
    )
    .build();
    let ctx = SessionContext::new_with_state(state);
    let schema = schema();
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(schema, partitions).unwrap()),
    )
    .unwrap();
    ctx
}

fn large_aggregate_session(
    executor: Executor,
    resources: SharedResources,
    trace: Option<cuberel::trace::TraceContext>,
) -> SessionContext {
    let mut options = AdapterOptions::with_resources(executor, resources);
    if let Some(trace) = trace {
        options = options.with_trace_context(trace);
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
    let schema = schema();
    let values = (0..513)
        .map(|row| (row % 17 != 0).then_some(row - 256))
        .collect::<Vec<_>>();
    let input = batch(&schema, values);
    ctx.register_table(
        "large_t",
        Arc::new(MemTable::try_new(schema, vec![vec![input]]).unwrap()),
    )
    .unwrap();
    ctx
}

fn int_values(batches: &[RecordBatch]) -> Vec<i32> {
    let mut values = batches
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
    values
}

fn assert_drained(resources: &SharedResources) {
    let live = resources.snapshot();
    assert_eq!(live.active_requests, 0, "{live:?}");
    assert_eq!(live.active_streams, 0, "{live:?}");
    assert_eq!(live.host_bytes, 0, "{live:?}");
    assert_eq!(live.device_bytes, 0, "{live:?}");
}

async fn projected_query(ctx: &SessionContext) -> Vec<RecordBatch> {
    let plan = ctx
        .sql("SELECT x AS value FROM t WHERE x >= 30")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    collect(plan, ctx.task_ctx()).await.unwrap()
}

async fn unfiltered_query(ctx: &SessionContext) -> Vec<RecordBatch> {
    let plan = ctx
        .sql("SELECT x AS value FROM t")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    collect(plan, ctx.task_ctx()).await.unwrap()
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

fn spans(value: &serde_json::Value) -> &[serde_json::Value] {
    value["spans"].as_array().expect("trace spans array")
}

async fn check_observational_trace(executor: Executor) {
    let schema = schema();
    let partitions = vec![
        vec![batch(&schema, [Some(30), None])],
        vec![batch(&schema, [Some(40), Some(50)])],
    ];
    let resources = SharedResources::default();

    let off_ctx = session(
        executor.clone(),
        resources.clone(),
        None,
        partitions.clone(),
        2,
    );
    let before_off = executor.stats();
    let off_result = projected_query(&off_ctx).await;
    let off_delta = execution_delta(executor.stats(), before_off);
    assert_eq!(int_values(&off_result), [30, 40, 50]);
    drop(off_result);
    assert_drained(&resources);

    let trace = QueryTrace::new(512);
    let query = trace.context().span("query");
    let on_ctx = session(
        executor.clone(),
        resources.clone(),
        Some(query.context()),
        partitions,
        2,
    );
    let before_on = executor.stats();
    let on_result = projected_query(&on_ctx).await;
    let on_delta = execution_delta(executor.stats(), before_on);
    assert_eq!(int_values(&on_result), [30, 40, 50]);
    drop(on_result);
    assert_drained(&resources);

    // A trace is host-only instrumentation: it must preserve exactly the same
    // uploads, readbacks, allocations, and launches as an otherwise identical run.
    assert_eq!(on_delta, off_delta);
    drop(query);
    trace.seal();
    let value = trace.snapshot();
    assert_eq!(value["sealed"], true);
    assert_eq!(value["open_spans"], 0);
    assert_eq!(value["containment_violations"], 0);
    let spans = spans(&value);
    assert_eq!(spans[0]["name"], "query");

    let requests = spans
        .iter()
        .filter(|span| span["name"] == "请求（含排队）")
        .collect::<Vec<_>>();
    assert!(!requests.is_empty(), "{value}");
    let partitions = requests
        .iter()
        .map(|span| span["partition"].as_u64().expect("partition"))
        .collect::<BTreeSet<_>>();
    assert_eq!(partitions, BTreeSet::from([0, 1]), "{value}");
    for request in requests {
        assert_eq!(request["parent_id"], 0, "{request}");
        assert_eq!(request["request_id"], request["id"], "{request}");
        assert!(request["fragment"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(request["end_ns"].as_u64().is_some(), "{request}");
    }
}

async fn check_empty_and_limits(executor: Executor) {
    let resources = SharedResources::default();
    let trace = QueryTrace::new(16);
    let query = trace.context().span("empty query");
    let ctx = session(
        executor.clone(),
        resources.clone(),
        Some(query.context()),
        vec![vec![]],
        1,
    );
    let result = projected_query(&ctx).await;
    assert!(result.is_empty());
    drop(result);
    assert_drained(&resources);
    drop(query);
    trace.seal();
    let value = trace.snapshot();
    assert_eq!(value["open_spans"], 0);
    assert_eq!(value["dropped"], 0);
    assert_eq!(
        spans(&value).len(),
        1,
        "empty input starts no device request"
    );

    let zero = QueryTrace::new(0);
    drop(zero.context().span("not retained"));
    let zero_value = zero.snapshot();
    assert_eq!(zero_value["spans"].as_array().unwrap().len(), 0);
    assert_eq!(zero_value["dropped"], 1);
    assert_eq!(zero_value["open_spans"], 0);

    let limited = QueryTrace::new(1);
    let root = limited.context().span("retained root");
    let child_context = root.context();
    drop(child_context.span("omitted child"));
    drop(root);
    limited.seal();
    let limited_value = limited.snapshot();
    assert_eq!(spans(&limited_value).len(), 1);
    assert_eq!(limited_value["dropped"], 1);
    assert_eq!(limited_value["open_spans"], 0);
}

async fn check_concurrent_query_isolation(executor: Executor) {
    let schema = schema();
    let resources = SharedResources::default();
    let trace_a = QueryTrace::new(256);
    let trace_b = QueryTrace::new(256);
    let root_a = trace_a.context().span("query A");
    let root_b = trace_b.context().span("query B");
    let ctx_a = session(
        executor.clone(),
        resources.clone(),
        Some(root_a.context()),
        vec![vec![batch(&schema, [Some(11), Some(12)])]],
        1,
    );
    let ctx_b = session(
        executor,
        resources.clone(),
        Some(root_b.context()),
        vec![vec![batch(&schema, [Some(21), Some(22)])]],
        1,
    );

    // Do not use a shared executor's stats delta to attribute concurrent work.
    let (a, b) = tokio::join!(unfiltered_query(&ctx_a), unfiltered_query(&ctx_b));
    assert_eq!(int_values(&a), [11, 12]);
    assert_eq!(int_values(&b), [21, 22]);
    drop((a, b));
    assert_drained(&resources);

    drop((root_a, root_b));
    trace_a.seal();
    trace_b.seal();
    let a = trace_a.snapshot();
    let b = trace_b.snapshot();
    assert_ne!(a["query_id"], b["query_id"]);
    for (value, root_name) in [(&a, "query A"), (&b, "query B")] {
        assert_eq!(spans(value)[0]["name"], root_name);
        assert_eq!(value["open_spans"], 0);
        assert_eq!(value["containment_violations"], 0);
        assert!(spans(value).iter().any(|s| s["name"] == "请求（含排队）"));
    }
    assert!(!spans(&a).iter().any(|s| s["name"] == "query B"));
    assert!(!spans(&b).iter().any(|s| s["name"] == "query A"));
}

async fn check_error_endpoints(executor: Executor) {
    let schema = schema();
    let resources = SharedResources::default();
    let trace = QueryTrace::new(256);
    let root = trace.context().span("overflow query");
    let ctx = session(
        executor,
        resources.clone(),
        Some(root.context()),
        vec![vec![batch(&schema, [Some(i32::MAX)])]],
        1,
    );
    let source = ctx
        .sql("SELECT * FROM t")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let checked: Arc<dyn PhysicalExpr> = Arc::new(
        BinaryExpr::new(
            Arc::new(Column::new("x", 0)),
            Operator::Plus,
            Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
        )
        .with_fail_on_overflow(true),
    );
    let original: Arc<dyn ExecutionPlan> =
        Arc::new(ProjectionExec::try_new(vec![(checked, "value".into())], source).unwrap());
    let state = ctx.state();
    let rule = state
        .physical_optimizers()
        .iter()
        .find(|rule| rule.name() == "cuberel")
        .unwrap();
    let failing = rule.optimize(original, state.config_options()).unwrap();
    let error = collect(failing, ctx.task_ctx()).await.unwrap_err();
    assert!(
        format!("{error}").to_lowercase().contains("overflow"),
        "{error}"
    );
    assert_drained(&resources);
    drop(root);
    trace.seal();
    let value = trace.snapshot();
    assert_eq!(value["open_spans"], 0);
    assert_eq!(value["containment_violations"], 0);
    let spans = spans(&value);
    for expected in ["请求（含排队）", "上传与提交（host）", "错误路径排空"] {
        assert!(
            spans.iter().any(|span| span["name"] == expected),
            "missing {expected}: {value}"
        );
    }
    for span in spans {
        let start = span["start_ns"].as_u64().expect("actual start timestamp");
        let end = span["end_ns"].as_u64().expect("actual end timestamp");
        assert!(end >= start, "{span}");
    }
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

async fn check_large_aggregate_trace(executor: Executor) {
    let executor = executor.with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    let resources = SharedResources::default();
    let mut outputs = Vec::new();
    let mut deltas = Vec::new();

    for enable_trace in [false, true] {
        let trace = enable_trace.then(|| QueryTrace::new(512));
        let root = trace
            .as_ref()
            .map(|trace| trace.context().span("aggregate query"));
        let ctx = large_aggregate_session(
            executor.clone(),
            resources.clone(),
            root.as_ref().map(|root| root.context()),
        );
        let plan = ctx
            .sql(
                "SELECT SUM(x) AS total, COUNT(*) AS row_count, COUNT(x) AS valid, MIN(x) AS lo, MAX(x) AS hi FROM large_t WHERE x >= 0",
            )
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let before = executor.stats();
        let result = collect(plan, ctx.task_ctx()).await.unwrap();
        deltas.push(execution_delta(executor.stats(), before));
        assert_eq!(result.len(), 1);
        outputs.push(aggregate_values(&result[0]));
        drop(result);
        assert_drained(&resources);

        if let (Some(trace), Some(root)) = (trace, root) {
            drop(root);
            trace.seal();
            let snapshot = trace.snapshot();
            assert_eq!(snapshot["sealed"], true);
            assert_eq!(snapshot["open_spans"], 0);
            assert_eq!(snapshot["containment_violations"], 0);
            assert!(spans(&snapshot).len() <= 512, "{snapshot}");
            assert_eq!(spans(&snapshot)[0]["name"], "aggregate query");
            assert!(
                spans(&snapshot)
                    .iter()
                    .any(|span| span["name"] == "请求（含排队）"),
                "{snapshot}"
            );
        }
    }

    assert_eq!(deltas[0], deltas[1]);
    assert_eq!(deltas[1].kernel_launches, 2);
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
}

async fn exercise(executor: Executor) {
    for mode in [
        AggregateReductionMode::Pairwise,
        AggregateReductionMode::MultiRow,
    ] {
        let executor = executor.clone().with_aggregate_reduction_mode(mode);
        // Each check owns its baselines so assertions do not mix mode deltas.
        check_observational_trace(executor.clone()).await;
        check_empty_and_limits(executor.clone()).await;
        check_concurrent_query_isolation(executor.clone()).await;
        check_error_endpoints(executor.clone()).await;
    }
    check_large_aggregate_trace(executor).await;
}

#[cfg(feature = "cpu")]
#[tokio::test(flavor = "multi_thread")]
async fn cpu_query_trace_is_bounded_isolated_and_observational() {
    exercise(Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap()).await;
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread")]
async fn metal_query_trace_is_bounded_isolated_and_observational() {
    exercise(
        Executor::with_cube_size(
            cubecl::Device::metal(Default::default()).unwrap().client(),
            64,
        )
        .unwrap(),
    )
    .await;
}

#[test]
fn partial_trace_reports_open_spans_instead_of_inventing_endpoints() {
    let trace = QueryTrace::new(8);
    let root = trace.context().span("open root");
    let child = root.context().span("open child");
    let partial = trace.snapshot();
    assert_eq!(partial["sealed"], false);
    assert_eq!(partial["open_spans"], 2);
    assert!(spans(&partial).iter().all(|span| span["end_ns"].is_null()));
    drop(child);
    drop(root);
    trace.seal();
    assert_eq!(trace.snapshot()["open_spans"], 0);
}
