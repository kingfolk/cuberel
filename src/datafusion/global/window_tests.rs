use super::super::GlobalPlan;
use super::consume;
use crate::AggregateValue;
use crate::datafusion::{
    exec::Engine,
    observation::Observation,
    resources::{SharedLimits, SharedResources},
};
use ::datafusion::{
    common::{DataFusionError, ScalarValue},
    physical_expr::{
        PhysicalExpr,
        aggregate::AggregateExprBuilder,
        expressions::{BinaryExpr, Column, Literal},
    },
    physical_plan::{
        ExecutionPlan, SendableRecordBatchStream,
        aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
        metrics::ExecutionPlanMetricsSet,
        stream::RecordBatchStreamAdapter,
    },
    prelude::{SessionConfig, SessionContext},
};
use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    task::Poll,
};

fn input_batch(values: Vec<i32>) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)])),
        vec![Arc::new(Int32Array::from(values))],
    )
    .unwrap()
}

async fn checked_min_plan(batch: &RecordBatch) -> Arc<GlobalPlan> {
    let context = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    context.register_batch("t", batch.clone()).unwrap();
    let input = context
        .sql("SELECT * FROM t")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("x", 0));
    let checked: Arc<dyn PhysicalExpr> = Arc::new(
        BinaryExpr::new(
            column,
            ::datafusion::logical_expr::Operator::Plus,
            Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
        )
        .with_fail_on_overflow(true),
    );
    let aggregate = AggregateExprBuilder::new(
        ::datafusion::functions_aggregate::min_max::min_udaf(),
        vec![checked],
    )
    .schema(input.schema())
    .alias("checked_min")
    .build()
    .unwrap();
    let root: Arc<dyn ExecutionPlan> = Arc::new(
        AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(vec![]),
            vec![Arc::new(aggregate)],
            vec![None],
            input.clone(),
            input.schema(),
        )
        .unwrap(),
    );
    Arc::new(GlobalPlan::compile(root).unwrap())
}

fn child_then_error(
    batch: RecordBatch,
    engine: &Engine,
    resources: &SharedResources,
) -> (SendableRecordBatchStream, Arc<AtomicUsize>) {
    let polls = Arc::new(AtomicUsize::new(0));
    let observed_polls = polls.clone();
    let gate = engine.gate.clone();
    let resources = resources.clone();
    let schema = batch.schema();
    let stream = futures::stream::poll_fn(move |_cx| {
        let poll = observed_polls.fetch_add(1, Ordering::SeqCst);
        let active_requests = resources.snapshot().active_requests;
        assert!(
            gate.try_acquire().is_ok(),
            "child polled while device gate held"
        );
        assert!(
            active_requests <= 1,
            "second child batch polled before the first window ran"
        );
        assert_eq!(active_requests, u64::from(poll == 1));
        match poll {
            0 => Poll::Ready(Some(Ok(batch.clone()))),
            1 => Poll::Ready(Some(Err(DataFusionError::Execution(
                "injected later child error".into(),
            )))),
            _ => Poll::Ready(None),
        }
    });
    (
        Box::pin(RecordBatchStreamAdapter::new(schema, stream)),
        polls,
    )
}

async fn child_error_cases(executor: crate::Executor) {
    let valid_batch = input_batch(vec![2, 4, 6]);
    let plan = checked_min_plan(&valid_batch).await;
    let resources = SharedResources::new(SharedLimits {
        max_requests: 2,
        ..SharedLimits::default()
    });
    let engine = Arc::new(Engine::with_resources(executor.clone(), resources.clone()));
    let observation = Observation::new(
        &ExecutionPlanMetricsSet::new(),
        0,
        super::super::super::ProfilingMode::Off,
        0,
        "window-child-error",
    );
    let (mut input, polls) = child_then_error(valid_batch.clone(), &engine, &resources);
    let mut states = [AggregateValue::I32(None)];
    let result = consume(
        &mut input,
        plan,
        engine.clone(),
        observation.clone(),
        Arc::new(AtomicBool::new(false)),
        "window-child-error",
        &mut states,
    )
    .await;
    let error = result.unwrap_err().to_string();
    assert!(error.contains("injected later child error"), "{error}");
    assert_eq!(polls.load(Ordering::SeqCst), 2, "no extra child poll");
    assert_eq!(states, [AggregateValue::I32(Some(3))]);
    assert!(executor.stats().upload_calls > 0);
    assert!(executor.stats().readback_calls > 0);
    let snapshot = resources.snapshot();
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.active_streams, 0);
    assert_eq!(snapshot.host_bytes, 0);
    assert_eq!(snapshot.device_bytes, 0);
    assert!(engine.gate.clone().try_acquire().is_ok());

    // A checked SQL overflow in the already-staged batch must win over the
    // later child error, while the failed request's leases still drain.
    let overflow_batch = input_batch(vec![i32::MAX]);
    let plan = checked_min_plan(&overflow_batch).await;
    let resources = SharedResources::new(SharedLimits {
        max_requests: 2,
        ..SharedLimits::default()
    });
    let engine = Arc::new(Engine::with_resources(executor, resources.clone()));
    let observation = Observation::new(
        &ExecutionPlanMetricsSet::new(),
        0,
        super::super::super::ProfilingMode::Off,
        0,
        "window-child-overflow",
    );
    let (mut input, polls) = child_then_error(overflow_batch, &engine, &resources);
    let mut states = [AggregateValue::I32(None)];
    let result = consume(
        &mut input,
        plan,
        engine.clone(),
        observation,
        Arc::new(AtomicBool::new(false)),
        "window-child-overflow",
        &mut states,
    )
    .await;
    let error = result.unwrap_err().to_string();
    assert!(error.to_lowercase().contains("overflow"), "{error}");
    assert!(!error.contains("injected later child error"), "{error}");
    assert_eq!(polls.load(Ordering::SeqCst), 2);
    let snapshot = resources.snapshot();
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.active_streams, 0);
    assert_eq!(snapshot.host_bytes, 0);
    assert_eq!(snapshot.device_bytes, 0);
    assert!(engine.gate.clone().try_acquire().is_ok());
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_window_staging_defers_child_error_and_preserves_checked_error_precedence() {
    let executor =
        crate::Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap();
    child_error_cases(executor).await;
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_window_staging_defers_child_error_and_preserves_checked_error_precedence() {
    let executor = crate::Executor::with_cube_size(
        cubecl::Device::metal(Default::default()).unwrap().client(),
        64,
    )
    .unwrap();
    child_error_cases(executor).await;
}
