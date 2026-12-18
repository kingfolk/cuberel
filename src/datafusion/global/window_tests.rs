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
    min_plan(batch, true).await
}

/// MIN(x + 1) with the addition checked for overflow, or MIN(x).
async fn min_plan(batch: &RecordBatch, checked: bool) -> Arc<GlobalPlan> {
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
    let checked: Arc<dyn PhysicalExpr> = if !checked {
        column
    } else {
        Arc::new(
            BinaryExpr::new(
                column,
                ::datafusion::logical_expr::Operator::Plus,
                Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
            )
            .with_fail_on_overflow(true),
        )
    };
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
    Arc::new(GlobalPlan::compile_with(root, false, None).unwrap())
}

fn child_then_error(
    batch: RecordBatch,
    engine: &Engine,
    resources: &SharedResources,
) -> (SendableRecordBatchStream, Arc<AtomicUsize>) {
    let polls = Arc::new(AtomicUsize::new(0));
    let observed_polls = polls.clone();
    let gate = engine.gate.clone();
    let permits = engine.resources.limits().max_device_requests as usize;
    let resources = resources.clone();
    let schema = batch.schema();
    let stream = futures::stream::poll_fn(move |_cx| {
        let poll = observed_polls.fetch_add(1, Ordering::SeqCst);
        let active_requests = resources.snapshot().active_requests;
        assert!(
            gate.available_permits() == permits,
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
    let (input, polls) = child_then_error(valid_batch.clone(), &engine, &resources);
    let mut states = [AggregateValue::I32(None)];
    let result = consume(
        input,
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
    assert_eq!(
        engine.gate.available_permits() as u64,
        engine.resources.limits().max_device_requests
    );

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
    let (input, polls) = child_then_error(overflow_batch, &engine, &resources);
    let mut states = [AggregateValue::I32(None)];
    let result = consume(
        input,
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
    assert_eq!(
        engine.gate.available_permits() as u64,
        engine.resources.limits().max_device_requests
    );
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

/// A child yielding `batches` (an `Err` entry injects a child error), asserting
/// on every poll that the device gate is free and recording the requests held.
fn recorded_child(
    batches: Vec<Result<RecordBatch, &'static str>>,
    engine: &Engine,
    resources: &SharedResources,
) -> (SendableRecordBatchStream, Arc<std::sync::Mutex<Vec<u64>>>) {
    let held = Arc::new(std::sync::Mutex::new(Vec::new()));
    let observed = held.clone();
    let gate = engine.gate.clone();
    let permits = engine.resources.limits().max_device_requests as usize;
    let resources = resources.clone();
    let schema = batches
        .iter()
        .find_map(|b| b.as_ref().ok())
        .unwrap()
        .schema();
    let mut batches = batches.into_iter();
    let stream = futures::stream::poll_fn(move |_cx| {
        assert!(
            gate.available_permits() == permits,
            "child polled while device gate held"
        );
        observed
            .lock()
            .unwrap()
            .push(resources.snapshot().active_requests);
        Poll::Ready(
            batches
                .next()
                .map(|b| b.map_err(|message| DataFusionError::Execution(message.into()))),
        )
    });
    (
        Box::pin(RecordBatchStreamAdapter::new(schema, stream)),
        held,
    )
}

async fn run_extended(
    executor: &crate::Executor,
    batches: Vec<Result<RecordBatch, &'static str>>,
    limits: SharedLimits,
    window_requests: usize,
) -> (
    ::datafusion::common::Result<()>,
    [AggregateValue; 1],
    Vec<u64>,
    crate::datafusion::resources::ResourceSnapshot,
) {
    // The plan's proven row bound covers every batch the child yields.
    let all = batches
        .iter()
        .filter_map(|b| b.as_ref().ok())
        .collect::<Vec<_>>();
    let plan = checked_min_plan(
        &::datafusion::arrow::compute::concat_batches(&all[0].schema(), all.iter().copied())
            .unwrap(),
    )
    .await;
    let resources = SharedResources::new(limits);
    let mut engine = Engine::with_resources(executor.clone(), resources.clone());
    engine.aggregate_window_requests = window_requests;
    let engine = Arc::new(engine);
    let observation = Observation::new(
        &ExecutionPlanMetricsSet::new(),
        0,
        super::super::super::ProfilingMode::Off,
        0,
        "window-extended",
    );
    let (input, held) = recorded_child(batches, &engine, &resources);
    let mut states = [AggregateValue::I32(None)];
    let result = consume(
        input,
        plan,
        engine.clone(),
        observation,
        Arc::new(AtomicBool::new(false)),
        "window-extended",
        &mut states,
    )
    .await;
    let snapshot = resources.snapshot();
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.active_streams, 0);
    assert_eq!(snapshot.host_bytes, 0);
    assert_eq!(snapshot.device_bytes, 0);
    assert_eq!(
        engine.gate.available_permits() as u64,
        engine.resources.limits().max_device_requests
    );
    let held = held.lock().unwrap().clone();
    (result, states, held, snapshot)
}

async fn extended_window_cases(executor: crate::Executor) {
    // Ten equal batches; the minimum is in the seventh, so every window counts.
    let batches = |min_batch: usize| -> Vec<Result<RecordBatch, &'static str>> {
        (0..10)
            .map(|b| {
                let base = if b == min_batch {
                    -500
                } else {
                    1000 * b as i32
                };
                Ok(input_batch((0..1000).map(|i| base + i).collect()))
            })
            .collect()
    };
    let expected = [AggregateValue::I32(Some(-499))];

    // Default: never more than two requests, exactly as before.
    let (result, states, held, snapshot) =
        run_extended(&executor, batches(6), SharedLimits::default(), 2).await;
    result.unwrap();
    assert_eq!(states, expected);
    assert_eq!(snapshot.peak_requests, 2);
    assert!(held.iter().all(|&h| h <= 1), "{held:?}");
    let two_request_host = snapshot.peak_host_bytes;

    // Four: the first window already grows from its first batch's estimate.
    let (result, states, held, snapshot) =
        run_extended(&executor, batches(6), SharedLimits::default(), 4).await;
    result.unwrap();
    assert_eq!(states, expected);
    assert_eq!(snapshot.peak_requests, 4);
    // Polls before each batch of windows 4/4/2 and the EOF poll.
    assert_eq!(held, [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2], "{held:?}");

    // The request slot limit bounds the window without an admission error:
    // five slots less a two-request reserve for a stream yet to start.
    let (result, states, _, snapshot) = run_extended(
        &executor,
        batches(6),
        SharedLimits {
            max_requests: 5,
            ..SharedLimits::default()
        },
        8,
    )
    .await;
    result.unwrap();
    assert_eq!(states, expected);
    assert_eq!(snapshot.peak_requests, 3);

    // Host bytes for exactly two requests: the window never polls a third.
    let (result, states, _, snapshot) = run_extended(
        &executor,
        batches(6),
        SharedLimits {
            max_host_bytes: two_request_host,
            ..SharedLimits::default()
        },
        8,
    )
    .await;
    result.unwrap();
    assert_eq!(states, expected);
    assert_eq!(snapshot.peak_requests, 2);
    assert_eq!(snapshot.rejected_reservations, 0);

    // A checked overflow in the first batch wins over a later child error
    // polled into the same grown window.
    let overflow = vec![
        Ok(input_batch(vec![i32::MAX])),
        Ok(input_batch(vec![1, 2])),
        Ok(input_batch(vec![3, 4])),
        Err("injected later child error"),
    ];
    let (result, _, held, _) = run_extended(&executor, overflow, SharedLimits::default(), 8).await;
    let error = result.unwrap_err().to_string();
    assert!(error.to_lowercase().contains("overflow"), "{error}");
    assert!(!error.contains("injected later child error"), "{error}");
    assert_eq!(held, [0, 1, 2, 3], "{held:?}");
}

/// Runs a growing window of up to `window` requests while `other_streams`
/// other streams are active and together hold `others_hold` requests and,
/// before every child poll, another query tries to admit a base window (two
/// requests) of the same size and releases it. Returns the shared active
/// requests at each poll and whether every such admission succeeded.
async fn run_with_newcomer(
    executor: &crate::Executor,
    max_requests: u64,
    other_streams: usize,
    others_hold: usize,
    window: usize,
) -> (Vec<u64>, bool) {
    let batches: Vec<_> = (0..20)
        .map(|b| input_batch((0..1000).map(|i| 1000 * b + i).collect()))
        .collect();
    let plan = checked_min_plan(
        &::datafusion::arrow::compute::concat_batches(&batches[0].schema(), batches.iter())
            .unwrap(),
    )
    .await;
    let resources = SharedResources::new(SharedLimits {
        max_requests,
        ..SharedLimits::default()
    });
    // This stream's own lease, as the executing plan holds it, and others.
    let leases: Vec<_> = (0..=other_streams)
        .map(|_| resources.stream(1).unwrap())
        .collect();
    let newcomer = input_batch((0..1000).collect());
    let others: Vec<_> = (0..others_hold)
        .map(|_| resources.request(&newcomer, 0).unwrap())
        .collect();
    let mut engine = Engine::with_resources(executor.clone(), resources.clone());
    engine.aggregate_window_requests = window;
    let engine = Arc::new(engine);
    let observation = Observation::new(
        &ExecutionPlanMetricsSet::new(),
        0,
        super::super::super::ProfilingMode::Off,
        0,
        "window-fair",
    );
    let held = Arc::new(std::sync::Mutex::new(Vec::new()));
    let admitted = Arc::new(AtomicBool::new(true));
    let (observed, ok, probe) = (held.clone(), admitted.clone(), resources.clone());
    let schema = batches[0].schema();
    let mut source = batches.into_iter();
    let stream = futures::stream::poll_fn(move |_cx| {
        observed
            .lock()
            .unwrap()
            .push(probe.snapshot().active_requests);
        let first = probe.request(&newcomer, 0);
        let second = probe.request(&newcomer, 0);
        if first.is_err() || second.is_err() {
            ok.store(false, Ordering::Release);
        }
        Poll::Ready(source.next().map(Ok))
    });
    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
    let mut states = [AggregateValue::I32(None)];
    consume(
        input,
        plan,
        engine,
        observation,
        Arc::new(AtomicBool::new(false)),
        "window-fair",
        &mut states,
    )
    .await
    .unwrap();
    // The plan computes MIN(x + 1).
    assert_eq!(states, [AggregateValue::I32(Some(1))]);
    drop(others);
    drop(leases);
    assert_eq!(resources.snapshot().active_requests, 0);
    let held = held.lock().unwrap().clone();
    (held, admitted.load(Ordering::Acquire))
}

#[test]
fn fair_reserve_counts_other_streams_and_one_newcomer() {
    use super::FairReserve;
    let r = |requests, host_bytes, device_bytes| FairReserve {
        requests,
        host_bytes,
        device_bytes,
    };
    // Alone (or without a stream lease): only a newcomer's base window slots.
    assert_eq!(FairReserve::new(0, 7, 100), r(2, 0, 0));
    assert_eq!(FairReserve::new(1, 7, 100), r(2, 0, 0));
    // Each other stream: two slots, one request's host, two requests' device.
    assert_eq!(FairReserve::new(3, 7, 100), r(6, 200, 28));
    // Saturation never wraps into permitting growth.
    assert_eq!(
        FairReserve::new(u64::MAX, u64::MAX, u64::MAX),
        r(u64::MAX, u64::MAX, u64::MAX)
    );
}

async fn fair_window_cases(executor: crate::Executor) {
    // Alone: six slots less a base window for a newcomer. The window polls
    // its fourth batch while holding three and stops at four.
    let (held, admitted) = run_with_newcomer(&executor, 6, 0, 0, 8).await;
    assert!(admitted, "newcomer rejected: {held:?}");
    assert_eq!(held.iter().max(), Some(&3), "{held:?}");
    // One more active stream: its base window is reserved too, so this
    // window stays at the base two requests.
    let (held, admitted) = run_with_newcomer(&executor, 6, 1, 0, 8).await;
    assert!(admitted, "newcomer rejected: {held:?}");
    assert_eq!(held.iter().max(), Some(&1), "{held:?}");
    // Ample slots: growth up to the configured window is unaffected.
    let (held, admitted) = run_with_newcomer(&executor, 16, 1, 0, 8).await;
    assert!(admitted, "newcomer rejected: {held:?}");
    assert_eq!(held.iter().max(), Some(&7), "{held:?}");
    // Default limits while three other streams each hold a full window of 16
    // (48 requests): this stream still polls its sixteenth batch while
    // holding fifteen, and a newcomer's base window is still admitted.
    let (held, admitted) =
        run_with_newcomer(&executor, SharedLimits::default().max_requests, 3, 48, 16).await;
    assert!(admitted, "newcomer rejected: {held:?}");
    assert_eq!(held.iter().max(), Some(&(48 + 15)), "{held:?}");
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_extended_window_leaves_a_base_window_for_other_streams() {
    let executor =
        crate::Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap();
    fair_window_cases(executor).await;
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_extended_window_leaves_a_base_window_for_other_streams() {
    let executor = crate::Executor::with_cube_size(
        cubecl::Device::metal(Default::default()).unwrap().client(),
        64,
    )
    .unwrap();
    fair_window_cases(executor).await;
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_extended_window_grows_within_shared_limits() {
    let executor =
        crate::Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap();
    extended_window_cases(executor).await;
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_extended_window_grows_within_shared_limits() {
    let executor = crate::Executor::with_cube_size(
        cubecl::Device::metal(Default::default()).unwrap().client(),
        64,
    )
    .unwrap();
    extended_window_cases(executor).await;
}

/// Host bytes the adapter allocates while staging one aggregate request, as
/// counted by the encode/expand profiling metrics (shared value planes are
/// counted as if copied), plus 16-byte rounding for three planes per input.
/// `shared: false` models a source without Arrow ownership: every value plane
/// is copied and the dense validity expansion is counted explicitly.
fn staged_host_bytes(executor: &crate::Executor, input: &RecordBatch, shared: bool) -> u64 {
    use crate::profiling::{Metric, ProfilingMode, Scope};
    use arrow_array::Array;
    let schema = crate::Schema::from_fields(
        &[
            crate::Field::new("x", crate::DataType::I32).with_nullable(true),
            crate::Field::new("y", crate::DataType::I32).with_nullable(true),
        ],
        &[],
    )
    .unwrap();
    let program = crate::prepare(&(crate::col("x") + crate::col("y")), &schema).unwrap();
    let rows = input.num_rows();
    let column = |i: usize| {
        input
            .column(i)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .clone()
    };
    let (x, y) = (column(0), column(1));
    let owned = [x.values().to_vec(), y.values().to_vec()];
    let flags = [&x, &y].map(|a| (0..rows).map(|i| a.is_valid(i) as u32).collect::<Vec<_>>());
    let scope = Scope::new(ProfilingMode::Host);
    if shared {
        let arrow = crate::arrow::ArrowBatch::try_new_with_mode(
            &program,
            input,
            executor.input_validity_mode(),
        )
        .unwrap();
        drop(executor.upload(&arrow.as_batch().unwrap()).unwrap());
    } else {
        crate::profiling::add(Metric::ValidityExpandBytes, 2 * rows as u64 * 4);
        let batch = crate::Batch::new(rows)
            .with_column(
                "x",
                crate::ColumnData::NullableI32 {
                    values: &owned[0],
                    validity: &flags[0],
                },
            )
            .unwrap()
            .with_column(
                "y",
                crate::ColumnData::NullableI32 {
                    values: &owned[1],
                    validity: &flags[1],
                },
            )
            .unwrap();
        drop(executor.upload(&batch).unwrap());
    }
    let s = scope.snapshot().unwrap();
    s[Metric::ValidityExpandBytes as usize]
        + s[Metric::ValueEncodeBytes as usize]
        + s[Metric::ValidityEncodeBytes as usize]
        + 2 * 3 * 16
}

fn workspace_bound_cases(executor: crate::Executor) {
    use crate::datafusion::resources::aggregate_workspace;
    use crate::{InputUploadMode, InputValidityMode};
    // Serial and parallel encoding, odd tails, offset slices and nulls.
    for rows in [1, 33, 4097, 131_072 + 17] {
        let column = |offset: usize, modulus: usize| {
            Int32Array::from(
                (0..rows + offset)
                    .map(|i| (i % modulus != 0).then_some(i as i32))
                    .collect::<Vec<_>>(),
            )
            .slice(offset, rows)
        };
        let input = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("x", DataType::Int32, true),
                Field::new("y", DataType::Int32, true),
            ])),
            vec![Arc::new(column(3, 3)), Arc::new(column(29, 5))],
        )
        .unwrap();
        let bound = aggregate_workspace(rows, 2, 5).unwrap();
        for validity in [InputValidityMode::Dense, InputValidityMode::Compact] {
            for upload in [InputUploadMode::Separate, InputUploadMode::Batched] {
                let e = executor
                    .clone()
                    .with_input_validity_mode(validity)
                    .with_input_upload_mode(upload);
                for shared in [true, false] {
                    let measured = staged_host_bytes(&e, &input, shared);
                    assert!(
                        measured <= bound,
                        "rows={rows} {validity:?} {upload:?} shared={shared}: {measured} > {bound}"
                    );
                }
            }
        }
        // The Dense copy fallback reaches the full per-row term.
        let dense = executor
            .clone()
            .with_input_validity_mode(InputValidityMode::Dense)
            .with_input_upload_mode(InputUploadMode::Separate);
        assert_eq!(
            staged_host_bytes(&dense, &input, false) - 2 * 3 * 16,
            2 * rows as u64 * crate::datafusion::resources::AGGREGATE_INPUT_ROW_BYTES
        );
    }
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_aggregate_workspace_bounds_staged_host_bytes() {
    workspace_bound_cases(crate::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap());
}

#[cfg(feature = "metal")]
#[test]
fn metal_aggregate_workspace_bounds_staged_host_bytes() {
    workspace_bound_cases(
        crate::Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(),
    );
}

/// Run `batches` through `consume` on an engine sharing `cache`.
async fn run_cached(
    executor: &crate::Executor,
    cache: &crate::datafusion::InputCache,
    plan_rows: &RecordBatch,
    batches: Vec<RecordBatch>,
) -> (::datafusion::common::Result<()>, [AggregateValue; 1]) {
    run_cached_plan(executor, cache, checked_min_plan(plan_rows).await, batches).await
}

async fn run_cached_plan(
    executor: &crate::Executor,
    cache: &crate::datafusion::InputCache,
    plan: Arc<GlobalPlan>,
    batches: Vec<RecordBatch>,
) -> (::datafusion::common::Result<()>, [AggregateValue; 1]) {
    let resources = SharedResources::default();
    let mut engine = Engine::with_resources(executor.clone(), resources.clone());
    engine.input_cache = Some(cache.clone());
    let engine = Arc::new(engine);
    let observation = Observation::new(
        &ExecutionPlanMetricsSet::new(),
        0,
        super::super::super::ProfilingMode::Off,
        0,
        "window-cache",
    );
    let (input, _) = recorded_child(batches.into_iter().map(Ok).collect(), &engine, &resources);
    let mut states = [AggregateValue::I32(None)];
    let result = consume(
        input,
        plan,
        engine,
        observation,
        Arc::new(AtomicBool::new(false)),
        "window-cache",
        &mut states,
    )
    .await;
    assert_eq!(resources.snapshot().device_bytes, 0);
    (result, states)
}

async fn cache_invalidation_cases(executor: crate::Executor) {
    use crate::datafusion::InputCache;
    // A range too wide for narrow storage: the `valid` and `both` plans
    // then upload the same payload, so one's entry is the other's hit.
    let valid = input_batch(vec![2, 4, 1 << 20]);
    let overflow = input_batch(vec![i32::MAX]);
    let both =
        ::datafusion::arrow::compute::concat_batches(&valid.schema(), [&valid, &overflow]).unwrap();
    let cache = InputCache::new(1 << 20);

    // A successful window inserts its upload.
    let (result, states) = run_cached(&executor, &cache, &valid, vec![valid.clone()]).await;
    result.unwrap();
    assert_eq!(states, [AggregateValue::I32(Some(3))]);
    let stats = cache.stats();
    assert_eq!((stats.misses, stats.inserts, stats.entries), (1, 1, 1));

    // A window failing with a checked error removes the entry it used and
    // inserts nothing from its own uploads.
    let (result, _) = run_cached(
        &executor,
        &cache,
        &both,
        vec![valid.clone(), overflow.clone()],
    )
    .await;
    let error = result.unwrap_err().to_string();
    assert!(error.to_lowercase().contains("overflow"), "{error}");
    let stats = cache.stats();
    assert_eq!(stats.hits, 1, "{stats:?}");
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.inserts, 1);
    assert_eq!(stats.invalidations, 1);
    assert_eq!((stats.entries, stats.bytes), (0, 0));

    // The next query uploads again and is still correct.
    let (result, states) = run_cached(&executor, &cache, &valid, vec![valid.clone()]).await;
    result.unwrap();
    assert_eq!(states, [AggregateValue::I32(Some(3))]);
    let stats = cache.stats();
    assert_eq!((stats.misses, stats.inserts, stats.entries), (3, 2, 1));
    let (result, states) = run_cached(&executor, &cache, &valid, vec![valid.clone()]).await;
    result.unwrap();
    assert_eq!(states, [AggregateValue::I32(Some(3))]);
    assert_eq!(cache.stats().hits, 2);

    // Both inputs cached (an unchecked plan cannot fail on them), then a
    // checked window over the same inputs: every request is a hit and is
    // launched early, and the overflow still fails the query and removes
    // both entries.
    cache.clear();
    let (result, states) = run_cached_plan(
        &executor,
        &cache,
        min_plan(&both, false).await,
        vec![valid.clone(), overflow.clone()],
    )
    .await;
    result.unwrap();
    assert_eq!(states, [AggregateValue::I32(Some(2))]);
    assert_eq!(cache.stats().entries, 2);
    let before = cache.stats();
    let (result, _) = run_cached(&executor, &cache, &both, vec![valid, overflow]).await;
    let error = result.unwrap_err().to_string();
    assert!(error.to_lowercase().contains("overflow"), "{error}");
    let stats = cache.stats();
    assert_eq!(stats.hits, before.hits + 2, "{stats:?}");
    assert_eq!(stats.invalidations, before.invalidations + 2);
    assert_eq!((stats.entries, stats.bytes), (0, 0));
}

#[cfg(feature = "cpu")]
#[tokio::test]
async fn cpu_failed_window_invalidates_cached_inputs() {
    let executor =
        crate::Executor::with_cube_size(cubecl::Device::cpu().unwrap().client(), 8).unwrap();
    cache_invalidation_cases(executor).await;
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn metal_failed_window_invalidates_cached_inputs() {
    let executor = crate::Executor::with_cube_size(
        cubecl::Device::metal(Default::default()).unwrap().client(),
        64,
    )
    .unwrap();
    cache_invalidation_cases(executor).await;
}
