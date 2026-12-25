//! Bounded request staging (two by default). No shared device permit is held
//! while polling input.
use super::{GlobalPlan, merge};
use crate::datafusion::{
    exec::{Engine, execution},
    input_cache::{InputCache, Key, Pinned, StreamKey, WindowCache},
    narrow::widen,
    observation::Observation,
    resources::RequestLease,
};
use crate::{
    AggregateValue, DeviceBatch, DevicePipeline, Executor, arrow::ArrowBatch,
    pipeline::StagedPipeline,
};
use ::datafusion::{common::Result, physical_plan::SendableRecordBatchStream};
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use futures::TryStreamExt;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(super) enum Source {
    Stream(SendableRecordBatchStream),
    Ranges(usize),
}

enum Batch {
    Host(RecordBatch, Option<Pinned>),
    Resident(DeviceBatch, Key),
}

impl Batch {
    fn num_rows(&self) -> usize {
        match self {
            Self::Host(batch, _) => batch.num_rows(),
            Self::Resident(batch, _) => batch.row_count() as usize,
        }
    }
}

impl Source {
    async fn next(
        &mut self,
        plan: &GlobalPlan,
        engine: &Engine,
        stream: Option<&Arc<StreamKey>>,
        start: usize,
    ) -> Result<Option<Batch>> {
        let request_rows = match self {
            Self::Ranges(rows) => *rows,
            Self::Stream(input) => {
                return Ok(input.try_next().await?.map(|b| Batch::Host(b, None)));
            }
        };
        let snapshot = plan.snapshot.as_ref().expect("snapshot range");
        if start >= snapshot.rows {
            return Ok(None);
        }
        let len = request_rows.min(snapshot.rows - start);
        let pin = InputCache::range(&engine.executor, stream.expect("snapshot key"), start, len);
        let cache = engine.input_cache.as_ref().expect("snapshot cache");
        // Keep this exact upload alive across admission and queueing, even
        // if another request evicts the entry before the worker starts.
        if let Some(device) = cache.get(&pin.key) {
            return Ok(Some(Batch::Resident(device, pin.key)));
        }
        let batch = match stream.unwrap().date_range {
            Some(range) => plan.filtered_request(snapshot, start, len, range)?,
            None => plan.snapshot_request(snapshot, start, len)?,
        };
        Ok(Some(Batch::Host(batch, Some(pin))))
    }
}

impl GlobalPlan {
    // Only prune a necessary date conjunct on oversubscribed immutable
    // streams, and only when it uploads less per changed literal than whole
    // columns do: the prefiltered rows every time a bound changes, against
    // the part of the columns the cache cannot hold (the scan keeps the
    // rest resident; see `Key::precedes`). The complete original filter
    // remains in the device pipeline.
    fn date_range(&self, capacity: u64) -> Option<(usize, i32, i32)> {
        use datafusion::{
            common::ScalarValue,
            logical_expr::Operator,
            physical_expr::{
                expressions::{BinaryExpr, Column, Literal},
                split_conjunction,
            },
        };
        let snapshot = self.snapshot.as_ref()?;
        let total = (snapshot.rows as u64).saturating_mul(self.device_row_bytes());
        if capacity == 0
            || self.inspection.filters != 1
            || !self.dictionaries.is_empty()
            || total <= capacity
        {
            return None;
        }
        let mut lower = None;
        let mut upper = None;
        for expr in split_conjunction(self.roots.first()?) {
            let binary = expr.downcast_ref::<BinaryExpr>()?;
            let column = binary.left().downcast_ref::<Column>()?.index();
            let literal = binary.right().downcast_ref::<Literal>()?;
            if let ScalarValue::Date32(Some(day)) = literal.value() {
                match binary.op() {
                    Operator::GtEq => lower = Some((column, *day)),
                    Operator::Lt => upper = Some((column, *day)),
                    _ => (),
                }
            }
        }
        let (col, lo) = lower?;
        let (other, hi) = upper?;
        if col != other || lo >= hi {
            return None;
        }
        let device = self.columns.iter().position(|&c| c == col)?;
        // Sampling only gates the optimization, never selects the actual rows.
        let mut count = 0;
        let mut kept = 0;
        for batch in snapshot
            .batches
            .iter()
            .step_by((snapshot.batches.len() / 8).max(1))
            .take(8)
        {
            let dates = batch.columns.get(snapshot.columns[col])?;
            let dates = dates.slice(0, dates.len().min(1024));
            let dates = widen(&dates, &DataType::Date32).ok()?;
            let dates = dates.as_any().downcast_ref::<arrow_array::Date32Array>()?;
            for date in dates {
                count += 1;
                kept += usize::from(date.is_some_and(|v| (lo..hi).contains(&v)));
            }
        }
        let selected = u128::from(total) * kept as u128 / count.max(1) as u128;
        (kept * 4 < count && selected < u128::from(total - capacity)).then_some((device, lo, hi))
    }

    /// Payload bytes of one request row as uploaded (stored columns at their
    /// storage width, decimals as Int64), without validity.
    fn device_row_bytes(&self) -> u64 {
        self.device_schema
            .fields()
            .iter()
            .map(|f| f.data_type().primitive_width().unwrap_or(8) as u64)
            .sum()
    }

    fn filtered_request(
        &self,
        snapshot: &super::Snapshot,
        start: usize,
        len: usize,
        (column, lo, hi): (usize, i32, i32),
    ) -> Result<RecordBatch> {
        use arrow_array::{Array, BooleanArray, Date32Array};
        use datafusion::arrow::compute::filter_record_batch;
        let mut selected = Vec::new();
        for (rows, arrays) in snapshot.parts(start, len) {
            let input = self.input_arrays(&arrays, rows)?;
            let dates = input
                .column(column)
                .as_any()
                .downcast_ref::<Date32Array>()
                .ok_or_else(|| execution("invalid date range column"))?;
            let mask = BooleanArray::from_iter(
                dates
                    .iter()
                    .map(|v| Some(v.is_some_and(|d| (lo..hi).contains(&d)))),
            );
            if mask.true_count() > 0 {
                selected.push(filter_record_batch(&input, &mask)?);
            }
        }
        // Preserve one nonmatching row for an empty range. This keeps the
        // nonempty device request contract and charges a bounded cache entry.
        if selected.is_empty() {
            let (_, arrays) = snapshot
                .parts(start, 1)
                .pop()
                .ok_or_else(|| execution("missing snapshot row"))?;
            selected.push(self.input_arrays(&arrays, 1)?);
        }
        self.concat_input(&selected)
    }

    /// Host-only device estimate for one admitted batch, as staging computes it.
    /// Allocation-free; used only to decide whether a window may grow.
    fn window_device_estimate(&self, executor: &Executor, batch: &Batch) -> Option<u64> {
        let batch = match batch {
            Batch::Resident(device, _) => {
                return executor
                    .estimate_pipeline(&self.pipeline, device, &self.parameters)
                    .ok()
                    .map(|e| e.device_bytes);
            }
            Batch::Host(batch, _) => batch,
        };
        let input = self.store_columns(self.input_batch(batch).ok()?).ok()?;
        let arrow = ArrowBatch::try_new_with_mode(
            &self.input_program,
            &input,
            executor.input_validity_mode(),
        )
        .ok()?;
        let host = arrow.as_batch().ok()?;
        executor
            .estimate_pipeline_host(&self.pipeline, &host, &self.parameters)
            .ok()
            .map(|estimate| estimate.device_bytes)
    }

    /// Admit and upload one request without launching it. With a cache, a
    /// request whose input is already resident is staged on that upload, and
    /// a new upload is recorded for insertion once the window succeeds.
    fn stage_window_batch(
        &self,
        executor: &Executor,
        batch: &mut Batch,
        lease: &mut RequestLease,
        observation: &Observation,
        cache: Option<&mut WindowCache>,
    ) -> Result<StagedPipeline> {
        let _prepare_trace = crate::trace::scope!("窗口批次准备");
        let prepare = observation.prepare.timer();
        let (batch, range) = match batch {
            Batch::Resident(device, key) => {
                let _trace = crate::trace::scope!("窗口输入缓存命中");
                let preflight = observation.resource_preflight.timer();
                let plan = executor
                    .prepare_pipeline_resident(
                        &self.pipeline,
                        device,
                        &self.parameters,
                        &self.cache,
                    )
                    .map_err(execution)?;
                let estimate = plan.estimate();
                observation.estimate(&estimate);
                executor.budget().check(&estimate).map_err(execution)?;
                lease.device(estimate.device_bytes)?;
                drop(preflight);
                drop(prepare);
                let _execute = observation.execute_export.timer();
                observation.add("input_cache_hits", 1);
                cache.expect("snapshot cache").hit(key.clone());
                return executor
                    .stage_prepared_resident(device.clone(), plan)
                    .map_err(execution);
            }
            Batch::Host(batch, range) => (batch, range.take()),
        };
        let adapt = observation.arrow_adapt.timer();
        let input = self.store_columns(self.input_batch(batch)?)?;
        let arrow = ArrowBatch::try_new_with_mode(
            &self.input_program,
            &input,
            executor.input_validity_mode(),
        )
        .map_err(execution)?;
        let host = arrow.as_batch().map_err(execution)?;
        drop(adapt);
        let preflight = observation.resource_preflight.timer();
        let plan = executor
            .prepare_pipeline_host(&self.pipeline, &host, &self.parameters, Some(&self.cache))
            .map_err(execution)?;
        let estimate = plan.estimate();
        observation.estimate(&estimate);
        executor.budget().check(&estimate).map_err(execution)?;
        lease.device(estimate.device_bytes)?;
        drop(preflight);
        drop(prepare);
        let _execute = observation.execute_export.timer();
        let range_miss = range.is_some();
        let pinned = cache.as_ref().and_then(|_| {
            range
                .or_else(|| InputCache::pin(executor, &input, host.columns().map(|(name, _)| name)))
        });
        let (Some(cache), Some(pinned)) = (cache, pinned) else {
            let _upload_trace = crate::trace::scope!("窗口上传");
            let _upload = observation.upload_submit.timer();
            return executor.stage_prepared_host(&host, plan).map_err(execution);
        };
        if !range_miss && let Some(resident) = cache.cache().get(&pinned.key) {
            let _hit_trace = crate::trace::scope!("窗口输入缓存命中");
            observation.add("input_cache_hits", 1);
            cache.hit(pinned.key);
            return executor
                .stage_prepared_resident(resident, plan)
                .map_err(execution);
        }
        observation.add("input_cache_misses", 1);
        let _upload_trace = crate::trace::scope!("窗口上传");
        let _upload = observation.upload_submit.timer();
        let staged = executor
            .stage_prepared_host(&host, plan)
            .map_err(execution)?;
        cache.miss(pinned, staged.input().clone());
        Ok(staged)
    }

    /// Launch one staged request after every request in the window is uploaded.
    fn submit_window_batch(
        &self,
        executor: &Executor,
        staged: StagedPipeline,
        rows: usize,
        observation: &Observation,
    ) -> Result<DevicePipeline> {
        let _execute = observation.execute_export.timer();
        let _submit_trace = crate::trace::scope!("窗口提交");
        let _submit = observation.upload_submit.timer();
        let result = executor
            .submit_staged_pipeline(&self.pipeline, staged, &self.parameters)
            .map_err(execution)?;
        observation.fusion(result.graph(), rows);
        Ok(result)
    }

    async fn run_window(
        &self,
        engine: &Engine,
        requests: &mut [(Batch, RequestLease)],
        observation: &Observation,
        canceled: &AtomicBool,
        ordinal: usize,
        fragment: &str,
    ) -> Result<Vec<Vec<AggregateValue>>> {
        let context = |error, offset| {
            ::datafusion::common::DataFusionError::Context(
                format!(
                    "Cuberel fragment={fragment} partition=0 batch={}",
                    ordinal + offset
                ),
                Box::new(error),
            )
        };
        let _execute_trace = crate::trace::scope!("有界聚合窗口");
        // Upload every request before the first launch. CubeCL's write flushes
        // and waits for all queued stream work, so uploading B after launching A
        // would wait for A's kernels. Launches still follow source order.
        //
        // A request whose input is already resident (an input cache hit)
        // writes nothing. While no request of this window has uploaded, such
        // requests launch as soon as they are staged, and the queued work is
        // committed every HIT_COMMIT_STRIDE launches, so the device starts on
        // them while later requests are prepared. After the first upload, the
        // rest of the window is staged first and launched in order, as above.
        //
        // Inserts only once every request completed; any error or panic
        // invalidates every entry this window used.
        let executor = &engine.executor;
        let mut cache = engine
            .input_cache
            .as_ref()
            .filter(|_| self.snapshot.is_some())
            .map(WindowCache::new);
        let mut pending = Vec::with_capacity(requests.len());
        let mut staged = Vec::with_capacity(requests.len());
        let mut deferred = None;
        for (offset, (batch, lease)) in requests.iter_mut().enumerate() {
            if canceled.load(Ordering::Acquire) {
                deferred = Some(context(
                    execution("cancelled before next window submission"),
                    offset,
                ));
                break;
            }
            let request = match self.stage_window_batch(
                executor,
                batch,
                lease,
                observation,
                cache.as_mut(),
            ) {
                Ok(request) => request,
                Err(error) => {
                    deferred = Some(context(error, offset));
                    break;
                }
            };
            if !staged.is_empty() || !request.is_resident() {
                staged.push((offset, request, batch.num_rows()));
                continue;
            }
            match self.submit_window_batch(executor, request, batch.num_rows(), observation) {
                Ok(result) => pending.push(result),
                Err(error) => {
                    deferred = Some(context(error, offset));
                    break;
                }
            }
            if pending.len() % HIT_COMMIT_STRIDE == 0
                && let Err(error) = executor.client.flush()
            {
                deferred = Some(context(execution(error), offset));
                break;
            }
        }
        // An earlier request's launch error precedes a later staging error;
        // staged requests after a failed launch are released unlaunched.
        // Early launches stop at the first staged request, so `staged` is
        // empty whenever an early launch or commit failed.
        for (offset, request, rows) in staged {
            match self.submit_window_batch(executor, request, rows, observation) {
                Ok(result) => pending.push(result),
                Err(error) => {
                    deferred = Some(context(error, offset));
                    break;
                }
            }
        }
        // A later admission/preparation error cannot hide an earlier batch's
        // checked SQL error. Complete earlier submitted requests in source order.
        let _execute = observation.execute_export.timer();
        let _complete_trace = crate::trace::scope!("窗口完成与标量回读");
        let _complete = observation.complete_export.timer();
        let values = if pending.iter().all(DevicePipeline::window_readable) {
            DevicePipeline::materialize_aggregate_window(&pending)
                .await
                .map_err(execution)?
        } else {
            let mut values = Vec::with_capacity(pending.len());
            for (offset, result) in pending.iter().enumerate() {
                let result = result.materialize_async().await;
                let result = result.map_err(|e| context(execution(e), offset))?;
                values.push(result.aggregates.into_iter().map(|a| a.value).collect());
            }
            values
        };
        if let Some(error) = deferred {
            return Err(error);
        }
        if let Some(cache) = cache {
            cache.commit();
        }
        Ok(values)
    }
}

/// Launched resident requests between commits of queued device work.
const HIT_COMMIT_STRIDE: usize = 4;

#[cfg(test)]
pub(super) async fn consume(
    input: SendableRecordBatchStream,
    plan: Arc<GlobalPlan>,
    engine: Arc<Engine>,
    observation: Arc<Observation>,
    canceled: Arc<AtomicBool>,
    fragment: &str,
    states: &mut [AggregateValue],
) -> Result<()> {
    consume_with_ranges(
        Source::Stream(input),
        plan,
        engine,
        observation,
        canceled,
        fragment,
        states,
    )
    .await
}

pub(super) async fn consume_with_ranges(
    mut input: Source,
    plan: Arc<GlobalPlan>,
    engine: Arc<Engine>,
    observation: Arc<Observation>,
    canceled: Arc<AtomicBool>,
    fragment: &str,
    states: &mut [AggregateValue],
) -> Result<()> {
    let stream_key = matches!(input, Source::Ranges(_))
        .then(|| {
            let date_range = plan.date_range(engine.input_cache.as_ref()?.stats().capacity_bytes);
            StreamKey::with_date_range(&plan, date_range)
        })
        .flatten();
    let mut seen = 0u64;
    let mut ordinal = 0;
    let mut eof = false;
    // Largest host bytes any admitted request of this stream added, and the
    // largest device estimate (before any window ran, of its first batch).
    let mut max_request_host = 0u64;
    let mut first_device = None;
    while !eof {
        let mut requests: Vec<(Batch, RequestLease)> = Vec::with_capacity(2);
        let mut deferred = None;
        // Admit each original batch before retaining it across another child
        // poll. No device permit or blocking worker exists during these polls.
        while requests.len() < super::super::completion_mode::DEFAULT_WINDOW_REQUESTS
            || (requests.len() < engine.aggregate_window_requests
                && room_for_another(
                    &engine,
                    observation
                        .max_request_device_bytes()
                        .max(*first_device.get_or_insert_with(|| {
                            plan.window_device_estimate(&engine.executor, &requests[0].0)
                                .unwrap_or(0)
                        })),
                    requests.len(),
                    max_request_host,
                ))
        {
            if canceled.load(Ordering::Acquire) {
                return Err(execution("cancelled while staging window"));
            }
            let batch = match input
                .next(&plan, &engine, stream_key.as_ref(), seen as usize)
                .await
            {
                Ok(Some(batch)) => batch,
                Ok(None) => {
                    eof = true;
                    break;
                }
                Err(error) => {
                    deferred = Some(error);
                    break;
                }
            };
            // Range keys and the next cursor use source cardinality even
            // when the resident batch contains only the selected rows.
            let scanned = match input {
                Source::Ranges(rows) => {
                    rows.min(plan.snapshot.as_ref().unwrap().rows - seen as usize)
                }
                Source::Stream(_) => batch.num_rows(),
            };
            observation.input(scanned);
            let admit = (|| {
                seen = seen
                    .checked_add(scanned as u64)
                    .ok_or_else(|| execution("input count overflow"))?;
                if seen > plan.inspection.input_upper_bound {
                    return Err(execution("input violated proven aggregate row bound"));
                }
                if let Some(policy) = engine.batch_policy {
                    policy.check(scanned).map_err(|e| {
                        ::datafusion::common::DataFusionError::External(Box::new(e))
                    })?;
                }
                let scratch = super::super::resources::aggregate_workspace(
                    batch.num_rows(),
                    plan.columns.len(),
                    plan.kinds.len(),
                )?;
                observation.workspace(scratch);
                match &batch {
                    Batch::Host(host, _) => engine.resources.request(host, scratch),
                    Batch::Resident(_, _) => engine.resources.resident_request(scratch),
                }
            })();
            match admit {
                Ok(lease) => {
                    max_request_host = max_request_host.max(lease.host_bytes());
                    requests.push((batch, lease))
                }
                Err(error) => {
                    deferred = Some(error);
                    break;
                }
            }
        }
        if !requests.is_empty() {
            let count = requests.len();
            let worker_plan = plan.clone();
            let worker_observation = observation.clone();
            let worker_cancel = canceled.clone();
            let worker_fragment = fragment.to_owned();
            let worker_engine = engine.clone();
            let batches = engine
                .run_window(
                    requests,
                    canceled.clone(),
                    observation.clone(),
                    async move |_, requests| {
                        let run = worker_plan.run_window(
                            &worker_engine,
                            requests,
                            &worker_observation,
                            &worker_cancel,
                            ordinal,
                            &worker_fragment,
                        );
                        run.await
                    },
                )
                .await?;
            let _trace = engine.trace.as_ref().map(|c| {
                c.thread_span(
                    "主机窗口全局聚合合并",
                    crate::trace_source!().with_operation("cuberel::datafusion::global::merge"),
                )
            });
            let start = (engine.profiling_mode != super::super::ProfilingMode::Off)
                .then(cubecl::benchmark::Instant::now);
            for values in batches {
                merge(&plan.kinds, states, values)?;
            }
            if let Some(start) = start {
                observation.add(
                    "profile_global_merge_ns",
                    start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                );
            }
            ordinal += count;
        }
        // EOF and child/admission errors never publish an intermediate SQL row.
        // Earlier device/checked errors have already taken precedence above.
        if let Some(error) = deferred {
            return Err(error);
        }
    }
    Ok(())
}

/// Whether a window already holding `held` requests may poll one more batch:
/// the shared limits must still fit one more request as large as the largest
/// this stream admitted, and every request of the grown window at the largest
/// device estimate seen. Without an estimate it may not grow. A prediction only
/// gates polling; admission still checks the actual batch and rejects it as
/// before.
///
/// Growth past the base window is also fair. Admission rejects rather than
/// waits, so without a reserve one stream's large window could make a
/// concurrent or later query fail. After the grown window the shared limits
/// must still hold:
///
/// - request slots for a base window ([`DEFAULT_WINDOW_REQUESTS`]) for every
///   other active stream and for one stream that has not started yet;
/// - for every other active stream, host bytes for one more request and device
///   bytes for a base window, at this stream's largest sizes (other streams'
///   sizes are unknown).
///
/// A stream yet to start reserves only slots: its bytes cannot be predicted,
/// and this stream's largest request can carry whole shared input buffers that
/// a later request of the same stream never adds again.
///
/// [`DEFAULT_WINDOW_REQUESTS`]: super::super::completion_mode::DEFAULT_WINDOW_REQUESTS
fn room_for_another(engine: &Engine, device: u64, held: usize, max_request_host: u64) -> bool {
    if device == 0 || max_request_host == 0 {
        return false;
    }
    let room = engine.resources.headroom();
    let reserve = FairReserve::new(room.streams, device, max_request_host);
    let (Some(slots), Some(host), Some(device)) = (
        reserve.requests.checked_add(1),
        reserve.host_bytes.checked_add(max_request_host),
        (held as u64)
            .checked_add(1)
            .and_then(|requests| requests.checked_mul(device))
            .and_then(|own| own.checked_add(reserve.device_bytes)),
    ) else {
        return false;
    };
    room.requests >= slots && room.host_bytes >= host && room.device_bytes >= device
}

/// Shared capacity a growing window leaves free; see [`room_for_another`].
#[derive(Debug, PartialEq, Eq)]
struct FairReserve {
    requests: u64,
    host_bytes: u64,
    device_bytes: u64,
}
impl FairReserve {
    /// `streams` includes this stream; saturating values never permit growth.
    fn new(streams: u64, device: u64, max_request_host: u64) -> Self {
        let base = super::super::completion_mode::DEFAULT_WINDOW_REQUESTS as u64;
        let others = streams.saturating_sub(1);
        Self {
            requests: others.saturating_add(1).saturating_mul(base),
            host_bytes: others.saturating_mul(max_request_host),
            device_bytes: others.saturating_mul(base).saturating_mul(device),
        }
    }
}

#[cfg(all(test, any(feature = "cpu", feature = "metal")))]
#[path = "window_tests.rs"]
mod tests;
