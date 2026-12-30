//! Bounded filter/project execution and shared SQL device admission.
use ::datafusion::{
    common::{
        DataFusionError, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::TaskContext,
    physical_expr::PhysicalExpr,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        ReplaceChildrenOptions, SendableRecordBatchStream,
        execution_plan::has_same_children_properties,
        metrics::{ExecutionPlanMetricsSet, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use futures::{FutureExt, StreamExt, TryStreamExt};
use std::{
    cell::Cell,
    fmt,
    panic::AssertUnwindSafe,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::Semaphore;

use super::{
    Unsupported,
    fragment::{Fragment, Region},
    observation::{Observation, ObservationCache},
    resources::{RequestLease, SharedResources, StreamLease},
};
use crate::Executor;

/// A placed node's registration of the memory sources it holds.
pub(crate) type Borrowed = OnceLock<super::resources::BorrowedSources>;

/// An adapter instance serializes its device requests across partitions/queries.
/// The permit belongs to the blocking worker through completion, even after drop.
#[derive(Clone)]
pub(crate) struct Engine {
    pub(crate) aggregate_completion: super::AggregateCompletionMode,
    pub(crate) aggregate_window_requests: usize,
    /// Global aggregates gather source batches into requests of at least this
    /// many rows; 0 (default) keeps one request per source batch.
    pub(crate) aggregate_request_rows: usize,
    pub(crate) batch_policy: Option<super::BatchPolicy>,
    pub(crate) profiling_mode: super::ProfilingMode,
    pub(crate) stage_graph_limit: usize,
    pub(crate) trace: Option<crate::trace::TraceContext>,
    pub(crate) executor: Executor,
    /// Where filter/projection fragments with row-proportional output run.
    /// Global aggregates are unaffected.
    pub(crate) row_fragments: super::Placement,
    /// Where single-key GROUP BY regions run (CPU by default until GB4).
    pub(crate) group_aggregates: super::Placement,
    /// Where eligible inner hash joins run (CPU by default).
    pub(crate) joins: super::Placement,
    /// Evaluate GROUP BY keys, arguments and filters inside the hash kernel
    /// (default) instead of as separate expression and selection kernels.
    pub(crate) group_fusion: bool,
    /// Fragments whose proven input row bound is below this stay on CPU.
    /// Zero (default) places every eligible fragment.
    pub(crate) min_device_rows: u64,
    /// Keep a GROUP BY on CPU when its proven groups bound exceeds this;
    /// 0 places every size.
    pub(crate) max_device_groups: u64,
    /// Rows per group of the input bound that place a GROUP BY over
    /// `max_device_groups` anyway (up to the table cap); 0: never.
    pub(crate) large_group_rows: u64,
    /// Place `HashJoinExec(Partitioned)` joins (G7); `CollectLeft` joins are
    /// placed either way.
    pub(crate) partitioned_joins: bool,
    /// Place `Partitioned` semi and anti joins even when `partitioned_joins`
    /// keeps the others on CPU.
    pub(crate) partitioned_semi_joins: bool,
    pub(crate) scan_semi_joins: bool,
    /// Place GROUP BY regions and inner hash joins by estimated cost instead
    /// of `min_device_rows`, `max_device_groups`, `large_group_rows` and
    /// `partitioned_joins` (see [`super::CostModel`]).
    pub(crate) cost_model: Option<super::CostModel>,
    /// CPU filter staging threshold used by the alternative aggregate cost.
    pub(crate) filter_order_rows: u64,
    /// Rows of a table from which an aggregate over its joins with small ones
    /// is one node, on the device or the CPU; 0: never.
    pub(crate) star_rows: u64,
    /// Evaluate chains of device joins as row IDs, materializing columns
    /// only for the rows the top emits (`docs/experiments/tpch-g9-join-chains.md`).
    pub(crate) join_chains: bool,
    pub(crate) gate: Arc<Semaphore>,
    /// One device stream per gate permit; see [`super::resources::Lanes`].
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) lanes: Arc<super::resources::Lanes>,
    pub(crate) resources: SharedResources,
    /// Cross-query upload reuse for windowed global aggregates; opt-in.
    pub(crate) input_cache: Option<super::InputCache>,
    /// Snapshot dictionaries of string columns (B4), shared by every plan
    /// this engine places.
    pub(crate) dictionaries: Arc<super::dictionary::DictionaryCache>,
    pub(crate) join_build_cache: Arc<super::join::BuildCache>,
    pub(crate) resident_build_cache: Option<super::JoinBuildCache>,
}
impl Engine {
    /// Whether [`AdapterOptions::with_max_device_groups`](super::AdapterOptions::with_max_device_groups)
    /// keeps a GROUP BY with this proven groups bound on CPU.
    /// The groups bound past which compiling a GROUP BY may stop early: it
    /// would stay on CPU whatever its input bound ([`Self::too_many_groups`]).
    pub(crate) fn compile_groups(&self) -> u64 {
        if self.cost_model.is_some() {
            u64::from(crate::MAX_GROUPS)
        } else if self.max_device_groups != 0 && self.large_group_rows != 0 {
            self.max_device_groups.max(u64::from(crate::MAX_GROUPS))
        } else {
            self.max_device_groups
        }
    }
    /// A bound over the limit still goes to the device when the table cap
    /// holds it and the input bound has `large_group_rows` rows per group.
    /// With a cost model, only the table cap applies here.
    pub(crate) fn too_many_groups(&self, groups: u64, rows: u64) -> bool {
        if self.cost_model.is_some() {
            return groups > u64::from(crate::MAX_GROUPS);
        }
        too_many_groups(self.max_device_groups, self.large_group_rows, groups, rows)
    }
    /// Register the memory sources under `plan`, which the calling node
    /// holds, as borrowed once per node; see
    /// [`SharedResources::borrow_sources`].
    pub(crate) fn borrow_sources(&self, cell: &Borrowed, plan: &Arc<dyn ExecutionPlan>) {
        cell.get_or_init(|| self.resources.borrow_sources(plan));
    }
    /// One device request at a time: a test holding the gate's only permit
    /// parks every other request at the gate.
    #[cfg(all(test, any(feature = "cpu", feature = "metal")))]
    pub(crate) fn serial(executor: Executor) -> Self {
        Self::with_resources(
            executor,
            SharedResources::new(super::SharedLimits {
                max_device_requests: 1,
                ..Default::default()
            }),
        )
    }
    pub(crate) fn with_resources(executor: Executor, resources: SharedResources) -> Self {
        Self {
            aggregate_completion: super::AggregateCompletionMode::PerBatch,
            aggregate_window_requests: super::completion_mode::DEFAULT_WINDOW_REQUESTS,
            aggregate_request_rows: 0,
            batch_policy: None,
            profiling_mode: super::ProfilingMode::Off,
            stage_graph_limit: 0,
            trace: None,
            executor,
            row_fragments: super::Placement::Device,
            group_aggregates: super::Placement::Cpu,
            joins: super::Placement::Cpu,
            group_fusion: true,
            min_device_rows: 0,
            max_device_groups: 0,
            large_group_rows: 0,
            partitioned_joins: true,
            partitioned_semi_joins: false,
            scan_semi_joins: true,
            cost_model: None,
            filter_order_rows: 0,
            star_rows: 0,
            join_chains: true,
            gate: resources.gate(),
            lanes: resources.lanes(),
            resources,
            input_cache: None,
            dictionaries: Default::default(),
            join_build_cache: Default::default(),
            resident_build_cache: None,
        }
    }
    #[cfg(all(test, any(feature = "cpu", feature = "metal")))]
    pub(crate) async fn run<T, F>(
        self: &Arc<Self>,
        batch: arrow_array::RecordBatch,
        scratch: u64,
        canceled: Arc<AtomicBool>,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&Executor, &arrow_array::RecordBatch, &mut RequestLease) -> Result<T>
            + Send
            + 'static,
    {
        let work =
            async move |executor: &Executor, batch: &_, lease: &mut _| work(executor, batch, lease);
        self.run_observed(batch, scratch, canceled, None, work)
            .await
    }
    pub(crate) async fn run_observed<T, F>(
        self: &Arc<Self>,
        batch: arrow_array::RecordBatch,
        scratch: u64,
        canceled: Arc<AtomicBool>,
        observation: Option<Arc<Observation>>,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: AsyncFnOnce(&Executor, &arrow_array::RecordBatch, &mut RequestLease) -> Result<T>
            + Send
            + 'static,
    {
        self.run_retained(
            (batch, Vec::new()),
            scratch,
            canceled,
            observation,
            async move |executor, batch, _, lease| work(executor, batch, lease).await,
        )
        .await
    }

    /// `work` may wait for the device without blocking its thread, which a
    /// browser does not allow. Elsewhere it has a blocking thread to itself.
    pub(crate) async fn run_retained<T, F>(
        self: &Arc<Self>,
        (batch, sources): (arrow_array::RecordBatch, Vec<arrow_array::RecordBatch>),
        scratch: u64,
        canceled: Arc<AtomicBool>,
        observation: Option<Arc<Observation>>,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: AsyncFnOnce(
                &Executor,
                &arrow_array::RecordBatch,
                &[arrow_array::RecordBatch],
                &mut RequestLease,
            ) -> Result<T>
            + Send
            + 'static,
    {
        let request = self.trace.as_ref().map(|context| {
            context.request(
                observation.as_ref().map(|o| o.partition),
                observation.as_ref().map(|o| o.fragment.as_str()),
                crate::trace_source!(),
            )
        });
        let request_context = request.as_ref().map(|span| span.context());
        if let Some(o) = &observation {
            o.workspace(scratch);
        }
        let failure = |e| {
            if let Some(o) = &observation {
                o.add("request_errors", 1);
            }
            e
        };
        if let Some(policy) = self.batch_policy {
            policy
                .check(batch.num_rows())
                .map_err(|e| failure(DataFusionError::External(Box::new(e))))?;
        }
        let lease = self
            .resources
            .request_with_sources(&batch, &sources, scratch)
            .map_err(failure)?;
        let queue_trace = request_context
            .as_ref()
            .map(|c| c.span_with_source("设备准入排队", crate::trace_source!()));
        let queue_timer = observation.as_ref().map(|o| o.queue.timer());
        let permit = self
            .gate
            .clone()
            .acquire_owned()
            .await
            .map_err(execution)
            .map_err(failure)?;
        drop(queue_timer);
        drop(queue_trace);
        let engine = self.clone();
        let worker_observation = observation.clone();
        // Neither ends early when its awaiting stream is dropped.
        #[cfg(target_arch = "wasm32")]
        let worker = {
            let (done, outcome) = tokio::sync::oneshot::channel();
            wasm_bindgen_futures::spawn_local(async move {
                let _request = request;
                let _permit = permit;
                let outcome = engine
                    .attempt(
                        (batch, sources),
                        lease,
                        &canceled,
                        worker_observation.as_ref(),
                        work,
                    )
                    .await;
                let _ = done.send(outcome);
            });
            outcome
        };
        #[cfg(not(target_arch = "wasm32"))]
        let worker = tokio::task::spawn_blocking(move || {
            let _request = request; // worker retains request lineage after caller cancellation
            let worker_trace = request_context
                .as_ref()
                .map(|c| c.thread_span("阻塞执行工作线程", crate::trace_source!()));
            let _trace_entered = worker_trace.as_ref().map(|s| s.context().enter());
            let _permit = permit;
            // Dropped before the permit: the lane is free again first.
            let lane = engine.lanes.take();
            lane.run(|| {
                cubecl::future::block_on(engine.attempt(
                    (batch, sources),
                    lease,
                    &canceled,
                    worker_observation.as_ref(),
                    work,
                ))
            })
        });
        worker.await.map_err(execution).map_err(failure)?
    }

    /// One admitted request, on the current device stream. Its reservations
    /// are held until the device has finished with it.
    async fn attempt<T, F>(
        &self,
        (batch, sources): (arrow_array::RecordBatch, Vec<arrow_array::RecordBatch>),
        mut lease: RequestLease,
        canceled: &AtomicBool,
        observation: Option<&Arc<Observation>>,
        work: F,
    ) -> Result<T>
    where
        F: AsyncFnOnce(
            &Executor,
            &arrow_array::RecordBatch,
            &[arrow_array::RecordBatch],
            &mut RequestLease,
        ) -> Result<T>,
    {
        let outcome = async {
            self.resources.ensure_healthy()?;
            if canceled.load(Ordering::Acquire) {
                return Err(execution("cancelled before submission"));
            }
            let _observed = observation.map(|o| o.worker(&self.executor));
            let result = AssertUnwindSafe(work(&self.executor, &batch, &sources, &mut lease))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| Err(execution("blocking device worker panicked")));
            if result.is_err() {
                // Retain admission/reservations until submitted backend work is
                // drained, including errors/panics during upload or submission.
                let _drain_trace = crate::trace::scope!("错误路径排空");
                let drained = AssertUnwindSafe(async { self.executor.client.sync().await })
                    .catch_unwind()
                    .await;
                if !matches!(drained, Ok(Ok(()))) {
                    self.resources.poison();
                    return Err(execution("backend drain failed; resource group poisoned"));
                }
            }
            if result.is_ok() {
                lease.complete();
            }
            result
        }
        .await;
        if let Some(o) = observation {
            o.add(
                if outcome.is_ok() {
                    "requests_completed"
                } else {
                    "request_errors"
                },
                1,
            );
        }
        outcome
    }
    /// Requests are admitted before they are retained while polling the child.
    /// The worker owns every lease and one device permit through drain,
    /// including when its awaiting stream is dropped.
    pub(crate) async fn run_window<T, F, B: Send + 'static>(
        self: &Arc<Self>,
        mut requests: Vec<(B, RequestLease)>,
        canceled: Arc<AtomicBool>,
        observation: Arc<Observation>,
        work: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: AsyncFnOnce(&Executor, &mut [(B, RequestLease)]) -> Result<T> + Send + 'static,
    {
        debug_assert!(!requests.is_empty() && requests.len() <= super::MAX_WINDOW_REQUESTS);
        let request = self.trace.as_ref().map(|context| {
            context.request(
                Some(observation.partition),
                Some(observation.fragment.as_str()),
                crate::trace_source!(),
            )
        });
        let context = request.as_ref().map(|s| s.context());
        let queue_trace = context
            .as_ref()
            .map(|c| c.span_with_source("窗口设备准入排队", crate::trace_source!()));
        let queue_timer = observation.queue.timer();
        let permit = self.gate.clone().acquire_owned().await.map_err(execution)?;
        drop(queue_timer);
        drop(queue_trace);
        let engine = self.clone();
        // Neither ends early when its awaiting stream is dropped.
        #[cfg(target_arch = "wasm32")]
        let worker = {
            let (done, outcome) = tokio::sync::oneshot::channel();
            wasm_bindgen_futures::spawn_local(async move {
                let _request = request;
                let _permit = permit;
                let outcome = engine.attempt_window(&mut requests, &canceled, &observation, work);
                let _ = done.send(outcome.await);
            });
            outcome
        };
        #[cfg(not(target_arch = "wasm32"))]
        let worker = tokio::task::spawn_blocking(move || {
            let _request = request;
            let worker = context
                .as_ref()
                .map(|c| c.thread_span("有界聚合窗口工作线程", crate::trace_source!()));
            let _entered = worker.as_ref().map(|s| s.context().enter());
            let _permit = permit;
            // Dropped before the permit: the lane is free again first.
            let lane = engine.lanes.take();
            lane.run(|| {
                cubecl::future::block_on(engine.attempt_window(
                    &mut requests,
                    &canceled,
                    &observation,
                    work,
                ))
            })
        });
        worker.await.map_err(execution)?
    }

    /// The requests of one admitted window, on the current device stream.
    async fn attempt_window<T, F, B>(
        &self,
        requests: &mut [(B, RequestLease)],
        canceled: &AtomicBool,
        observation: &Arc<Observation>,
        work: F,
    ) -> Result<T>
    where
        F: AsyncFnOnce(&Executor, &mut [(B, RequestLease)]) -> Result<T>,
    {
        let outcome = async {
            self.resources.ensure_healthy()?;
            if canceled.load(Ordering::Acquire) {
                return Err(execution("cancelled before window submission"));
            }
            let _observed = observation.worker(&self.executor);
            let result = AssertUnwindSafe(work(&self.executor, requests))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| Err(execution("blocking window worker panicked")));
            if result.is_err() {
                let _drain = crate::trace::scope!("窗口错误路径排空");
                let drained = AssertUnwindSafe(async { self.executor.client.sync().await })
                    .catch_unwind()
                    .await;
                if !matches!(drained, Ok(Ok(()))) {
                    self.resources.poison();
                    return Err(execution("backend drain failed; resource group poisoned"));
                }
            }
            if result.is_ok() {
                for (_, lease) in requests.iter_mut() {
                    lease.complete();
                }
            }
            result
        }
        .await;
        let (counter, n) = match outcome {
            Ok(_) => ("requests_completed", requests.len() as u64),
            Err(_) => ("request_errors", 1),
        };
        observation.add(counter, n);
        outcome
    }
}
impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("cube_size", &self.executor.cube_size())
            .field("budget", &self.executor.budget())
            .field("shared_resources", &self.resources)
            .field("host_timeline", &self.trace.is_some())
            .field("input_cache", &self.input_cache)
            .field("join_build_cache", &self.resident_build_cache)
            .finish()
    }
}
pub(crate) fn execution(error: impl fmt::Display) -> DataFusionError {
    DataFusionError::Execution(format!("Cuberel: {error}"))
}
/// A bounded SQL filter/project fragment on one explicitly selected executor.
/// Its output schema/properties come from the equivalent DataFusion region.
#[derive(Debug)]
pub struct CubeExec {
    pub(crate) input: Arc<dyn ExecutionPlan>,
    pub(crate) region: Region,
    pub(crate) id: String,
    pub(crate) fragment: Arc<Fragment>,
    pub(crate) engine: Arc<Engine>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    observations: ObservationCache,
    borrowed: Borrowed,
}
impl CubeExec {
    /// Diagnostic copies accumulated by this physical plan, across executions.
    pub fn captured_stage_graphs(&self) -> Vec<super::CapturedPartition> {
        super::capture::snapshot(&self.observations)
    }
    /// Original DataFusion region, including its input subtree.
    pub fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.region.root().clone()
    }

    pub(crate) fn fragment_filters(&self) -> usize {
        self.fragment.filter_count
    }
    pub(crate) fn try_new(
        region: Arc<dyn ExecutionPlan>,
        engine: Arc<Engine>,
    ) -> std::result::Result<Self, Unsupported> {
        let (region, fragment) = Region::discover_with(region, Some(&engine.dictionaries))?;
        fragment.supported_by(&engine.executor)?;
        Ok(Self {
            input: region.input.clone(),
            properties: region.root().properties().clone(),
            region,
            fragment: Arc::new(fragment),
            engine,
            metrics: ExecutionPlanMetricsSet::new(),
            observations: Default::default(),
            id: "root".into(),
            borrowed: Default::default(),
        })
    }
}
impl DisplayAs for CubeExec {
    fn fmt_as(&self, _kind: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CubeExec: filter={}, filters={}, outputs={}, nodes={}, boundary=[{}], semantic_profile=df55-i32-v1, max_in_flight=1, fragment_id={}, device={}, per_batch_estimate=runtime, shared_limits={:?}, batch_policy={:?}, aggregate_readback={:?}, aggregate_reduction={:?}, input_upload={:?}, input_validity={:?}, profiling={:?}, stage_graph_capture_limit={}, host_timeline={}",
            self.fragment.filter_count != 0,
            self.fragment.filter_count,
            self.schema().fields().len(),
            self.region.nodes.len(),
            self.region.boundary,
            self.id,
            self.engine.executor.client.name(),
            self.engine.resources.limits(),
            self.engine.batch_policy,
            self.engine.executor.aggregate_readback_mode(),
            self.engine.executor.aggregate_reduction_mode(),
            self.engine.executor.input_upload_mode(),
            self.engine.executor.input_validity_mode(),
            self.engine.profiling_mode,
            self.engine.stage_graph_limit,
            self.engine.trace.is_some()
        )
    }
}
impl ExecutionPlan for CubeExec {
    fn name(&self) -> &'static str {
        "CubeExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for root in &self.fragment.roots {
            if f(root)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }
    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(execution("CubeExec needs one child"));
        }
        let input = children.remove(0);
        if input.schema() != self.input.schema() {
            return Err(execution("replacement child schema changed"));
        }
        let region = self.region.rebuild(input)?;
        let mut rebuilt = Self::try_new(region, self.engine.clone()).map_err(execution)?;
        rebuilt.id = self.id.clone();
        Ok(Arc::new(rebuilt))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.execute_stream(partition, context, None, None)
    }
}

impl CubeExec {
    /// Run every partition and leave the rows in device memory, which the
    /// caller then holds: [`SharedLimits`](super::SharedLimits) no longer count
    /// it. `None` when the operator reads some output from its input on the
    /// host, as it does for types other than Int32, Float32 and Boolean.
    pub async fn collect_on_device(
        &self,
        context: Arc<TaskContext>,
    ) -> Result<Option<Vec<super::DeviceRows>>> {
        if self.fragment.passthrough.iter().any(Option::is_some) {
            return Ok(None);
        }
        let sink = super::device_rows::DeviceSink::default();
        for partition in 0..self.properties.output_partitioning().partition_count() {
            let sink = Some(sink.clone());
            let mut stream = self.execute_stream(partition, context.clone(), None, sink)?;
            while let Some(batch) = stream.next().await {
                if batch?.num_rows() != 0 {
                    return Err(execution("rows that did not stay on the device"));
                }
            }
        }
        let mut rows = sink.lock().map_err(execution)?;
        Ok(Some(std::mem::take(&mut *rows)))
    }

    /// Only the join's private input may request selection IDs in place
    /// of decimals. The ExecutionPlan stream always has its public schema.
    pub(crate) fn execute_stream(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
        late: Option<(arrow_schema::SchemaRef, u32)>,
        keep: Option<super::device_rows::DeviceSink>,
    ) -> Result<SendableRecordBatchStream> {
        let reuse = context
            .session_config()
            .get_extension::<super::join::FilterReuse>()
            .filter(|r| r.matches(self));
        self.engine.borrow_sources(&self.borrowed, &self.input);
        let stream = self.input.execute(partition, context)?;
        let observation = Observation::cached(
            &self.observations,
            &self.metrics,
            partition,
            self.engine.profiling_mode,
            self.engine.stage_graph_limit,
            &self.id,
        );
        let state = StreamState {
            input: stream,
            engine: self.engine.clone(),
            fragment: self.fragment.clone(),
            cancellation: CancelOnDrop(Arc::new(AtomicBool::new(false))),
            batch: 0,
            partition,
            fragment_id: self.id.clone(),
            observation: observation.clone(),
            lease: None,
            held: None,
            late: late.clone(),
            keep,
            sparse: None,
            cache_inputs: self.input.fetch().is_none()
                && self
                    .input
                    .downcast_ref::<::datafusion::datasource::source::DataSourceExec>()
                    .is_some_and(|p| {
                        p.data_source()
                            .downcast_ref::<::datafusion::datasource::memory::MemorySourceConfig>()
                            .is_some()
                    }),
            snapshot_filter: self.fragment.filter_count == 1
                && self.fragment.passthrough.iter().all(Option::is_some)
                && self
                    .input
                    .downcast_ref::<::datafusion::datasource::source::DataSourceExec>()
                    .is_some_and(|p| {
                        p.data_source()
                            .downcast_ref::<::datafusion::datasource::memory::MemorySourceConfig>()
                            .is_some_and(|m| m.partitions().len() == 1)
                    }),
        };
        let stream = futures::stream::try_unfold(state, |mut state| async move {
            if state.lease.is_none() {
                state.lease = Some(
                    state
                        .engine
                        .resources
                        .stream(state.fragment.outputs())
                        .map_err(|e| {
                            DataFusionError::Context(
                                format!(
                                    "Cuberel fragment={} partition={}",
                                    state.fragment_id, state.partition
                                ),
                                Box::new(e),
                            )
                        })?,
                );
            }
            let result: Result<Option<arrow_array::RecordBatch>> = async {
                let Some((batch, sources, pin)) = state.next_request().await? else {
                    return Ok(None);
                };
                state.observation.input(batch.num_rows());
                let scratch = state.fragment.workspace(batch.num_rows())?;
                let input_rows = batch.num_rows();
                let fragment = state.fragment.clone();
                let cancelled = state.cancellation.0.clone();
                let worker_observation = state.observation.clone();
                let late = state.late.clone();
                let keep = state.keep.clone();
                let cached = state.engine.input_cache.clone().zip(pin);
                if let Some((_, base)) = &mut state.late {
                    // The snapshot check bounded the entire partition by u32::MAX.
                    *base += batch.num_rows() as u32;
                }
                let result = state
                    .engine
                    .run_retained(
                        (batch, sources),
                        scratch,
                        cancelled,
                        Some(state.observation.clone()),
                        async move |executor, batch, sources, lease| {
                            fragment
                                .run(
                                    executor,
                                    batch,
                                    sources,
                                    lease,
                                    &worker_observation,
                                    late,
                                    cached,
                                    keep,
                                )
                                .await
                        },
                    )
                    .await?;
                if state.snapshot_filter {
                    state.sparse = Some(
                        state.sparse.unwrap_or(true)
                            && result.num_rows().saturating_mul(32) <= input_rows,
                    );
                }
                state.batch += 1;
                Ok(Some(result))
            }
            .await;
            match result {
                Ok(Some(result)) => Ok(Some((result, state))),
                Ok(None) => {
                    state.lease.as_mut().unwrap().finish(false);
                    Ok(None)
                }
                Err(e) => {
                    state.lease.as_mut().unwrap().finish(true);
                    Err(DataFusionError::Context(
                        format!(
                            "Cuberel fragment={} partition={} batch={}",
                            state.fragment_id, state.partition, state.batch
                        ),
                        Box::new(e),
                    ))
                }
            }
        });
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            late.map_or_else(|| self.schema(), |(schema, _)| schema),
            stream,
        ));
        let stream = match reuse {
            Some(reuse) => reuse.stream(partition, stream, observation.clone()),
            None => stream,
        };
        Ok(observation.stream(stream))
    }
}
pub(crate) struct CancelOnDrop(pub(crate) Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}
struct StreamState {
    input: SendableRecordBatchStream,
    engine: Arc<Engine>,
    fragment: Arc<Fragment>,
    cancellation: CancelOnDrop,
    partition: usize,
    fragment_id: String,
    batch: usize,
    observation: Arc<Observation>,
    lease: Option<StreamLease>,
    /// An input batch read ahead that did not fit the previous request.
    held: Option<arrow_array::RecordBatch>,
    late: Option<(arrow_schema::SchemaRef, u32)>,
    keep: Option<super::device_rows::DeviceSink>,
    // Once a request exceeds 1/32 selectivity, keep the ordinary size for
    // the remainder of the partition. No source batch is split.
    sparse: Option<bool>,
    snapshot_filter: bool,
    cache_inputs: bool,
}

/// See [`Engine::too_many_groups`].
fn too_many_groups(max_groups: u64, large_group_rows: u64, groups: u64, rows: u64) -> bool {
    if max_groups == 0 || groups <= max_groups {
        return false;
    }
    !(large_group_rows != 0
        && groups <= u64::from(crate::MAX_GROUPS)
        && rows >= groups.saturating_mul(large_group_rows))
}

/// Rows a pass-through fragment request gathers from its input batches.
const PASSTHROUGH_REQUEST_ROWS: usize = 1 << 18;

/// Grow only when the existing host workspace estimate fits within a
/// quarter of the currently available host budget. Admission still checks
/// retained buffers and device estimates before upload.
fn gathered_limit(
    requested: usize,
    policy: Option<super::BatchPolicy>,
    host_bytes: u64,
    workspace: impl Fn(usize) -> Option<u64>,
) -> usize {
    let mut capped = policy.map_or(requested, |p| p.max_request_rows().min(requested));
    while capped > PASSTHROUGH_REQUEST_ROWS
        && workspace(capped).is_none_or(|bytes| bytes > host_bytes / 4)
    {
        capped = (capped / 2).max(PASSTHROUGH_REQUEST_ROWS);
    }
    capped
}

/// Halve `rows`, not below `floor`, while one request of that many rows
/// would not fit `host_bytes` at all. Host bytes retained downstream (a CPU
/// join collecting a device filter's output, say) are not known when the
/// plan is placed; a request that shrinks instead of failing admission then
/// changes nothing when the room is there.
pub(crate) fn fit_rows(
    mut rows: usize,
    floor: usize,
    host_bytes: u64,
    workspace: impl Fn(usize) -> Option<u64>,
) -> usize {
    while rows > floor && workspace(rows).is_none_or(|bytes| bytes > host_bytes) {
        rows = (rows / 2).max(floor);
    }
    rows
}

#[cfg(test)]
mod gathered_tests {
    use super::{
        Admission, Budget, PASSTHROUGH_REQUEST_ROWS, fit_rows, gathered_limit, too_many_groups,
    };
    use crate::datafusion::{BatchPolicy, SharedLimits};
    #[test]
    fn large_group_bounds_need_rows_per_group() {
        let (max, cap) = (1 << 20, u64::from(crate::MAX_GROUPS));
        // No limit, or within it.
        assert!(!too_many_groups(0, 0, cap * 2, 0));
        assert!(!too_many_groups(max, 0, max, 0));
        // Over it: only with enough rows per group, and within the table cap.
        let groups = 2_000_001;
        assert!(too_many_groups(max, 0, groups, 60_000_000));
        assert!(too_many_groups(max, 8, groups, 8_000_000));
        assert!(!too_many_groups(max, 8, groups, 60_000_000));
        assert!(!too_many_groups(max, 8, groups, groups * 8));
        assert!(too_many_groups(max, 8, cap + 1, u64::MAX));
    }
    #[test]
    fn budget_takes_only_what_fits() {
        let budget = Budget::new(SharedLimits {
            max_streams: 10,
            max_host_bytes: 100,
            max_device_bytes: 50,
            ..Default::default()
        });
        let need = |streams, host_bytes| Admission {
            streams,
            host_bytes,
            device_bytes: 0,
        };
        let table = |device_bytes| Admission {
            device_bytes,
            ..need(0, 0)
        };
        assert!(budget.take(table(30)));
        assert!(!budget.take(table(21)));
        assert!(budget.take(table(20)));
        assert!(budget.take(need(8, 60)));
        // Neither resource is taken when one does not fit.
        assert!(!budget.take(need(3, 10)));
        assert!(!budget.take(need(1, 41)));
        assert!(budget.take(need(2, 40)));
        assert!(!budget.take(need(1, 0)));
        assert!(budget.take(need(0, 0)));
    }
    #[test]
    fn requests_shrink_only_when_they_would_not_fit() {
        let rows = PASSTHROUGH_REQUEST_ROWS;
        assert_eq!(fit_rows(rows, 8192, rows as u64, |n| Some(n as u64)), rows);
        assert_eq!(
            fit_rows(rows, 8192, rows as u64 - 1, |n| Some(n as u64)),
            rows / 2
        );
        assert_eq!(fit_rows(rows, 8192, 0, |n| Some(n as u64)), 8192);
        assert_eq!(fit_rows(rows, 8192, u64::MAX, |_| None), 8192);
        assert_eq!(fit_rows(4096, 8192, 0, |n| Some(n as u64)), 4096);
    }
    #[test]
    fn sparse_requests_respect_explicit_limits_and_host_headroom() {
        let wide = 1 << 20;
        assert_eq!(
            gathered_limit(wide, None, 4 * wide as u64, |n| Some(n as u64)),
            wide
        );
        assert_eq!(
            gathered_limit(wide, None, 4 * wide as u64 - 1, |n| Some(n as u64)),
            wide / 2
        );
        assert_eq!(
            gathered_limit(wide, None, u64::MAX, |_| None),
            PASSTHROUGH_REQUEST_ROWS
        );
        let policy = BatchPolicy::new(8192, 8192).unwrap();
        assert_eq!(gathered_limit(wide, Some(policy), 0, |_| None), 8192);
        let policy = BatchPolicy::new(8192, 1 << 19).unwrap();
        assert_eq!(
            gathered_limit(wide, Some(policy), u64::MAX, |_| Some(0)),
            1 << 19
        );
    }
}

impl StreamState {
    fn pin_input(
        &self,
        batches: &[arrow_array::RecordBatch],
    ) -> Option<super::input_cache::Pinned> {
        if !self.cache_inputs || self.engine.input_cache.is_none() {
            return None;
        }
        self.fragment.pin_input(&self.engine.executor, batches)
    }
    /// The next request: one input batch, or for fragments with pass-through
    /// outputs (G1), consecutive input batches concatenated up to
    /// [`PASSTHROUGH_REQUEST_ROWS`] (and the batch policy's request ceiling).
    /// Their device work is a predicate over a few columns, so the per-request
    /// round trip dominates at the source's batch size.
    async fn next_request(
        &mut self,
    ) -> Result<
        Option<(
            arrow_array::RecordBatch,
            Vec<arrow_array::RecordBatch>,
            Option<super::input_cache::Pinned>,
        )>,
    > {
        let first = match self.held.take() {
            Some(batch) => batch,
            None => match self.input.try_next().await? {
                Some(batch) => self.fragment.with_codes(batch, &self.observation)?,
                None => return Ok(None),
            },
        };
        if !self.fragment.coalesces() {
            let pin = self.pin_input(std::slice::from_ref(&first));
            return Ok(Some((first, Vec::new(), pin)));
        }
        let sparse = self.snapshot_filter && self.sparse == Some(true);
        let requested = if sparse {
            1 << 20
        } else {
            PASSTHROUGH_REQUEST_ROWS
        };
        let host_bytes = self.engine.resources.headroom().host_bytes;
        let limit = fit_rows(
            gathered_limit(requested, self.engine.batch_policy, host_bytes, |rows| {
                self.fragment.workspace(rows).ok()
            }),
            first.num_rows(),
            host_bytes,
            |rows| self.fragment.workspace(rows).ok(),
        );
        if limit > PASSTHROUGH_REQUEST_ROWS {
            self.observation.add("sparse_filter_requests", 1);
        }
        let mut rows = first.num_rows();
        let mut batches = vec![first];
        while rows < limit {
            let Some(batch) = self.input.try_next().await? else {
                break;
            };
            let batch = self.fragment.with_codes(batch, &self.observation)?;
            if rows + batch.num_rows() > limit {
                self.held = Some(batch);
                break;
            }
            rows += batch.num_rows();
            batches.push(batch);
        }
        let pin = self.pin_input(&batches);
        if batches.len() == 1 {
            return Ok(batches.pop().map(|batch| (batch, Vec::new(), pin)));
        }
        self.fragment
            .gather(batches, rows)
            .map(|(batch, sources)| Some((batch, sources, pin)))
    }
}

/// Place what `engine` supports on its device, except scalar joins that
/// `cache` already holds.
pub(crate) fn place(
    plan: Arc<dyn ExecutionPlan>,
    engine: &Arc<Engine>,
    cache: Option<&super::JoinResultCache>,
    capture: &mut super::profile::Capture,
) -> Result<Arc<dyn ExecutionPlan>> {
    let budget = Budget::new(engine.resources.limits());
    rewrite_at(plan, engine, cache, "root", &budget, capture)
}
fn rewrite_at(
    plan: Arc<dyn ExecutionPlan>,
    engine: &Arc<Engine>,
    cache: Option<&super::JoinResultCache>,
    id: &str,
    budget: &Budget,
    capture: &mut super::profile::Capture,
) -> Result<Arc<dyn ExecutionPlan>> {
    if plan.is::<super::CachedJoinResultExec>()
        || plan.is::<CubeExec>()
        || plan.is::<super::global::CubeAggregateExec>()
        || plan.is::<super::group::CubeGroupAggregateExec>()
        || plan.is::<super::join::CubeHashJoinExec>()
    {
        return Ok(plan);
    }
    if let Some(cache) = cache
        && let Some(cached) = super::result_cache::cached_scalar(&plan, cache)
    {
        return Ok(cached);
    }
    use ::datafusion::physical_plan::{
        aggregates::AggregateExec, filter::FilterExec, joins::HashJoinExec,
        projection::ProjectionExec,
    };
    let aggregate = plan.downcast_ref::<AggregateExec>();
    let grouped = aggregate.is_some_and(|agg| !agg.group_expr().is_true_no_grouping());
    let mut candidate = super::profile::Candidate::new(capture, id, plan.name(), budget);
    if engine.star_rows > 0
        && engine.group_aggregates != super::Placement::Cpu
        && let Some(region) = super::star::Region::new(&plan, engine.star_rows)
    {
        let root = region.root.clone();
        if let Ok(mut exec) = region.place(engine).inspect_err(|e| candidate.reject(e))
            && candidate.rows(
                Some(exec.plan.inspection.input_upper_bound),
                if engine.cost_model.is_some() {
                    0
                } else {
                    engine.min_device_rows
                },
            )
            && candidate.cost(exec.cost)
            && candidate.admit(exec.admission())
        {
            exec.id = id.into();
            let placed = rewrite_children(Arc::new(exec), engine, cache, id, budget, capture)?;
            return keep_hash_partitioning(&plan, placed);
        }
        // One node on the CPU too, which its joins are part of.
        return rewrite_children(root, engine, cache, id, budget, capture);
    }
    if grouped
        && candidate.enabled(engine.group_aggregates)
        && let Ok(mut exec) = super::group::CubeGroupAggregateExec::try_new(
            plan.clone(),
            engine.clone(),
            super::global::Prune {
                max_device_groups: engine.compile_groups(),
                cost: engine.cost_model.as_ref(),
                cached: engine.input_cache.is_some(),
                filter_order_rows: engine.filter_order_rows,
                device: None,
            },
        )
        .inspect_err(|e| candidate.reject(e))
        && candidate.rows(
            Some(exec.plan.inspection.input_upper_bound),
            if engine.cost_model.is_some() {
                0
            } else {
                engine.min_device_rows
            },
        )
        && candidate.groups(
            engine,
            exec.plan.groups_upper_bound,
            exec.plan.inspection.input_upper_bound,
        )
        && candidate.cost({
            // A fused lookup also replaces the join below; the model covers
            // a GROUP BY alone.
            let lookup = exec.fused_lookup();
            exec.cost = engine
                .cost_model
                .as_ref()
                .filter(|_| !lookup)
                .and_then(|m| {
                    m.group(
                        &exec.plan.input,
                        exec.plan.groups_upper_bound,
                        &exec.plan.workload(engine.input_cache.as_ref()),
                    )
                });
            exec.cost
        })
        && candidate.admit(exec.admission())
    {
        exec.id = id.into();
        let original_input = exec.children()[0].clone();
        let input = rewrite_at(
            original_input.clone(),
            engine,
            cache,
            &format!("{id}.0"),
            budget,
            capture,
        )?;
        let same = Arc::ptr_eq(&input, &original_input) && !exec.plan.needs_groups;
        let exec: Arc<dyn ExecutionPlan> = Arc::new(exec);
        let exec = if same {
            exec
        } else {
            with_children(exec, vec![input])?
        };
        return keep_hash_partitioning(&plan, exec);
    }
    if aggregate.is_some()
        && !grouped
        && let Ok(mut exec) = super::global::CubeAggregateExec::try_new(
            plan.clone(),
            engine.clone(),
            super::global::Prune {
                max_device_groups: 0,
                cost: engine.cost_model.as_ref(),
                cached: engine.input_cache.is_some(),
                filter_order_rows: engine.filter_order_rows,
                device: None,
            },
        )
        .inspect_err(|e| candidate.reject(e))
        // The cost model replaces the rows rule.
        && candidate.rows(
            Some(exec.plan.inspection.input_upper_bound),
            if engine.cost_model.is_some() { 0 } else { engine.min_device_rows },
        )
        && candidate.cost({
            exec.cost = engine.cost_model.as_ref().and_then(|m| {
                m.global(
                    &exec.plan.input,
                    exec.plan.snapshot.is_some(),
                    &exec.plan.global_workload(engine.input_cache.as_ref(), engine.filter_order_rows),
                )
            });
            exec.cost
        })
        && candidate.admit(exec.admission(engine))
    {
        exec.id = id.into();
        let original_input = exec.children()[0].clone();
        let input = rewrite_at(
            original_input.clone(),
            engine,
            cache,
            &format!("{id}.0"),
            budget,
            capture,
        )?;
        let same = Arc::ptr_eq(&input, &original_input) && !exec.plan.needs_groups;
        let exec = Arc::new(exec);
        return if same {
            Ok(exec)
        } else {
            with_children(exec, vec![input])
        };
    }
    if (plan.is::<FilterExec>() || plan.is::<ProjectionExec>())
        && candidate.enabled(engine.row_fragments)
        && let Ok(mut exec) =
            CubeExec::try_new(plan.clone(), engine.clone()).inspect_err(|e| candidate.reject(e))
        && candidate.rows(
            super::global::row_bound(&exec.input, 0).ok(),
            engine.min_device_rows,
        )
        && candidate.admit(exec.admission())
    {
        exec.id = id.into();
        let input = rewrite_at(
            exec.input.clone(),
            engine,
            cache,
            &format!("{id}.0"),
            budget,
            capture,
        )?;
        if Arc::ptr_eq(&input, &exec.input) {
            return Ok(Arc::new(exec));
        }
        let root = exec.region.rebuild(input)?;
        let mut rebuilt = CubeExec::try_new(root, engine.clone()).map_err(execution)?;
        rebuilt.region.boundary = exec.region.boundary;
        rebuilt.id = id.into();
        return Ok(Arc::new(rebuilt));
    }
    if plan.is::<HashJoinExec>()
        && candidate.enabled(engine.joins)
        && let Ok(mut exec) = super::join::CubeHashJoinExec::try_new(plan.clone(), engine.clone())
            .inspect_err(|e| candidate.reject(e))
        && candidate.cost({
            exec.cost = engine.cost_model.as_ref().and_then(|m| m.join(&plan));
            exec.cost
        })
        && candidate.admit(exec.admission())
    {
        exec.id = id.into();
        let originals: Vec<_> = exec.children().into_iter().cloned().collect();
        let phases = budget.phases(&plan);
        let children = originals
            .iter()
            .enumerate()
            .map(|(i, child)| {
                let _phase = phases.as_ref().map(|p| p.enter());
                rewrite_at(
                    child.clone(),
                    engine,
                    cache,
                    &format!("{id}.{i}"),
                    budget,
                    capture,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        drop(phases);
        let exec = Arc::new(exec);
        return if children
            .iter()
            .zip(&originals)
            .all(|(a, b)| Arc::ptr_eq(a, b))
        {
            Ok(exec)
        } else {
            with_children(exec, children)
        };
    }
    rewrite_children(plan, engine, cache, id, budget, capture)
}

/// `plan` with [`rewrite_at`] of each of its inputs.
fn rewrite_children(
    plan: Arc<dyn ExecutionPlan>,
    engine: &Arc<Engine>,
    cache: Option<&super::JoinResultCache>,
    id: &str,
    budget: &Budget,
    capture: &mut super::profile::Capture,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut index = 0;
    let phases = budget.phases(&plan);
    let plan = plan
        .map_children(|child| {
            let child_id = format!("{id}.{index}");
            index += 1;
            let _phase = phases.as_ref().map(|p| p.enter());
            rewrite_at(child, engine, cache, &child_id, budget, capture).map(Transformed::yes)
        })?
        .data;
    drop(phases);
    Ok(plan)
}
/// What a placed node holds at its peak, all its streams together, for
/// [`Budget`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Admission {
    /// Stream leases the node holds at once (one per output partition, plus
    /// a join's builds).
    pub(crate) streams: u64,
    /// Host workspace of the requests in flight, all streams together.
    pub(crate) host_bytes: u64,
    /// Tables of joins on the device. What requests and groups take there is
    /// left out.
    pub(crate) device_bytes: u64,
}
/// The shared streams, host workspace and join tables that the nodes placed in one plan
/// may hold at once. Placement takes from it top-down, and a node that does
/// not fit stays on CPU: a plan running alone then stays within the shared
/// limits instead of failing at admission. Plans running concurrently share
/// the limits; their admission still fails rather than waits.
pub(crate) struct Budget {
    streams: Cell<u64>,
    host_bytes: Cell<u64>,
    device_bytes: Cell<u64>,
}
impl Budget {
    pub(crate) fn new(limits: super::SharedLimits) -> Self {
        Self {
            streams: Cell::new(limits.max_streams),
            host_bytes: Cell::new(limits.max_host_bytes),
            device_bytes: Cell::new(limits.max_device_bytes),
        }
    }
    /// For a `CollectLeft` hash join: its build side is collected before any
    /// probe batch is read, so requests of the two sides never run at once.
    /// Each child rewritten inside [`Phases::enter`] starts from the host
    /// bytes left before the first; the join takes the most any of them did.
    /// Streams stay summed: a placed join holds its leases from `execute`.
    fn phases(&self, plan: &Arc<dyn ExecutionPlan>) -> Option<Phases<'_>> {
        use ::datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
        let join = plan.downcast_ref::<HashJoinExec>()?;
        (*join.partition_mode() == PartitionMode::CollectLeft).then(|| Phases {
            budget: self,
            start: self.host_bytes.get(),
            lowest: Cell::new(self.host_bytes.get()),
        })
    }
    pub(super) fn remaining(&self) -> Admission {
        Admission {
            streams: self.streams.get(),
            host_bytes: self.host_bytes.get(),
            device_bytes: self.device_bytes.get(),
        }
    }
    /// Take `need` when it fits what is left.
    pub(crate) fn take(&self, need: Admission) -> bool {
        let left = self.remaining();
        if need.streams > left.streams
            || need.host_bytes > left.host_bytes
            || need.device_bytes > left.device_bytes
        {
            return false;
        }
        self.streams.set(left.streams - need.streams);
        self.host_bytes.set(left.host_bytes - need.host_bytes);
        self.device_bytes.set(left.device_bytes - need.device_bytes);
        true
    }
}
/// Children of a join whose requests run in turn; see [`Budget::phases`].
struct Phases<'a> {
    budget: &'a Budget,
    start: u64,
    lowest: Cell<u64>,
}
impl Phases<'_> {
    /// Rewrite one child from the host bytes left before the first.
    fn enter(&self) -> Phase<'_> {
        self.budget.host_bytes.set(self.start);
        Phase(self)
    }
}
impl Drop for Phases<'_> {
    fn drop(&mut self) {
        self.budget.host_bytes.set(self.lowest.get());
    }
}
struct Phase<'a>(&'a Phases<'a>);
impl Drop for Phase<'_> {
    fn drop(&mut self) {
        let left = self.0.budget.host_bytes.get();
        self.0.lowest.set(self.0.lowest.get().min(left));
    }
}
impl CubeExec {
    /// One stream per partition, each with one request of up to
    /// [`PASSTHROUGH_REQUEST_ROWS`] rows in flight: its workspace, and for a
    /// fragment that gathers input batches into one request, the gathered
    /// copy of the input.
    fn admission(&self) -> Admission {
        let partitions = self.properties.partitioning.partition_count() as u64;
        let rows = super::global::row_bound(&self.input, 0)
            .map_or(PASSTHROUGH_REQUEST_ROWS as u64, |r| {
                r.min(PASSTHROUGH_REQUEST_ROWS as u64)
            });
        let gathered = if self.fragment.coalesces() {
            rows.saturating_mul(row_bytes(&self.input.schema()))
        } else {
            0
        };
        Admission {
            streams: partitions,
            host_bytes: self
                .fragment
                .workspace(rows as usize)
                .unwrap_or(u64::MAX)
                .saturating_add(gathered)
                .saturating_mul(partitions),
            device_bytes: 0,
        }
    }
}
/// Bytes per row of `schema`'s columns: fixed widths, 32 bytes for a
/// variable-width value (a view plus some data), and a validity bit rounded
/// up to a byte.
fn row_bytes(schema: &arrow_schema::Schema) -> u64 {
    schema
        .fields()
        .iter()
        .map(|f| f.data_type().primitive_width().map_or(32, |w| w as u64) + 1)
        .sum()
}

/// `replacement` with `original`'s hash partitioning. A device GROUP BY
/// emits one partition; a parent of the `FinalPartitioned` aggregate it
/// replaces (a Partitioned join, say) may require the original hash
/// partitioning, so the groups are hash-repartitioned again (G7).
fn keep_hash_partitioning(
    original: &Arc<dyn ExecutionPlan>,
    replacement: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    use ::datafusion::physical_plan::{
        ExecutionPlanProperties, Partitioning, repartition::RepartitionExec,
    };
    let wanted = original.output_partitioning();
    if !matches!(wanted, Partitioning::Hash(..)) || replacement.output_partitioning() == wanted {
        return Ok(replacement);
    }
    Ok(Arc::new(RepartitionExec::try_new(
        replacement,
        wanted.clone(),
    )?))
}

/// `plan` over `children`: another instance even over its own ones, whose
/// properties are only computed again where those of a child are not the same.
pub(super) fn with_children(
    plan: Arc<dyn ExecutionPlan>,
    children: Vec<Arc<dyn ExecutionPlan>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mode = if has_same_children_properties(plan.as_ref(), &children)? {
        ChildrenPropertiesMode::Keep
    } else {
        ChildrenPropertiesMode::Recompute
    };
    plan.replace_children(children, ReplaceChildrenOptions::new(mode))
}

pub(crate) fn restore_cpu(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(exec) = plan.downcast_ref::<CubeExec>() {
        return exec.region.rebuild(restore_cpu(exec.input.clone())?);
    }
    if let Some(exec) = plan.downcast_ref::<super::join::CubeHashJoinExec>() {
        let source = exec.source_plan();
        let children = source
            .children()
            .into_iter()
            .map(|child| restore_cpu(child.clone()))
            .collect::<Result<Vec<_>>>()?;
        return with_children(source, children);
    }
    if let Some(group) = plan.downcast_ref::<super::group::CubeGroupAggregateExec>() {
        let inputs = (group.children().into_iter())
            .map(|child| restore_cpu(child.clone()))
            .collect::<Result<_>>()?;
        return group.source_over(inputs);
    }
    if let Some(exec) = plan.downcast_ref::<super::global::CubeAggregateExec>() {
        let region = &exec.plan;
        let mut root = restore_cpu(region.input.clone())?;
        for node in region.nodes.iter().rev() {
            root = with_children(node.clone(), vec![root])?;
        }
        return Ok(root);
    }
    Ok(plan
        .map_children(|child| restore_cpu(child).map(Transformed::yes))?
        .data)
}

#[cfg(all(test, any(feature = "cpu", feature = "metal")))]
mod tests {
    use super::{Engine, place};
    use crate::Executor;
    use ::datafusion::{
        physical_plan::{collect, execution_plan::reset_plan_states},
        prelude::{SessionConfig, SessionContext},
    };
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use std::{sync::Arc, time::Duration};

    async fn detached_worker(executor: Executor) {
        for mode in [
            crate::InputUploadMode::Separate,
            crate::InputUploadMode::Batched,
        ] {
            for validity in [
                crate::InputValidityMode::Dense,
                crate::InputValidityMode::Compact,
            ] {
                detached_worker_mode(
                    executor
                        .clone()
                        .with_input_upload_mode(mode)
                        .with_input_validity_mode(validity),
                )
                .await;
            }
        }
    }
    async fn detached_worker_mode(executor: Executor) {
        use super::super::resources::{SharedLimits, SharedResources};
        let resources = SharedResources::new(SharedLimits {
            max_requests: 1,
            max_device_requests: 1,
            ..SharedLimits::default()
        });
        let trace = crate::trace::QueryTrace::new(512);
        let root = trace.context().span("cancellation and drain");
        let mut engine = Engine::with_resources(executor, resources.clone());
        engine.trace = Some(root.context());
        let engine = Arc::new(engine);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)])),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let e = engine.clone();
        let b = batch.clone();
        let task = tokio::spawn(async move {
            e.run(
                b,
                4096,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                move |_, _, lease| {
                    // A controlled worker latch tests reservation lifetime without
                    // illegal device operations or a timing assumption about kernels.
                    lease.device(64)?;
                    let _ = started_tx.send(());
                    release_rx.recv().unwrap();
                    Ok(1)
                },
            )
            .await
        });
        started_rx.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let partial = trace.snapshot();
        assert!(
            partial["open_spans"].as_u64().unwrap() >= 3,
            "query/request/worker stay open after caller abort: {partial}"
        );
        assert_eq!(resources.snapshot().active_requests, 1);
        assert_eq!(resources.snapshot().device_bytes, 64);
        assert!(
            engine
                .run(
                    batch.clone(),
                    0,
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    |_, _, _| Ok(2)
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("requests")
        );
        release_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(30), async {
            while resources.snapshot().active_requests != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(resources.snapshot().device_bytes, 0);
        assert_eq!(resources.snapshot().host_bytes, 0);
        let failure = engine
            .run(
                batch.clone(),
                4096,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                |_, _, lease| -> datafusion::common::Result<usize> {
                    lease.device(64)?;
                    panic!("controlled worker panic")
                },
            )
            .await;
        assert!(failure.unwrap_err().to_string().contains("panicked"));
        assert!(!resources.snapshot().poisoned);
        assert_eq!(resources.snapshot().active_requests, 0);
        assert_eq!(
            engine
                .run(
                    batch,
                    0,
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    |_, _, _| Ok(3)
                )
                .await
                .unwrap(),
            3
        );
        let held = engine.gate.clone().acquire_owned().await.unwrap();
        let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ran_worker = ran.clone();
        let e = engine.clone();
        let b = RecordBatch::new_empty(Arc::new(Schema::empty()));
        let queued = tokio::spawn(async move {
            e.run(
                b,
                0,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                move |_, _, _| {
                    ran_worker.store(true, std::sync::atomic::Ordering::Release);
                    Ok(4)
                },
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(30), async {
            while resources.snapshot().active_requests == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        resources.poison();
        drop(held);
        assert!(
            queued
                .await
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("poisoned")
        );
        assert!(!ran.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(resources.snapshot().active_requests, 0);
        drop(root);
        trace.seal();
        let completed = trace.snapshot();
        assert_eq!(completed["open_spans"], 0);
        assert_eq!(completed["dropped"], 0);
        assert_eq!(completed["containment_violations"], 0);
    }
    /// `max_device_requests` requests run at once, each on its own lane
    /// stream, and the lanes come back for later requests.
    async fn concurrent_requests(executor: Executor) {
        use super::super::resources::{SharedLimits, SharedResources};
        use std::sync::{
            Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };
        const N: usize = 3;
        let resources = SharedResources::new(SharedLimits {
            max_device_requests: N as u64,
            ..SharedLimits::default()
        });
        let engine = Arc::new(Engine::with_resources(executor, resources.clone()));
        let streams = Arc::new(Mutex::new(Vec::new()));
        let arrived = Arc::new(AtomicUsize::new(0));
        let run = |together: bool| {
            let engine = engine.clone();
            let streams = streams.clone();
            let arrived = arrived.clone();
            async move {
                let batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
                engine
                    .run(
                        batch,
                        0,
                        Arc::new(AtomicBool::new(false)),
                        move |_, _, _| {
                            let stream = cubecl_environment::stream::StreamId::current().value;
                            streams.lock().unwrap().push(stream);
                            arrived.fetch_add(1, Ordering::SeqCst);
                            // Every request is inside its worker at once, or none
                            // of them gets past this.
                            let deadline = std::time::Instant::now() + Duration::from_secs(30);
                            while together && arrived.load(Ordering::SeqCst) < N {
                                if std::time::Instant::now() > deadline {
                                    return Err(super::execution("requests did not overlap"));
                                }
                                std::thread::yield_now();
                            }
                            Ok(stream)
                        },
                    )
                    .await
            }
        };
        let overlapping = futures::future::try_join_all((0..N).map(|_| run(true)))
            .await
            .unwrap();
        let mut lanes = overlapping.clone();
        lanes.sort_unstable();
        lanes.dedup();
        assert_eq!(
            lanes.len(),
            N,
            "one lane per running request: {overlapping:?}"
        );
        assert!(lanes.iter().all(|&lane| lane >= 1 << 40));
        assert_eq!(engine.gate.available_permits(), N);
        let later = run(false).await.unwrap();
        assert!(
            lanes.contains(&later),
            "lanes are reused: {later} {lanes:?}"
        );
        assert_eq!(resources.snapshot().active_requests, 0);
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_concurrent_requests_run_on_their_own_lanes() {
        concurrent_requests(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_concurrent_requests_run_on_their_own_lanes() {
        concurrent_requests(
            Executor::with_cube_size(
                cubecl::Device::metal(Default::default()).unwrap().client(),
                64,
            )
            .unwrap(),
        )
        .await;
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_detached_worker_keeps_reservations_until_drain() {
        detached_worker(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_detached_worker_keeps_reservations_until_drain() {
        detached_worker(
            Executor::with_cube_size(
                cubecl::Device::metal(Default::default()).unwrap().client(),
                64,
            )
            .unwrap(),
        )
        .await;
    }

    async fn cancellation(executor: Executor) {
        for mode in [
            crate::InputUploadMode::Separate,
            crate::InputUploadMode::Batched,
        ] {
            for validity in [
                crate::InputValidityMode::Dense,
                crate::InputValidityMode::Compact,
            ] {
                cancellation_mode(
                    executor
                        .clone()
                        .with_input_upload_mode(mode)
                        .with_input_validity_mode(validity),
                )
                .await;
            }
        }
    }
    async fn cancellation_mode(executor: Executor) {
        let engine = Arc::new(Engine::serial(executor.clone()));
        // Keep this admission/worker test independent of DataFusion's optional
        // repartition producers; exchange cancellation is tested separately.
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)])),
            vec![Arc::new(Int32Array::from((0..129).collect::<Vec<i32>>()))],
        )
        .unwrap();
        ctx.register_batch("t", batch).unwrap();
        let original = ctx
            .sql("SELECT x AS y FROM t WHERE x > CAST(3 AS INT)")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let plan = place(original, &engine, None, &mut Default::default()).unwrap();
        let held = engine.gate.clone().acquire_owned().await.unwrap();
        let before = executor.stats();
        let mut stream = plan.execute(0, ctx.task_ctx()).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(10), stream.try_next())
                .await
                .is_err()
        );
        drop(stream);
        drop(held);
        tokio::task::yield_now().await;
        assert_eq!(
            executor.stats(),
            before,
            "cancelled waiter cannot upload later"
        );

        let query = reset_plan_states(plan.clone()).unwrap();
        let task_ctx = ctx.task_ctx();
        let task = tokio::spawn(async move { collect(query, task_ctx).await });
        tokio::time::timeout(Duration::from_secs(30), async {
            while executor.stats().kernel_launches == before.kernel_launches {
                assert!(
                    !task.is_finished(),
                    "query ended without a device submission"
                );
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        task.abort();
        let _ = task.await;
        // This permit is returned only by the worker after completion/error,
        // never merely by dropping the async JoinHandle.
        let permit =
            tokio::time::timeout(Duration::from_secs(30), engine.gate.clone().acquire_owned())
                .await
                .unwrap()
                .unwrap();
        drop(permit);
        assert!(
            collect(reset_plan_states(plan).unwrap(), ctx.task_ctx())
                .await
                .is_ok(),
            "device reusable after cancellation"
        );
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_cancel_waiting_and_submitted_work() {
        cancellation(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
    }
    #[cfg(feature = "metal")]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_cancel_waiting_and_submitted_work() {
        cancellation(
            Executor::with_cube_size(
                cubecl::Device::metal(Default::default()).unwrap().client(),
                64,
            )
            .unwrap(),
        )
        .await;
    }

    async fn exchange_cancellation(executor: Executor) {
        for mode in [
            crate::InputUploadMode::Separate,
            crate::InputUploadMode::Batched,
        ] {
            for validity in [
                crate::InputValidityMode::Dense,
                crate::InputValidityMode::Compact,
            ] {
                exchange_cancellation_mode(
                    executor
                        .clone()
                        .with_input_upload_mode(mode)
                        .with_input_validity_mode(validity),
                )
                .await;
            }
        }
    }
    async fn exchange_cancellation_mode(executor: Executor) {
        use ::datafusion::{
            common::ScalarValue,
            logical_expr::Operator,
            physical_expr::{
                PhysicalExpr,
                expressions::{BinaryExpr, Column, Literal},
            },
            physical_plan::{
                ExecutionPlan, Partitioning, displayable, filter::FilterExec,
                projection::ProjectionExec, repartition::RepartitionExec,
            },
        };
        let engine = Arc::new(Engine::serial(executor.clone()));
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)])),
            vec![Arc::new(Int32Array::from((0..129).collect::<Vec<i32>>()))],
        )
        .unwrap();
        ctx.register_batch("t", batch).unwrap();
        let source = ctx
            .table("t")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("x", 0));
        let predicate = Arc::new(BinaryExpr::new(
            column.clone(),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(3)))),
        ));
        let lower: Arc<dyn ExecutionPlan> =
            Arc::new(FilterExec::try_new(predicate, source).unwrap());
        let exchange: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(lower, Partitioning::RoundRobinBatch(2)).unwrap());
        let original: Arc<dyn ExecutionPlan> =
            Arc::new(ProjectionExec::try_new(vec![(column, "y".to_string())], exchange).unwrap());
        let plan = place(original, &engine, None, &mut Default::default()).unwrap();
        assert_eq!(
            displayable(plan.as_ref())
                .indent(true)
                .to_string()
                .matches("CubeExec:")
                .count(),
            2
        );
        let held = engine.gate.clone().acquire_owned().await.unwrap();
        let before = executor.stats();
        let query = plan.clone();
        let task_ctx = ctx.task_ctx();
        let mut task = tokio::spawn(async move { collect(query, task_ctx).await });
        assert!(
            tokio::time::timeout(Duration::from_millis(10), &mut task)
                .await
                .is_err()
        );
        tokio::time::timeout(Duration::from_secs(30), async {
            while engine.resources.snapshot().active_requests == 0 {
                assert!(!task.is_finished(), "query must wait behind held admission");
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("exchange producer must reach admission before cancellation");
        task.abort();
        let _ = task.await;
        let fresh = reset_plan_states(plan.clone()).unwrap();
        drop(plan);
        // Repartition aborts producer tasks asynchronously. Root JoinHandle
        // completion alone does not prove those tasks dropped their Cube streams.
        // Keep admission closed until cancellation actually releases every lease;
        // then prove no queued producer can upload after admission resumes.
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let state = engine.resources.snapshot();
                if state.active_streams == 0 && state.active_requests == 0 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled exchange producers must release stream/request leases");
        drop(held);
        let permit =
            tokio::time::timeout(Duration::from_secs(30), engine.gate.clone().acquire_owned())
                .await
                .unwrap()
                .unwrap();
        assert_eq!(
            executor.stats(),
            before,
            "cancelled exchange producers cannot submit after admission resumes"
        );
        drop(permit);
        let output = tokio::time::timeout(Duration::from_secs(30), collect(fresh, ctx.task_ctx()))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 125);
        assert_eq!(
            executor.stats().upload_bytes - before.upload_bytes,
            (129 + 125)
                * if executor.input_validity_mode() == crate::InputValidityMode::Compact {
                    4
                } else {
                    8
                }
        );
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_cancel_exchange_between_fragments() {
        exchange_cancellation(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap())
            .await;
    }
    #[cfg(feature = "metal")]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_cancel_exchange_between_fragments() {
        exchange_cancellation(
            Executor::with_cube_size(
                cubecl::Device::metal(Default::default()).unwrap().client(),
                64,
            )
            .unwrap(),
        )
        .await;
    }
    async fn window_lifetime(executor: Executor) {
        use super::super::{
            observation::Observation,
            resources::{SharedLimits, SharedResources},
        };
        use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
        use std::sync::atomic::{AtomicBool, Ordering};
        let resources = SharedResources::new(SharedLimits {
            max_requests: 2,
            max_device_requests: 1,
            ..SharedLimits::default()
        });
        let trace = crate::trace::QueryTrace::new(512);
        let root = trace.context().span("window cancellation");
        let mut engine = Engine::with_resources(executor, resources.clone());
        engine.trace = Some(root.context());
        let engine = Arc::new(engine);
        let observation = Observation::new(
            &ExecutionPlanMetricsSet::new(),
            0,
            super::super::ProfilingMode::Off,
            0,
            "window-test",
        );
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)])),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();
        let requests = || {
            (0..2)
                .map(|_| (batch.clone(), resources.request(&batch, 4096).unwrap()))
                .collect::<Vec<_>>()
        };
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let e = engine.clone();
        let o = observation.clone();
        let pending = requests();
        let task = tokio::spawn(async move {
            e.run_window(
                pending,
                Arc::new(AtomicBool::new(false)),
                o,
                async move |_, requests| {
                    for (_, lease) in requests {
                        lease.device(64)?;
                    }
                    let _ = started_tx.send(());
                    release_rx.recv().unwrap();
                    Ok(())
                },
            )
            .await
        });
        started_rx.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(resources.snapshot().active_requests, 2);
        assert_eq!(resources.snapshot().device_bytes, 128);
        assert!(engine.gate.clone().try_acquire_owned().is_err());
        assert!(resources.request(&batch, 0).is_err());
        release_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(30), async {
            while resources.snapshot().active_requests != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(resources.snapshot().device_bytes, 0);
        assert_eq!(resources.snapshot().host_bytes, 0);
        let failed = engine
            .run_window(
                requests(),
                Arc::new(AtomicBool::new(false)),
                observation.clone(),
                async |_, requests: &mut [_]| -> datafusion::common::Result<()> {
                    for (_, lease) in requests {
                        lease.device(64)?;
                    }
                    panic!("controlled window panic")
                },
            )
            .await;
        assert!(failed.unwrap_err().to_string().contains("panicked"));
        assert!(!resources.snapshot().poisoned);
        assert_eq!(resources.snapshot().active_requests, 0);
        assert_eq!(resources.snapshot().device_bytes, 0);
        engine
            .run_window(
                requests(),
                Arc::new(AtomicBool::new(false)),
                observation.clone(),
                async |_, _| Ok(()),
            )
            .await
            .unwrap();
        // A queued, cancelled window must release both admitted host batches and
        // never call its worker; the shared permit is owned by another request.
        let held = engine.gate.clone().acquire_owned().await.unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let r = ran.clone();
        let e = engine.clone();
        let o = observation.clone();
        let pending = requests();
        let queued = tokio::spawn(async move {
            let canceled = Arc::new(AtomicBool::new(false));
            e.run_window(pending, canceled, o, async move |_, _| {
                r.store(true, Ordering::Release);
                Ok(())
            })
            .await
        });
        tokio::task::yield_now().await;
        queued.abort();
        assert!(queued.await.unwrap_err().is_cancelled());
        assert_eq!(resources.snapshot().active_requests, 0);
        assert!(!ran.load(Ordering::Acquire));
        drop(held);
        // Poison is rechecked after admission/queueing, before user work.
        let held = engine.gate.clone().acquire_owned().await.unwrap();
        let r = ran.clone();
        let e = engine.clone();
        let pending = requests();
        let queued = tokio::spawn(async move {
            e.run_window(
                pending,
                Arc::new(AtomicBool::new(false)),
                observation,
                async move |_, _| {
                    r.store(true, Ordering::Release);
                    Ok(())
                },
            )
            .await
        });
        tokio::task::yield_now().await;
        resources.poison();
        drop(held);
        assert!(
            queued
                .await
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("poisoned")
        );
        assert!(!ran.load(Ordering::Acquire));
        assert_eq!(resources.snapshot().active_requests, 0);
        assert_eq!(resources.snapshot().host_bytes, 0);
        drop(root);
        trace.seal();
        let snapshot = trace.snapshot();
        assert_eq!(snapshot["open_spans"], 0);
        assert_eq!(snapshot["containment_violations"], 0);
        assert_eq!(snapshot["dropped"], 0);
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_window_worker_owns_both_leases_until_drain() {
        window_lifetime(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
    }
    #[cfg(feature = "metal")]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_window_worker_owns_both_leases_until_drain() {
        window_lifetime(
            Executor::with_cube_size(
                cubecl::Device::metal(Default::default()).unwrap().client(),
                64,
            )
            .unwrap(),
        )
        .await;
    }
}
