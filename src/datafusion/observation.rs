//! Partition-scoped observations. Executor deltas are not driver compile counts.
use crate::{Executor, ResourceEstimate, StageGraph};
use ::datafusion::{
    common::Result,
    physical_plan::{
        RecordBatchStream, SendableRecordBatchStream,
        metrics::{Count, ExecutionPlanMetricsSet, Gauge, MetricBuilder, Time},
    },
};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use cubecl::profile::ProfileDuration;
use futures::Stream;
use std::{
    collections::BTreeMap,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Instant,
};

pub(crate) type ObservationCache = Mutex<BTreeMap<usize, Arc<Observation>>>;
#[derive(Debug)]
pub(crate) struct Observation {
    profiling_mode: super::ProfilingMode,
    pub(crate) capture: super::capture::Capture,
    counts: BTreeMap<&'static str, Count>,
    pub(crate) queue: Time,
    pub(crate) prepare: Time,
    pub(crate) execute_export: Time,
    pub(crate) arrow_adapt: Time,
    pub(crate) resource_preflight: Time,
    pub(crate) upload_submit: Time,
    pub(crate) complete_export: Time,
    worker: Time,
    wall: Time,
    active: Gauge,
    device: Gauge,
    workspace: Gauge,
    stages: Gauge,
    output_capacity: Gauge,
    input_batch_rows: Gauge,
    deferred_uploads: Gauge,
    deferred_upload_bytes: Gauge,
    set: ExecutionPlanMetricsSet,
    pub(crate) partition: usize,
    pub(crate) fragment: String,
    fallback: Mutex<BTreeMap<&'static str, Count>>,
    /// Device windows the workers closed, read when the stream ends: by then
    /// their work has run, so reading them waits for nothing the query does
    /// not already wait for.
    device_pending: Mutex<Pending>,
}
/// Closed device windows not read yet.
#[derive(Default)]
struct Pending(Vec<ProfileDuration>);
impl std::fmt::Debug for Pending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} device windows", self.0.len())
    }
}
impl Observation {
    pub(crate) fn cached(
        cache: &ObservationCache,
        set: &ExecutionPlanMetricsSet,
        partition: usize,
        profiling_mode: super::ProfilingMode,
        stage_graph_limit: usize,
        fragment: &str,
    ) -> Arc<Self> {
        cache
            .lock()
            .unwrap()
            .entry(partition)
            .or_insert_with(|| {
                Self::new(set, partition, profiling_mode, stage_graph_limit, fragment)
            })
            .clone()
    }
    pub(crate) fn new(
        set: &ExecutionPlanMetricsSet,
        partition: usize,
        profiling_mode: super::ProfilingMode,
        stage_graph_limit: usize,
        fragment: &str,
    ) -> Arc<Self> {
        let names = [
            "input_rows",
            "input_batches",
            "output_rows",
            "output_batches",
            "streams_completed",
            "streams_failed",
            "streams_canceled",
            "requests_completed",
            "request_errors",
            "observed_upload_calls",
            "observed_upload_bytes",
            "observed_upload_buffers",
            "observed_readback_calls",
            "observed_readback_buffers",
            "observed_readback_bytes",
            "observed_launches",
            "observed_count_reads",
            "observed_alloc_calls",
            "observed_alloc_bytes",
            "define_calls",
            "fused_requests",
            "unfused_requests",
            "input_cache_hits",
            "input_cache_misses",
            "group_spills",
            "group_grows",
            "group_grows_denied",
            "group_fused_batches",
            "group_deferred_completions",
            "output_groups",
            "dictionary_misses",
            // Source rows whose pass-through columns skipped concatenation.
            "segmented_gather_rows",
            "sparse_filter_requests",
            "late_decimal_candidates",
            "late_decimal_values",
            "filter_reuse_partitions",
            "filter_reuse_rows",
            "join_pairs",
            "join_shared_builds",
            "join_build_cache_hits",
            "join_build_cache_misses",
            "selected_join_requests",
            "selected_join_aggregate_requests",
            "join_lookups",
            // Join phases in nanoseconds (G8): building collects the build
            // side, concatenates it (prepare) and builds the device table;
            // each probe batch is read (input), matched on the device and
            // gathered into output batches. `collect` and `input` include
            // the time of the children producing those rows.
            "join_build_collect_ns",
            "join_build_prepare_ns",
            "join_build_table_ns",
            "join_probe_input_ns",
            "join_probe_device_ns",
            "join_output_ns",
            // Joins a chain top evaluated as row IDs, itself included.
            "join_chain_joins",
            // Chain joins that built or probed the rows of a smaller relation
            // their key columns come from, rather than their input's rows.
            "join_chain_origins",
            // A request in flight while the host gathers the next one
            // (`super::readahead`): requests gathered that way, times the
            // read-ahead limit stopped gathering, host time that overlapped
            // a request, and time spent waiting for one.
            "readahead_requests",
            "readahead_denied",
            "readahead_overlap_ns",
            "readahead_wait_ns",
        ];
        let mut counts: BTreeMap<_, _> = names
            .into_iter()
            .map(|n| {
                (
                    n,
                    match n {
                        "output_rows" => MetricBuilder::new(set).output_rows(partition),
                        "output_batches" => MetricBuilder::new(set).output_batches(partition),
                        _ => MetricBuilder::new(set).counter(n, partition),
                    },
                )
            })
            .collect();
        if profiling_mode != super::ProfilingMode::Off {
            for name in crate::profiling::NAMES.into_iter().chain([
                "profile_graph_aggregate_partial",
                "profile_graph_aggregate_merge",
                "profile_graph_other_kernels",
                "profile_global_merge_ns",
                "profile_global_output_ns",
            ]) {
                counts.insert(name, MetricBuilder::new(set).counter(name, partition));
            }
        }
        Arc::new(Self {
            profiling_mode,
            capture: super::capture::Capture::new(stage_graph_limit),
            counts,
            queue: MetricBuilder::new(set).subset_time("queue_wait", partition),
            prepare: MetricBuilder::new(set).subset_time("prepare", partition),
            execute_export: MetricBuilder::new(set).subset_time("execute_export", partition),
            arrow_adapt: MetricBuilder::new(set).subset_time("arrow_adapt", partition),
            resource_preflight: MetricBuilder::new(set)
                .subset_time("resource_preflight", partition),
            upload_submit: MetricBuilder::new(set).subset_time("upload_submit", partition),
            complete_export: MetricBuilder::new(set).subset_time("complete_export", partition),
            worker: MetricBuilder::new(set).subset_time("worker", partition),
            wall: MetricBuilder::new(set).subset_time("stream_wall", partition),
            active: MetricBuilder::new(set).gauge("active_streams", partition),
            device: MetricBuilder::new(set).gauge("max_estimated_device_bytes", partition),
            workspace: MetricBuilder::new(set).gauge("max_requested_workspace_bytes", partition),
            stages: MetricBuilder::new(set).gauge("max_estimated_stages", partition),
            output_capacity: MetricBuilder::new(set).gauge("max_output_capacity", partition),
            input_batch_rows: MetricBuilder::new(set).gauge("max_input_batch_rows", partition),
            deferred_uploads: MetricBuilder::new(set).gauge("max_deferred_uploads", partition),
            deferred_upload_bytes: MetricBuilder::new(set)
                .gauge("max_deferred_upload_bytes", partition),
            set: set.clone(),
            partition,
            fragment: fragment.into(),
            fallback: Mutex::new(BTreeMap::new()),
            device_pending: Mutex::new(Pending::default()),
        })
    }
    pub(crate) fn add(&self, name: &'static str, value: u64) {
        self.counts[name].add(usize::try_from(value).unwrap_or(usize::MAX));
    }
    /// Read the closed device windows into the profile counters.
    fn resolve_device(&self) {
        let pending = std::mem::take(&mut self.device_pending.lock().unwrap().0);
        crate::profiling::resolve(pending, |metric, value| {
            self.add(crate::profiling::NAMES[metric as usize], value)
        });
    }
    /// Drop the closed device windows of a stream that failed or was
    /// canceled: a query that did not succeed publishes no device time.
    fn discard_device(&self) {
        let pending = std::mem::take(&mut self.device_pending.lock().unwrap().0);
        if !pending.is_empty() {
            self.add(
                crate::profiling::NAMES[crate::profiling::Metric::DeviceFailed as usize],
                pending.len() as u64,
            );
        }
    }
    /// Uncompleted uploads a GROUP BY stream holds device bytes for now.
    pub(crate) fn deferred_uploads(&self, uploads: usize, bytes: u64) {
        self.deferred_uploads.set_max(uploads);
        self.deferred_upload_bytes
            .set_max(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    pub(crate) fn input(&self, rows: usize) {
        self.input_batch_rows.set_max(rows);
        self.add("input_rows", rows as u64);
        self.add("input_batches", 1);
    }
    pub(crate) fn workspace(&self, bytes: u64) {
        self.workspace
            .set_max(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    /// Largest per-request device estimate observed so far (0 before any).
    pub(crate) fn max_request_device_bytes(&self) -> u64 {
        self.device.value() as u64
    }
    pub(crate) fn estimate(&self, e: &ResourceEstimate) {
        self.device.set_max(e.device_bytes as usize);
        self.stages.set_max(e.stages as usize);
        self.output_capacity.set_max(e.output_rows as usize);
    }
    pub(crate) fn fusion(&self, graph: &StageGraph, input_rows: usize) {
        self.capture.record(graph, input_rows);
        if self.profiling_mode != super::ProfilingMode::Off {
            for stage in graph.stages() {
                use crate::StageKind;
                let name = match stage.kind {
                    StageKind::AggregatePartial | StageKind::FusedAggregatePartial => {
                        "profile_graph_aggregate_partial"
                    }
                    StageKind::AggregateMerge => "profile_graph_aggregate_merge",
                    StageKind::ResidentInput | StageKind::Upload | StageKind::Materialize => {
                        continue;
                    }
                    _ => "profile_graph_other_kernels",
                };
                self.add(name, 1);
            }
        }
        self.add(
            if graph.is_fused() {
                "fused_requests"
            } else {
                "unfused_requests"
            },
            1,
        );
        if let Some(reason) = graph.fusion_reason() {
            let mut reasons = self.fallback.lock().unwrap();
            let c = reasons.entry(reason).or_insert_with(|| {
                MetricBuilder::new(&self.set)
                    .with_new_label("reason", reason)
                    .counter("fusion_fallback", self.partition)
            });
            c.add(1);
        }
    }
    pub(crate) fn worker(self: &Arc<Self>, executor: &Executor) -> WorkerObservation {
        WorkerObservation {
            observer: self.clone(),
            executor: executor.clone(),
            profile: crate::profiling::Scope::new(self.profiling_mode),
            tally: crate::resident::Tally::new(),
            defines: executor.define_count(),
            start: Instant::now(),
        }
    }
    pub(crate) fn stream(
        self: &Arc<Self>,
        inner: SendableRecordBatchStream,
    ) -> SendableRecordBatchStream {
        Box::pin(ObservedStream {
            inner,
            observer: self.clone(),
            start: None,
            done: false,
        })
    }
}
pub(crate) struct WorkerObservation {
    observer: Arc<Observation>,
    executor: Executor,
    profile: crate::profiling::Scope,
    /// This worker's own transfers and launches, exact while other requests
    /// run concurrently on the device.
    tally: crate::resident::Tally,
    /// Executor-wide: kernels defined by concurrently running requests
    /// count here too.
    defines: usize,
    start: Instant,
}
impl Drop for WorkerObservation {
    fn drop(&mut self) {
        // Taken before the snapshot, which would wait for their work.
        let pending = self.profile.take_pending();
        if !pending.is_empty() {
            self.observer
                .device_pending
                .lock()
                .unwrap()
                .0
                .extend(pending);
        }
        if let Some(snapshot) = self.profile.snapshot() {
            for (name, value) in crate::profiling::NAMES.into_iter().zip(snapshot) {
                self.observer.add(name, value);
            }
        }
        let now = self.tally.stats();
        for (name, value) in [
            ("observed_upload_calls", now.upload_calls),
            ("observed_upload_bytes", now.upload_bytes),
            ("observed_readback_calls", now.readback_calls),
            ("observed_readback_bytes", now.readback_bytes),
            ("observed_launches", now.kernel_launches),
            ("observed_count_reads", now.count_readbacks),
            ("observed_alloc_calls", now.allocation_calls),
            ("observed_alloc_bytes", now.allocation_bytes),
        ] {
            self.observer.add(name, value);
        }
        self.observer
            .add("observed_upload_buffers", self.tally.upload_buffers());
        self.observer
            .add("observed_readback_buffers", self.tally.readback_buffers());
        self.observer.add(
            "define_calls",
            self.executor.define_count().saturating_sub(self.defines) as u64,
        );
        self.observer.worker.add_elapsed(self.start);
    }
}
struct ObservedStream {
    inner: SendableRecordBatchStream,
    observer: Arc<Observation>,
    start: Option<Instant>,
    done: bool,
}
impl ObservedStream {
    fn stop(&mut self) {
        if let Some(start) = self.start.take() {
            self.observer.wall.add_elapsed(start);
            self.observer.active.sub(1);
        }
    }
}
impl RecordBatchStream for ObservedStream {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}
impl Stream for ObservedStream {
    type Item = Result<RecordBatch>;
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        if this.start.is_none() {
            this.start = Some(Instant::now());
            this.observer.active.add(1);
        }
        let next = this.inner.as_mut().poll_next(cx);
        match &next {
            Poll::Ready(Some(Ok(batch))) => {
                this.observer.add("output_rows", batch.num_rows() as u64);
                this.observer.add("output_batches", 1);
            }
            Poll::Ready(Some(Err(_))) => {
                this.observer.add("streams_failed", 1);
                this.observer.discard_device();
                this.done = true;
                this.stop();
            }
            Poll::Ready(None) => {
                this.observer.add("streams_completed", 1);
                this.observer.resolve_device();
                this.done = true;
                this.stop();
            }
            Poll::Pending => {}
        }
        next
    }
}
impl Drop for ObservedStream {
    fn drop(&mut self) {
        if !self.done && self.start.is_some() {
            self.observer.add("streams_canceled", 1);
            self.observer.discard_device();
        }
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::Observation;
    use datafusion::{
        common::DataFusionError,
        physical_plan::{metrics::ExecutionPlanMetricsSet, stream::RecordBatchStreamAdapter},
    };
    use futures::TryStreamExt;
    use std::sync::Arc;
    #[tokio::test]
    async fn pending_drop_and_terminal_error_are_observed_once() {
        let set = ExecutionPlanMetricsSet::new();
        let o = Observation::new(&set, 0, super::super::ProfilingMode::Off, 0, "test");
        let mut stream = o.stream(Box::pin(RecordBatchStreamAdapter::new(
            Arc::new(arrow_schema::Schema::empty()),
            futures::stream::pending(),
        )));
        assert!(futures::poll!(stream.try_next()).is_pending());
        assert_eq!(o.active.value(), 1);
        drop(stream);
        assert_eq!(o.counts["streams_canceled"].value(), 1);
        assert_eq!(o.active.value(), 0);
        let o = Observation::new(&set, 1, super::super::ProfilingMode::Off, 0, "test");
        let mut stream = o.stream(Box::pin(RecordBatchStreamAdapter::new(
            Arc::new(arrow_schema::Schema::empty()),
            futures::stream::once(async { Err(DataFusionError::Execution("safe failure".into())) }),
        )));
        assert!(stream.try_next().await.is_err());
        assert!(stream.try_next().await.unwrap().is_none());
        drop(stream);
        assert_eq!(o.counts["streams_failed"].value(), 1);
        assert_eq!(o.counts["streams_completed"].value(), 0);
        assert_eq!(o.counts["streams_canceled"].value(), 0);
        assert_eq!(o.active.value(), 0);
    }
}
