//! Bounded, acyclic resident query fragments with an executable reference path.
use crate::{
    Aggregate, AggregateResult, Batch, DataType, DeviceAggregates, DeviceBatch, DeviceProjection,
    DeviceResult, DeviceSelection, ExecutionError, Executor, Field, KernelProgram, Parameters,
    ResourceEstimate, SelectedColumn,
    aggregate::fused::FusedPlan,
    completion::{ExitContext, check_all, synchronized_with},
};
use cubecl::{
    future::block_on,
    prelude::{Client, CubeKernel},
};
use std::{collections::BTreeSet, sync::Arc};

/// Auto falls back to the device reference plan when fusion cannot preserve
/// semantics or fit the device. Required reports that condition before launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FusionMode {
    Unfused,
    #[default]
    Auto,
    Required,
}
/// One resident source, up to 16 ordered filters and 32 named outputs.
/// Output expressions always bind original source columns, not output aliases.
#[derive(Clone, Debug, Default)]
pub struct Pipeline {
    filters: Vec<KernelProgram>,
    projections: Vec<(String, KernelProgram)>,
    aggregates: Vec<(String, Aggregate)>,
    fusion: FusionMode,
}
impl Pipeline {
    pub fn new() -> Self {
        Self::default()
    }
    pub(crate) fn filter_programs(&self) -> Vec<KernelProgram> {
        self.filters.clone()
    }
    /// What is computed for the rows that pass the filters.
    #[cfg(feature = "datafusion")]
    fn outputs(&self) -> impl Iterator<Item = &KernelProgram> {
        let projections = self.projections.iter().map(|(_, program)| program);
        let arguments = self.aggregates.iter().filter_map(|(_, a)| a.program());
        projections.chain(arguments)
    }
    /// Whether each expression's kernel can bind its buffers when every nullable
    /// column has a validity plane. WebGPU may allow as few as 8 of them.
    #[cfg(feature = "datafusion")]
    pub(crate) fn binds_on(&self, executor: &Executor) -> bool {
        let binds = |program, others| {
            crate::abi::BindingLayout::new(program).buffers().len() + others
                <= executor.max_buffers()
        };
        // The selected rows and their number.
        let others = if self.filters.is_empty() { 0 } else { 2 };
        self.filters.iter().all(|program| binds(program, 0))
            && self.outputs().all(|program| binds(program, others))
    }
    pub(crate) fn aggregate_specs(&self) -> Vec<(String, Aggregate)> {
        self.aggregates.clone()
    }
    pub fn filter(mut self, predicate: KernelProgram) -> Self {
        self.filters.push(predicate);
        self
    }
    pub fn project(mut self, name: impl Into<String>, program: KernelProgram) -> Self {
        self.projections.push((name.into(), program));
        self
    }
    pub fn aggregate(mut self, name: impl Into<String>, aggregate: Aggregate) -> Self {
        self.aggregates.push((name.into(), aggregate));
        self
    }
    pub fn fusion(mut self, mode: FusionMode) -> Self {
        self.fusion = mode;
        self
    }
}
/// Physical stages. ResidentInput and Materialize are boundaries, not launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    ResidentInput,
    Upload,
    Predicate,
    Scan,
    AddOffsets,
    Scatter,
    Projection,
    AggregatePartial,
    AggregateMerge,
    FusedAggregatePartial,
    Materialize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineStage {
    pub kind: StageKind,
    pub dependencies: Vec<usize>,
}
/// Topologically ordered stages. Every dependency index is strictly smaller
/// than its stage index. The graph describes this submission, including tails.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageGraph {
    stages: Vec<PipelineStage>,
    fusion_reason: Option<&'static str>,
}
impl StageGraph {
    pub fn stages(&self) -> &[PipelineStage] {
        &self.stages
    }
    pub fn fusion_reason(&self) -> Option<&'static str> {
        self.fusion_reason
    }
    pub fn kernel_launches(&self) -> usize {
        self.stages
            .iter()
            .filter(|s| {
                !matches!(
                    s.kind,
                    StageKind::ResidentInput | StageKind::Upload | StageKind::Materialize
                )
            })
            .count()
    }
    pub fn is_fused(&self) -> bool {
        self.stages
            .iter()
            .any(|s| s.kind == StageKind::FusedAggregatePartial)
    }
    fn push(&mut self, kind: StageKind, dependencies: Vec<usize>) -> usize {
        let id = self.stages.len();
        debug_assert!(dependencies.iter().all(|&i| i < id));
        self.stages.push(PipelineStage { kind, dependencies });
        id
    }
}
/// A pending query fragment. All branches complete and pass error checks before
/// any host result is exposed. No implicit host reads happen during submission.
#[derive(Clone)]
pub struct DevicePipeline {
    client: Client,
    source: Arc<crate::backing::BatchSource>,
    rows: u32,
    selection: Option<DeviceSelection>,
    dense: Option<DeviceResult>,
    selected: Option<DeviceProjection>,
    aggregates: Option<DeviceAggregates>,
    fields: Vec<Field>,
    graph: StageGraph,
    estimate: ResourceEstimate,
}
/// Compact projection columns and one scalar per aggregate. These are separate
/// shapes: aggregates are not broadcast to the projection row count.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineResult {
    pub row_count: u32,
    pub projections: Vec<SelectedColumn>,
    pub aggregates: Vec<AggregateResult>,
}
impl DevicePipeline {
    pub fn estimate(&self) -> ResourceEstimate {
        self.estimate
    }
    pub fn graph(&self) -> &StageGraph {
        &self.graph
    }
    fn handles(&self) -> Vec<cubecl::server::Handle> {
        let mut handles = Vec::new();
        if let Some(s) = &self.selection {
            handles.extend(s.handles());
        }
        if let Some(p) = &self.dense {
            handles.extend(p.handles());
        }
        if let Some(p) = &self.selected {
            handles.extend(p.handles());
        }
        if let Some(a) = &self.aggregates {
            handles.extend(a.handles());
        }
        handles
    }
    #[cfg(feature = "datafusion")]
    pub(crate) fn window_readable(&self) -> bool {
        self.selection.is_none()
            && self.dense.is_none()
            && self.selected.is_none()
            && self
                .aggregates
                .as_ref()
                .is_some_and(DeviceAggregates::window_readable)
    }
    /// Internal SQL windows are made by one engine and retain at most two
    /// original requests. Failures of any backing resource count before what is read.
    #[cfg(feature = "datafusion")]
    pub(crate) async fn materialize_aggregate_window(
        results: &[Self],
    ) -> Result<Vec<Vec<crate::AggregateValue>>, ExecutionError> {
        debug_assert!(
            results.len() <= crate::datafusion::MAX_WINDOW_REQUESTS
                && results.iter().all(Self::window_readable)
        );
        let Some(first) = results.first() else {
            return Ok(Vec::new());
        };
        let handles = results.iter().flat_map(Self::handles).collect::<Vec<_>>();
        let aggregates = results
            .iter()
            .map(|r| r.aggregates.as_ref().expect("aggregate-only window"))
            .collect::<Vec<_>>();
        let read = DeviceAggregates::read_window(&aggregates);
        synchronized_with(&first.client, &handles, read).await
    }
    /// Current result-owned logical allocation bytes, without a device query.
    /// Excludes runtime pins/cache and allocations held only by external inputs.
    pub fn residency_bytes(&self) -> u64 {
        self.source.allocations(self.handles()).values().sum()
    }
    async fn finish(&self) -> Result<(u32, u32), ExecutionError> {
        synchronized_with(&self.client, &self.handles(), self.check()).await
    }
    /// The number of selected rows and of those that the aggregates read, once
    /// nothing has failed.
    async fn check(&self) -> Result<(u32, u32), ExecutionError> {
        let mut exit = ExitContext::default();
        // Filter-stage errors take precedence over terminal expressions.
        let rows = if let Some(s) = &self.selection {
            exit.count(s).await?
        } else {
            self.rows
        };
        let mut checks = Vec::new();
        if let Some(p) = &self.dense {
            checks.push(p.complete_in(&mut exit).await);
        }
        if let Some(p) = &self.selected {
            checks.push(p.complete_in(&mut exit).await.map(|_| ()));
        }
        let mut aggregate_rows = rows;
        if let Some(a) = &self.aggregates {
            checks.push(a.complete_in(&mut exit).await.map(|count| {
                aggregate_rows = count;
            }));
        }
        check_all(checks)?;
        Ok((
            if self.graph.is_fused() {
                aggregate_rows
            } else {
                rows
            },
            aggregate_rows,
        ))
    }
    /// [`Self::materialize`] and the selected source rows ([`None`] without
    /// filters) from one completion: one synchronization and one count read
    /// instead of three (G8).
    #[cfg(feature = "datafusion")]
    pub(crate) async fn materialize_selected(
        &self,
    ) -> Result<(PipelineResult, Option<Vec<u32>>), ExecutionError> {
        let (rows, aggregate_rows) = self.finish().await?;
        let indices = match &self.selection {
            Some(selection) => Some(selection.read_indices(rows).await?),
            None => None,
        };
        Ok((self.read(rows, aggregate_rows).await?, indices))
    }
    /// Wait for the device and check for errors, but leave the projections there.
    #[cfg(feature = "datafusion")]
    pub(crate) async fn finish_on_device(
        &self,
    ) -> Result<crate::datafusion::DeviceRows, ExecutionError> {
        let (row_count, _) = self.finish().await?;
        let column = |data_type, output: &crate::executor::SubmittedExpression| {
            Some(crate::datafusion::DeviceColumn {
                data_type,
                values: output.values.clone()?,
                validity: output.validity.clone(),
            })
        };
        let columns = match (&self.selected, &self.dense) {
            _ if row_count == 0 => Some(Vec::new()),
            (Some(p), _) => (p.outputs.iter())
                .map(|o| column(o.field.data_type(), &o.submitted))
                .collect(),
            (None, Some(p)) => p.submitted().map(|(ty, o)| column(ty, o)).collect(),
            (None, None) => None,
        };
        Ok(crate::datafusion::DeviceRows {
            row_count,
            columns: columns.expect("a buffer for each projection of some rows"),
        })
    }
    pub fn complete(&self) -> Result<u32, ExecutionError> {
        block_on(self.finish()).map(|(rows, _)| rows)
    }
    pub fn materialize(&self) -> Result<PipelineResult, ExecutionError> {
        block_on(self.materialize_async())
    }
    /// [`Self::materialize`] without blocking the thread, as a browser needs.
    pub async fn materialize_async(&self) -> Result<PipelineResult, ExecutionError> {
        let (rows, aggregate_rows) = self.finish().await?;
        self.read(rows, aggregate_rows).await
    }
    /// Read the results of a finished pipeline.
    async fn read(&self, rows: u32, aggregate_rows: u32) -> Result<PipelineResult, ExecutionError> {
        let projections = if let Some(p) = &self.selected {
            p.read_columns(rows).await?
        } else if let Some(p) = &self.dense {
            p.read_columns()
                .await?
                .into_iter()
                .zip(&self.fields)
                .map(|(data, field)| SelectedColumn {
                    field: field.clone(),
                    data,
                })
                .collect()
        } else {
            Vec::new()
        };
        let aggregates = match &self.aggregates {
            Some(aggregates) => aggregates.read_results(aggregate_rows).await?,
            None => Vec::new(),
        };
        Ok(PipelineResult {
            row_count: rows,
            projections,
            aggregates,
        })
    }
}
struct PreparedPipeline {
    fusion: Result<FusedPlan, &'static str>,
    reduction: Option<crate::aggregate::ReductionPlan>,
    estimate: ResourceEstimate,
}
/// Per-pipeline state reused across the batches of one stream. Owned next to
/// the [`Pipeline`] it was created for; never pass it with another pipeline.
#[derive(Debug, Default)]
pub(crate) struct PipelineCache {
    integer_ids: Arc<crate::aggregate::fused::KernelIds>,
}
/// A validated, unbudgeted host-batch plan. Callers inspect its estimate, then
/// stage or execute the SAME host batch with the same pipeline and parameters,
/// so a request is prepared once instead of once per check.
pub(crate) struct HostPlan {
    plan: PreparedPipeline,
    rows: u32,
}
impl HostPlan {
    pub(crate) fn estimate(&self) -> ResourceEstimate {
        self.plan.estimate
    }
}
/// A budget-checked, uploaded request that has not been launched.
pub(crate) struct StagedPipeline {
    plan: PreparedPipeline,
    uploaded: DeviceBatch,
    /// Reuses an earlier upload rather than this request's own.
    resident: bool,
}
impl StagedPipeline {
    /// The request's input on the device.
    #[cfg(feature = "datafusion")]
    pub(crate) fn input(&self) -> &DeviceBatch {
        &self.uploaded
    }
    /// Whether the request reuses an earlier upload and writes nothing.
    #[cfg(feature = "datafusion")]
    pub(crate) fn is_resident(&self) -> bool {
        self.resident
    }
}
impl Executor {
    /// Allocation-free validated estimate of the selected device plan. Does not
    /// enforce this executor's budget, allowing callers to inspect a rejection.
    pub fn estimate_pipeline(
        &self,
        pipeline: &Pipeline,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<ResourceEstimate, ExecutionError> {
        Ok(self
            .prepare_pipeline(pipeline, batch, parameters, None)?
            .estimate)
    }
    pub fn estimate_pipeline_host(
        &self,
        pipeline: &Pipeline,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<ResourceEstimate, ExecutionError> {
        let descriptor = DeviceBatch::describe(self, batch)?;
        self.estimate_pipeline(pipeline, &descriptor, parameters)
    }
    /// Validate and enforce the entire fragment before any new allocation/launch.
    pub fn execute_pipeline(
        &self,
        pipeline: &Pipeline,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<DevicePipeline, ExecutionError> {
        let plan = self.prepare_pipeline(pipeline, batch, parameters, None)?;
        self.enforce(plan.estimate)?;
        self.submit_pipeline(pipeline, batch, parameters, plan, false)
    }
    /// Upload and execute as one budgeted request. Even late invalid parameters
    /// or an over-budget downstream stage reject before the first upload.
    pub fn execute_pipeline_host(
        &self,
        pipeline: &Pipeline,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<DevicePipeline, ExecutionError> {
        let plan = {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::PipelinePrepareNs);
            self.prepare_pipeline_host(pipeline, batch, parameters, None)?
        };
        self.execute_prepared_host(pipeline, batch, parameters, plan)
    }
    /// Validate one host batch without enforcing the budget. Equivalent to
    /// the preparation [`Self::execute_pipeline_host`] performs; `cache`, when
    /// given, must belong to `pipeline`.
    pub(crate) fn prepare_pipeline_host(
        &self,
        pipeline: &Pipeline,
        batch: &Batch<'_>,
        parameters: &Parameters,
        cache: Option<&PipelineCache>,
    ) -> Result<HostPlan, ExecutionError> {
        let descriptor = DeviceBatch::describe(self, batch)?;
        Ok(HostPlan {
            plan: self.prepare_pipeline(pipeline, &descriptor, parameters, cache)?,
            rows: descriptor.row_count(),
        })
    }
    /// The most rows of a batch that a pipeline can read: one row of cubes.
    pub(crate) fn max_pipeline_rows(&self) -> u64 {
        let cubes = self.client.properties().hardware.max_cube_count.0;
        u64::from(cubes) * u64::from(self.cube_size())
    }
    /// Validate the cached upload against the current pipeline and parameters.
    /// Repeat budget checks even though the original host arrays are not needed.
    #[cfg(feature = "datafusion")]
    pub(crate) fn prepare_pipeline_resident(
        &self,
        pipeline: &Pipeline,
        batch: &DeviceBatch,
        parameters: &Parameters,
        cache: &PipelineCache,
    ) -> Result<HostPlan, ExecutionError> {
        Ok(HostPlan {
            plan: self.prepare_pipeline(pipeline, batch, parameters, Some(cache))?,
            rows: batch.row_count(),
        })
    }
    /// Enforce, upload and launch a plan from [`Self::prepare_pipeline_host`]
    /// for the same pipeline, host batch and parameters.
    pub(crate) fn execute_prepared_host(
        &self,
        pipeline: &Pipeline,
        batch: &Batch<'_>,
        parameters: &Parameters,
        plan: HostPlan,
    ) -> Result<DevicePipeline, ExecutionError> {
        let staged = self.stage_prepared_host(batch, plan)?;
        self.submit_staged_pipeline(pipeline, staged, parameters)
    }
    /// Budget-check and upload one request without launching it. Lets a
    /// bounded window upload every request before the first launch, so a later
    /// upload does not flush and wait for an earlier request's queued kernels.
    /// Submit with the same pipeline and parameters via [`Self::submit_staged_pipeline`].
    /// The plan must come from [`Self::prepare_pipeline_host`] for `batch`.
    pub(crate) fn stage_prepared_host(
        &self,
        batch: &Batch<'_>,
        plan: HostPlan,
    ) -> Result<StagedPipeline, ExecutionError> {
        let HostPlan { plan, rows } = plan;
        debug_assert_eq!(Some(rows), u32::try_from(batch.row_count()).ok());
        {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::PipelinePrepareNs);
            self.enforce(plan.estimate)?;
        }
        let uploaded = self.without_budget().upload(batch)?;
        Ok(StagedPipeline {
            plan,
            uploaded,
            resident: false,
        })
    }
    /// Budget-check a request whose input is already resident: `resident`
    /// must match the input (host or resident) used to prepare `plan`,
    /// by this executor. Nothing is uploaded; the request launches on
    /// `resident` and is reported as a resident input, not an upload.
    #[cfg(feature = "datafusion")]
    pub(crate) fn stage_prepared_resident(
        &self,
        resident: DeviceBatch,
        plan: HostPlan,
    ) -> Result<StagedPipeline, ExecutionError> {
        let HostPlan { plan, rows } = plan;
        resident.validate_client(&self.client)?;
        if resident.row_count() != rows {
            return Err(ExecutionError::InvalidPipeline {
                reason: "resident input row count differs from the prepared batch",
            });
        }
        {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::PipelinePrepareNs);
            self.enforce(plan.estimate)?;
        }
        Ok(StagedPipeline {
            plan,
            uploaded: resident,
            resident: true,
        })
    }
    /// Launch a request staged by [`Self::stage_prepared_host`] with the same
    /// pipeline and parameters. Dropping a staged request releases its upload.
    pub(crate) fn submit_staged_pipeline(
        &self,
        pipeline: &Pipeline,
        staged: StagedPipeline,
        parameters: &Parameters,
    ) -> Result<DevicePipeline, ExecutionError> {
        let StagedPipeline {
            plan,
            uploaded,
            resident,
        } = staged;
        let _profile = crate::profiling::scope!(crate::profiling::Metric::PipelineSubmitNs);
        self.submit_pipeline(pipeline, &uploaded, parameters, plan, !resident)
    }
    fn prepare_pipeline(
        &self,
        pipeline: &Pipeline,
        batch: &DeviceBatch,
        parameters: &Parameters,
        cache: Option<&PipelineCache>,
    ) -> Result<PreparedPipeline, ExecutionError> {
        batch.validate_client(&self.client)?;
        let invalid = |reason| ExecutionError::InvalidPipeline { reason };
        if pipeline.filters.len() > 16
            || pipeline.projections.len() + pipeline.aggregates.len() > 32
        {
            return Err(invalid(
                "pipeline supports at most 16 filters and 32 outputs",
            ));
        }
        // A filter-only pipeline's output is its selection (selected row
        // indices; see `DevicePipeline::selection_indices`).
        if pipeline.projections.is_empty()
            && pipeline.aggregates.is_empty()
            && pipeline.filters.is_empty()
        {
            return Err(invalid(
                "pipeline needs a filter, projection or aggregate output",
            ));
        }
        let mut names = BTreeSet::new();
        for name in pipeline
            .projections
            .iter()
            .map(|(n, _)| n)
            .chain(pipeline.aggregates.iter().map(|(n, _)| n))
        {
            if name.is_empty() || !names.insert(name) {
                return Err(invalid("output names must be nonempty and unique"));
            }
        }
        for (index, predicate) in pipeline.filters.iter().enumerate() {
            self.require_output_type(predicate, DataType::Bool)?;
            let layout = batch.layout(predicate);
            batch.validate(&self.client, &layout, parameters)?;
            self.preflight_expression(&layout, u64::from(batch.row_count()))?;
            if index > 0
                && batch.row_count() != 0
                && self.client.properties().hardware.max_bindings < 7
            {
                return Err(ExecutionError::UnsupportedDevice {
                    reason: "nested selection needs 7 buffer bindings including metadata",
                });
            }
            if index > 0 {
                self.preflight_projection(batch, true, &[("predicate", predicate)], parameters)?;
            }
            self.selection_plan(batch.row_count())?;
        }
        let projection_refs: Vec<_> = pipeline
            .projections
            .iter()
            .map(|(n, p)| (n.as_str(), p))
            .collect();
        if !projection_refs.is_empty() {
            self.preflight_projection(
                batch,
                !pipeline.filters.is_empty(),
                &projection_refs,
                parameters,
            )?;
        }
        let aggregate_refs: Vec<_> = pipeline
            .aggregates
            .iter()
            .map(|(n, a)| (n.as_str(), a.clone()))
            .collect();
        let reduction = if !aggregate_refs.is_empty() {
            Some(self.preflight_aggregates(
                batch,
                !pipeline.filters.is_empty(),
                &aggregate_refs,
                parameters,
            )?)
        } else {
            None
        };
        let prepared = if pipeline.fusion == FusionMode::Unfused {
            Err("fusion disabled by caller")
        } else if !pipeline.projections.is_empty()
            || pipeline.filters.len() > 1
            || aggregate_refs.is_empty()
        {
            Err("fusion supports aggregate-only fragments with at most one predicate")
        } else {
            FusedPlan::prepare(
                self,
                batch,
                pipeline.filters.first(),
                &aggregate_refs,
                parameters,
            )
            .map(|plan| match cache {
                Some(cache) => plan.with_kernel_ids(&cache.integer_ids),
                None => plan,
            })
        };

        if pipeline.fusion == FusionMode::Required
            && let Err(reason) = &prepared
        {
            return Err(invalid(reason));
        }
        let mut account = crate::budget::Account::new(
            u64::from(batch.row_count()),
            batch.logical_bytes()?,
            if pipeline.projections.is_empty() {
                1
            } else {
                u64::from(batch.row_count()).max(u64::from(!aggregate_refs.is_empty()))
            },
        );
        match &prepared {
            Ok(plan) => plan.account(&mut account)?,
            Err(_) => {
                for predicate in &pipeline.filters {
                    account.expression(predicate, false)?;
                    account.selection(self.selection_plan(batch.row_count())?)?;
                }
                for (_, program) in &pipeline.projections {
                    account.expression(program, true)?;
                }
                if let Some(reduction) = &reduction {
                    account.aggregates(&aggregate_refs, reduction)?;
                }
            }
        }
        Ok(PreparedPipeline {
            fusion: prepared,
            reduction,
            estimate: account.finish()?,
        })
    }
    fn submit_pipeline(
        &self,
        pipeline: &Pipeline,
        batch: &DeviceBatch,
        parameters: &Parameters,
        plan: PreparedPipeline,
        uploaded: bool,
    ) -> Result<DevicePipeline, ExecutionError> {
        let engine = self.without_budget();
        let invalid = |reason| ExecutionError::InvalidPipeline { reason };
        let PreparedPipeline {
            fusion: prepared,
            reduction,
            estimate,
        } = plan;
        let projection_refs: Vec<_> = pipeline
            .projections
            .iter()
            .map(|(n, p)| (n.as_str(), p))
            .collect();
        let aggregate_refs: Vec<_> = pipeline
            .aggregates
            .iter()
            .map(|(n, a)| (n.as_str(), a.clone()))
            .collect();
        let mut graph = StageGraph::default();
        let source = graph.push(
            if uploaded {
                StageKind::Upload
            } else {
                StageKind::ResidentInput
            },
            Vec::new(),
        );
        let mut dense = None;
        let mut selected = None;
        let mut selection = None;
        let mut terminals = Vec::new();
        let aggregates = match prepared {
            Ok(plan) => {
                let (first, merges) = plan.launches();
                let mut last = source;
                if first != 0 {
                    last = graph.push(StageKind::FusedAggregatePartial, vec![source]);
                }
                for _ in 0..merges {
                    last = graph.push(StageKind::AggregateMerge, vec![last]);
                }
                terminals.push(last);
                Some(plan.submit(&engine, batch, &aggregate_refs, parameters)?)
            }
            Err(reason) => {
                if pipeline.fusion == FusionMode::Required {
                    return Err(invalid(reason));
                }
                graph.fusion_reason = Some(reason);
                // The first submission of a filtered pipeline compiles its first
                // WHERE, its selection stages and its selected projections in one
                // parallel batch, rather than each at its own first launch.
                if batch.row_count() != 0
                    && let Some(first) = pipeline.filters.first()
                {
                    engine.queue_compile(
                        Box::new(engine.expression_kernel(first, batch.layout(first), false)),
                        || {
                            let mut rest = engine
                                .selection_kernels(batch.row_count())
                                .unwrap_or_default();
                            rest.extend(projection_refs.iter().map(|&(_, program)| {
                                Box::new(engine.expression_kernel(
                                    program,
                                    batch.layout(program),
                                    true,
                                )) as Box<dyn CubeKernel>
                            }));
                            rest
                        },
                    );
                }
                let mut current = source;
                for predicate in &pipeline.filters {
                    let next = if let Some(parent) = &selection {
                        engine.filter_selected(predicate, batch, parent, parameters)?
                    } else {
                        engine.select_resident(predicate, batch, parameters)?
                    };
                    if batch.row_count() != 0 {
                        current = graph.push(StageKind::Predicate, vec![current]);
                        let levels = next.stats().scan_levels;
                        for _ in 0..levels {
                            current = graph.push(StageKind::Scan, vec![current]);
                        }
                        for _ in 1..levels {
                            current = graph.push(StageKind::AddOffsets, vec![current]);
                        }
                        current = graph.push(StageKind::Scatter, vec![current]);
                    }
                    selection = Some(next);
                }
                if !projection_refs.is_empty() {
                    if let Some(s) = &selection {
                        selected = Some(engine.project_selected(
                            batch,
                            s,
                            &projection_refs,
                            parameters,
                        )?);
                    } else {
                        dense = Some(
                            engine.execute_many_resident(
                                &pipeline
                                    .projections
                                    .iter()
                                    .map(|(_, p)| p.clone())
                                    .collect::<Vec<_>>(),
                                batch,
                                parameters,
                            )?,
                        );
                    }
                    for _ in &pipeline.projections {
                        terminals.push(if batch.row_count() != 0 {
                            graph.push(StageKind::Projection, vec![current])
                        } else {
                            current
                        });
                    }
                }
                if aggregate_refs.is_empty() {
                    None
                } else {
                    for (_, a) in &aggregate_refs {
                        let mut last = current;
                        if a.program().is_some() && batch.row_count() != 0 {
                            last = graph.push(StageKind::Projection, vec![last]);
                            for level in 0..reduction
                                .as_ref()
                                .expect("reduction plan")
                                .stats
                                .reduction_levels
                            {
                                last = graph.push(
                                    if level == 0 {
                                        StageKind::AggregatePartial
                                    } else {
                                        StageKind::AggregateMerge
                                    },
                                    vec![last],
                                );
                            }
                        }
                        terminals.push(last);
                    }
                    Some(if let Some(s) = &selection {
                        engine.aggregate_selected(batch, s, &aggregate_refs, parameters)?
                    } else {
                        engine.aggregate_resident(batch, &aggregate_refs, parameters)?
                    })
                }
            }
        };
        if terminals.is_empty() {
            // Filter-only: the selection is the result.
            terminals.push(graph.stages.len() - 1);
        }
        graph.push(StageKind::Materialize, terminals);
        debug_assert_eq!(estimate.stages, graph.stages.len() as u64);
        Ok(DevicePipeline {
            client: self.client.clone(),
            source: batch.source.clone(),
            rows: batch.row_count(),
            selection,
            dense,
            selected,
            aggregates,
            fields: pipeline
                .projections
                .iter()
                .map(|(n, p)| Field::new(n, p.output_type()).with_nullable(p.output_nullable()))
                .collect(),
            graph,
            estimate,
        })
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
mod tests {
    use super::{FusionMode, Pipeline};
    use crate::{
        Aggregate, Batch, ColumnData, DataType, ExecutionError, Executor, Parameters, Schema, col,
        prepare,
    };
    use cubecl::Device;
    use std::sync::Arc;
    fn failure(device: Device) {
        let e = Executor::new(device.client()).unwrap();
        let schema = Schema::new(&[("x", DataType::I32)], &[]).unwrap();
        let x = prepare(&col("x"), &schema).unwrap();
        let pred = prepare(&col("x").eq_expr(col("x")), &schema).unwrap();
        let batch = e
            .upload(
                &Batch::new(2)
                    .with_column("x", ColumnData::I32(&[1, 2]))
                    .unwrap(),
            )
            .unwrap();
        let query = Pipeline::new()
            .filter(pred)
            .project("x", x.clone())
            .aggregate("sum", Aggregate::Sum(x))
            .fusion(FusionMode::Unfused);
        let mut out = e
            .execute_pipeline(&query, &batch, &Parameters::new())
            .unwrap();
        out.complete().unwrap();
        let marker = crate::selection::completion_tests::rejected_handle(&e.client, e.settings());
        Arc::get_mut(&mut out.selected.as_mut().unwrap().outputs).unwrap()[0]
            .submitted
            .retained
            .push(marker);
        let before = e.stats();
        assert!(matches!(out.materialize(), Err(ExecutionError::Backend(_))));
        // The count is read while waiting for the work. It is not used, and the
        // rows are not read.
        let after = e.stats();
        assert_eq!(after.readback_bytes - before.readback_bytes, 4);
        assert_eq!(after.kernel_launches, before.kernel_launches);
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_pipeline_checks_every_branch() {
        failure(Device::cpu().unwrap());
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_pipeline_checks_every_branch() {
        failure(Device::metal(Default::default()).unwrap());
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "compile_batch_tests.rs"]
mod compile_batch_tests;
