//! Optional DataFusion integration, pinned to DataFusion 55.2 / Arrow 59.2.
//!
//! Registration preserves DataFusion's default planning pipeline. Only an
//! explicitly supplied executor enables supported device fragments.

mod batch_policy;
mod capability;
mod capture;
mod completion_mode;
mod diagnostics;
mod exec;
mod fragment;
mod global;
mod observation;
mod resources;
mod snapshot;
pub use crate::profiling::ProfilingMode;
pub use batch_policy::{BatchPolicy, BatchPolicyError};
pub use capability::{TranslatedExpression, Unsupported, translate_expression};
pub use capture::{CapturedPartition, SubmittedStageGraph};
pub use completion_mode::{AggregateCompletionMode, MAX_WINDOW_REQUESTS};
pub use diagnostics::{
    Placement, PlacementDecision, PlacementMode, PlacementReport, placement_report,
};
pub use exec::CubeExec;
pub use fragment::{FragmentInspection, inspect_fragment};
pub use global::{CubeAggregateExec, GlobalAggregateInspection, inspect_global_aggregate};
pub use resources::{ResourceSnapshot, SharedLimits, SharedResourceError, SharedResources};
pub use snapshot::{ExecutionSnapshot, SnapshotMetadata, execution_snapshot};

use std::sync::Arc;

use ::datafusion::{
    common::{Result, config::ConfigOptions},
    execution::session_state::SessionStateBuilder,
    physical_optimizer::{PhysicalOptimizerRule, sanity_checker::SanityCheckPlan},
    physical_plan::ExecutionPlan,
};

/// SQL adapter configuration. Disabled by default; existing sessions are unchanged.
#[derive(Clone, Debug, Default)]
pub struct AdapterOptions {
    pub enabled: bool,
    pub(crate) profiling_mode: ProfilingMode,
    pub(crate) batch_policy: Option<BatchPolicy>,
    pub(crate) engine: Option<Arc<exec::Engine>>,
    pub(crate) placement_mode: PlacementMode,
}

impl AdapterOptions {
    /// Register CPU-only SQL planning without device placement.
    pub fn planning_only() -> Self {
        Self {
            enabled: true,
            profiling_mode: ProfilingMode::Off,
            batch_policy: None,
            engine: None,
            placement_mode: PlacementMode::OptIn,
        }
    }

    /// Explicit opt-in. Clones share one in-flight device request across queries.
    pub fn with_executor(executor: crate::Executor) -> Self {
        Self::with_resources(executor, SharedResources::default())
    }

    /// Share one admission gate and logical byte limits with other adapters.
    pub fn with_resources(executor: crate::Executor, resources: SharedResources) -> Self {
        Self {
            enabled: true,
            profiling_mode: ProfilingMode::Off,
            batch_policy: None,
            engine: Some(Arc::new(exec::Engine::with_resources(executor, resources))),
            placement_mode: PlacementMode::OptIn,
        }
    }
    /// Explicitly configure source granularity and cap actual device-worker input rows.
    /// Does not enable a disabled adapter or coalesce/split any input internally.
    /// Registration changes the session batch size, including CPU operators/sources.
    /// Rebuild queries to apply it; already-rewritten plans retain their engine.
    pub fn with_batch_policy(mut self, policy: BatchPolicy) -> Self {
        self.batch_policy = Some(policy);
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).batch_policy = Some(policy);
        }
        self
    }
    /// Queue at most two original global-aggregate input batches before checked
    /// completion. Explicit opt-in; shared caps, admission and final EOF output
    /// remain enforced. Device profiling retains its per-batch windows.
    pub fn with_aggregate_completion_mode(mut self, mode: AggregateCompletionMode) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).aggregate_completion = mode;
        }
        self
    }
    /// Let a `Windowed` completion retain up to `requests` original batches
    /// (clamped to `2..=MAX_WINDOW_REQUESTS`; default 2). Explicit opt-in.
    ///
    /// A window past two requests only polls its next input batch while the
    /// shared limits still have room for the largest request this stream has
    /// admitted: host bytes for one more such request, device bytes for every
    /// request in the window, and one more request slot. It also keeps a
    /// base window (two request slots) free for every other active stream and
    /// for one stream yet to start, plus host/device bytes for each other active
    /// stream's next requests, so a large window does not make concurrent
    /// queries fail admission. Admission is unchanged: a
    /// later batch larger than predicted is rejected exactly as an explicit
    /// window under tight caps is, with no fallback or retry.
    pub fn with_aggregate_window_requests(mut self, requests: usize) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).aggregate_window_requests = requests.clamp(
                completion_mode::DEFAULT_WINDOW_REQUESTS,
                MAX_WINDOW_REQUESTS,
            );
        }
        self
    }
    /// Enable fine-grained SQL worker diagnostics. Host adds no synchronization;
    /// Device adds coarse backend windows and boundary synchronization. Existing
    /// rewritten plans retain their engine; rebuild queries to change this mode.
    pub fn with_profiling_mode(mut self, mode: ProfilingMode) -> Self {
        self.profiling_mode = mode;
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).profiling_mode = mode;
        }
        self
    }
    /// Retain the first `limit` submitted stage graphs per node/partition (max 64).
    /// Zero disables capture (default). Graphs over 4096 stages are omitted and
    /// counted; this bounds diagnostics without changing execution. No clocks,
    /// device calls or device synchronization are added. Rebuild plans to change it.
    /// Graphs describe successful submission, before checked completion/export.
    pub fn with_stage_graph_capture(mut self, limit: usize) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).stage_graph_limit = limit.min(64);
        }
        self
    }
    /// Attach a query-local host timeline to newly rewritten plans. Default is
    /// None. Use a fresh context/plan per query, keep its execution parent alive
    /// through collect/drain, then seal/export the trace. No extra device calls.
    pub fn with_trace_context(mut self, context: crate::trace::TraceContext) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).trace = Some(context);
        }
        self
    }
    /// Place filter/projection fragments, whose output is proportional to their
    /// input rows, on the device (default) or keep them on CPU. Global
    /// aggregates are placed as before. Measured on Apple M1, such fragments
    /// were 1.7-2x slower on Metal than DataFusion CPU at 64K, 1M and 8M rows:
    /// they upload their input and read back as much again. The placement
    /// report marks kept fragments `placement_policy`, which
    /// [`PlacementMode::RequireCandidates`] does not treat as a failure.
    /// Rebuild queries to apply it.
    pub fn with_row_fragment_placement(mut self, placement: Placement) -> Self {
        if let Some(engine) = &mut self.engine {
            Arc::make_mut(engine).row_fragments = placement;
        }
        self
    }
    pub fn with_placement_mode(mut self, mode: PlacementMode) -> Self {
        self.placement_mode = mode;
        self
    }
}

/// Add the adapter after the builder's standard physical optimizer rules, then
/// validate the resulting properties. Does not replace the default rule set.
pub fn register(mut builder: SessionStateBuilder, options: AdapterOptions) -> SessionStateBuilder {
    if !options.enabled {
        return builder;
    }
    if let Some(policy) = options.batch_policy {
        let config = builder.config().take().unwrap_or_default();
        builder = builder.with_config(config.with_batch_size(policy.source_rows()));
    }
    builder
        .with_physical_optimizer_rule(Arc::new(CubeRule { options }))
        .with_physical_optimizer_rule(Arc::new(SanityCheckPlan::new()))
}

#[derive(Debug)]
struct CubeRule {
    options: AdapterOptions,
}

impl PhysicalOptimizerRule for CubeRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if self.options.placement_mode == PlacementMode::CpuOnly {
            return exec::restore_cpu(plan);
        }
        if self.options.placement_mode == PlacementMode::RequireCandidates {
            diagnostics::require(&placement_report(plan.clone(), &self.options)?)?;
        }
        match &self.options.engine {
            Some(engine) => exec::rewrite(plan, engine),
            None => Ok(plan),
        }
    }

    fn name(&self) -> &str {
        "cuberel"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
