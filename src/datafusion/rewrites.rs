//! Plan rewrites whose operators run on the CPU. They need no executor, so a
//! build without any CubeCL runtime has them too.
use super::{
    JoinResultCache, exec,
    profile::{Capture, planning_span},
    result_cache,
};
use ::datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    physical_plan::ExecutionPlan,
};
use std::sync::Arc;

/// What [`super::AdapterOptions`] turned on; nothing by default.
#[derive(Clone, Debug, Default)]
pub(crate) struct Rewrites {
    /// Push semi joins to where their key enters the plan (G25).
    pub(crate) semi_pushdown: bool,
    pub(crate) magic_sets: bool,
    /// Propagate exact key domains through inner join chains independently
    /// of device join placement.
    pub(crate) join_domains: Option<bool>,
    /// Snapshot rows from which a CPU filter's conjuncts are evaluated in
    /// stages ordered by their sampled cost; 0: never.
    pub(crate) filter_order: u64,
    /// Estimated rows up to which hash join builds are collected; 0: never.
    pub(crate) collected_builds: u64,
    /// Estimated build rows from which a join may build on its other input
    /// filtered by a key set instead; 0: never.
    pub(crate) key_filtered_builds: u64,
    /// Probe rows from which a join may test them against a bitmap of its
    /// build's keys first; 0: never.
    pub(crate) key_bitmaps: u64,
    /// Estimated input rows from which a limited GROUP BY looks up the
    /// columns its key determines after the limit; 0: never.
    pub(crate) late_columns: u64,
    /// Estimated input rows from which a GROUP BY strings of one side of a
    /// join adds up the other side by the join's key first; 0: never.
    pub(crate) early_groups: u64,
    /// Rows from which the partitions of a memory scan share them; 0: never.
    pub(crate) balanced_scans: u64,
    /// Build rows per key value from which a collected build is addressed
    /// directly; 0: the session's setting.
    pub(crate) direct_join_density: f64,
    /// Input rows bound from which a CPU GROUP BY on one integer key runs as
    /// a radix aggregate; 0: never.
    pub(crate) radix_aggregates: u64,
    /// Input rows bound from which a CPU aggregate with few groups runs in one
    /// pass with the filters and projections below it; 0: never.
    pub(crate) fused_aggregates: u64,
    /// Rows of a table from which the decimals that joins only take along are
    /// cached narrow; 0: never.
    pub(crate) narrow_payloads: u64,
    /// Input rows bound from which a sort that keeps many rows runs as a radix
    /// sort; 0: never.
    pub(crate) radix_sorts: u64,
    /// Compute window functions on whole columns.
    pub(crate) direct_windows: bool,
    /// Compute the levels of a recursive query without a plan for each.
    pub(crate) direct_recursion: bool,
    /// Stream aggregates over clustered memory snapshots (G25).
    pub(crate) clustered_aggregates: bool,
    /// Bytes one shared subplan may buffer; zero disables sharing.
    pub(crate) shared_subplans: u64,
    pub(crate) result_cache: Option<JoinResultCache>,
}

impl Rewrites {
    /// Rewrite `plan`, placing what `engine` supports on its device.
    pub(super) fn apply(
        &self,
        mut plan: Arc<dyn ExecutionPlan>,
        engine: Option<&Arc<exec::Engine>>,
        capture: &mut Capture,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Before the others, which then see what a recursive term reads once.
        if self.direct_recursion {
            let _span = planning_span("direct_recursion");
            // Without a cost model, joins run where they were placed.
            let placed = engine
                .is_some_and(|e| e.joins == super::Placement::Device && e.cost_model.is_none());
            plan = super::recursion::rewrite(plan, !placed)?;
        }
        // Scans of narrow columns were made for this operator, and the
        // rewrites below know nothing about them. Placement does: it takes a
        // fused aggregate to the device where the cost model is for that.
        if self.fused_aggregates > 0 {
            let _span = planning_span("fused_scans");
            plan = super::fused::rewrite(plan, self.fused_aggregates, true)?;
        }
        if self.semi_pushdown {
            let _span = planning_span("semi_pushdown");
            plan = super::semi_pushdown::rewrite(plan)?;
        }
        if self.magic_sets {
            let _span = planning_span("magic_sets");
            plan = super::magic_set::rewrite(plan)?;
        }
        if self.shared_subplans > 0 {
            let _span = planning_span("widen_shared_subplans");
            plan = super::shared::widen(plan, self.shared_subplans)?;
        }
        if self
            .join_domains
            .unwrap_or_else(|| engine.is_some_and(|e| e.joins == super::Placement::Device))
        {
            let _span = planning_span("join_domains");
            plan = super::semijoin::rewrite(plan)?;
        }
        let cache = self.result_cache.as_ref();
        plan = {
            let _span = planning_span("device_placement");
            match (engine, cache) {
                (Some(engine), _) => exec::place(plan, engine, cache, capture)?,
                (None, Some(cache)) => cached_scalars(plan, cache)?,
                (None, None) => plan,
            }
        };
        // After placement: only aggregates left on CPU. The fused ones first:
        // they replace the partial aggregate the others look for.
        if self.fused_aggregates > 0 {
            let _span = planning_span("fused_aggregates");
            plan = super::fused::rewrite(plan, self.fused_aggregates, false)?;
        }
        if self.radix_aggregates > 0 {
            let _span = planning_span("radix_aggregates");
            plan = super::radix::rewrite(plan, self.radix_aggregates)?;
        }
        // The rest are streamed.
        if self.clustered_aggregates {
            let _span = planning_span("clustered_aggregates");
            plan = super::clustered::rewrite(plan)?;
        }
        // Only CPU filters are left, and placement has its estimates. The
        // rewrites below see the stages; their plain parents are cheap to
        // build again.
        if self.filter_order > 0 {
            let _span = planning_span("filter_order");
            plan = super::filter_order::rewrite(plan, self.filter_order)?;
        }
        // Before the result cache, which then wraps each shared join.
        if self.shared_subplans > 0 {
            let _span = planning_span("share_subplans");
            plan = super::shared::share(plan, self.shared_subplans)?;
        }
        if self.collected_builds > 0 {
            let _span = planning_span("share_views");
            plan = super::collected::share_views(plan)?;
        }
        if let Some(cache) = &self.result_cache {
            let _span = planning_span("result_cache");
            plan = result_cache::wrap(plan, cache)?;
        }
        // Before those that look through it.
        if self.balanced_scans > 0 {
            let _span = planning_span("balanced_scans");
            plan = super::balanced::rewrite(plan, self.balanced_scans)?;
        }
        // Last: the rewrites above look for the joins themselves.
        if self.key_bitmaps > 0 {
            let _span = planning_span("key_bitmaps");
            plan = super::key_bitmap::rewrite(plan, self.key_bitmaps)?;
        }
        if self.direct_join_density > 0.0 {
            let _span = planning_span("direct_joins");
            plan = super::direct_join::rewrite(plan, self.direct_join_density)?;
        }
        // The rewrites above share equal aggregates, which these are not.
        if engine.is_some() {
            let _span = planning_span("first_groups");
            plan = super::group_top::rewrite(plan)?;
        }
        // After that one, which looks for sorts with a limit.
        if self.radix_sorts > 0 {
            let _span = planning_span("radix_sorts");
            plan = super::first_rows::rewrite(plan, self.radix_sorts)?;
            plan = super::sort::rewrite(plan, self.radix_sorts)?;
        }
        if self.direct_windows {
            let _span = planning_span("direct_windows");
            plan = super::window::rewrite(plan)?;
        }
        Ok(plan)
    }
}

/// Read the scalar joins the cache already holds.
fn cached_scalars(
    plan: Arc<dyn ExecutionPlan>,
    cache: &JoinResultCache,
) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan
        .transform_down(|plan| {
            Ok(match result_cache::cached_scalar(&plan, cache) {
                Some(cached) => Transformed::new(cached, true, TreeNodeRecursion::Jump),
                None => Transformed::no(plan),
            })
        })?
        .data)
}
