//! Explicit prepared queries bound to immutable Arrow snapshots.
use super::{SharedSubplanExec, result_cache};
use datafusion::{
    arrow::record_batch::RecordBatch,
    common::{
        Result,
        tree_node::{TreeNode, TreeNodeRecursion},
    },
    execution::TaskContext,
    physical_plan::{ExecutionPlan, collect, execution_plan::reset_plan_states},
    prelude::SessionContext,
};
use std::sync::Arc;

/// A prepared query over the immutable memory tables visible at preparation.
///
/// Replacing a registered table does not change this handle's snapshot.
/// Drop and prepare another handle to observe new data or configuration.
/// The handle retains its input buffers, engine, runtime and configuration.
/// It never caches final answers. Each execution gets a new task and resets
/// execution state from a template that is never itself executed.
///
/// Only deterministic snapshot subtrees and pure sorts qualify.
/// Shared subplans, dynamic filters, recursive and unknown operators are
/// rejected. These restrictions also apply to CPU-only plans.
pub struct SnapshotQuery {
    template: Arc<dyn ExecutionPlan>,
    state: datafusion::execution::SessionState,
}

impl SnapshotQuery {
    /// Plan SQL once. Returns `None` when plan reuse is unsupported.
    pub async fn prepare(ctx: &SessionContext, sql: &str) -> Result<Option<Self>> {
        let state = ctx.state();
        // SessionState clones share catalogs. SessionContext::sql executes
        // statements such as CREATE TABLE before returning the DataFrame.
        let logical = state.create_logical_plan(sql).await?;
        if datafusion::execution::context::SQLOptions::new()
            .with_allow_ddl(false)
            .with_allow_dml(false)
            .with_allow_statements(false)
            .verify_plan(&logical)
            .is_err()
        {
            return Ok(None);
        }
        // Stable functions such as now() can fold to literals during planning.
        // Check before optimization so every execution cannot inherit a clock
        // value evaluated only when this handle was prepared.
        let mut immutable = true;
        logical.apply_with_subqueries(|plan| {
            plan.apply_expressions(|expr| {
                expr.apply(|expr| {
                    use datafusion::logical_expr::{Expr, Volatility};
                    match expr {
                        Expr::ScalarFunction(f) => {
                            immutable &= f.func.signature().volatility == Volatility::Immutable
                        }
                        Expr::ScalarVariable(..) => immutable = false,
                        _ => (),
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
            })?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        if !immutable {
            return Ok(None);
        }
        let template = state.create_physical_plan(&logical).await?;
        let mut unsupported = false;
        template.apply(|p| {
            unsupported |= p.is::<SharedSubplanExec>()
                || !p.dynamic_expressions_produced().is_empty()
                || p.downcast_ref::<super::CubeHashJoinExec>()
                    .is_some_and(|j| !j.hash_join().dynamic_expressions_produced().is_empty());
            Ok(TreeNodeRecursion::Continue)
        })?;
        if !result_cache::reusable(&template) || unsupported {
            return Ok(None);
        }
        Ok(Some(Self { template, state }))
    }

    /// Measured placement applied when the template was prepared.
    pub fn applied_choice(&self, model: &super::QueryCostModel) -> Option<super::QueryCostChoice> {
        model.applied_choice(&self.template)
    }

    /// Execute the pinned snapshot with fresh operator and task state.
    pub async fn collect(&self) -> Result<Vec<RecordBatch>> {
        let plan = self.execution_plan()?;
        collect(plan, self.task_context()).await
    }

    /// Rebuild execution state, for callers that stream or inspect the plan.
    pub fn execution_plan(&self) -> Result<Arc<dyn ExecutionPlan>> {
        reset_plan_states(self.template.clone())
    }

    /// A new task using the runtime and session configuration captured here.
    pub fn task_context(&self) -> Arc<TaskContext> {
        self.state.task_ctx()
    }
}
