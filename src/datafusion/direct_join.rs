//! Address one join's build directly by its key
//! (`docs/experiments/roadmap-2026-12.md`, Q5、Q7、Q8).
//!
//! DataFusion replaces a hash table by an array over the key's range when the
//! session's density says so. The density that pays off depends on the probe:
//! the array costs its size once, and every probe row saves a hash and a
//! lookup. TPC-H Q5 probes 450K orders with 60M lineitem rows: 250 ms of CPU
//! instead of 660, for an array at 0.8% density. Q7 probes the same range
//! with 15M rows and loses.
//!
//! [`DirectBuildExec`] runs one join with a larger range allowed: around the
//! join it hands down a task context with that setting, around the join's
//! inputs the original one, by whose identity shared subplans and the caches
//! recognize one execution.
use super::estimate;
use ::datafusion::{
    common::{
        JoinType, NullEquality, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, TaskContext},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        ReplaceChildrenOptions,
        joins::{HashJoinExec, PartitionMode},
    },
};
use std::{fmt, sync::Arc};

/// Largest key range addressed: 256 MB of array.
const MAX_RANGE: usize = 64 << 20;
/// Fewest build rows: the hash table of fewer fits the L1 cache, which an
/// array over a wide range does not. Probing TPC-H Q17's 2K rows took 40-60%
/// more CPU in an array, Q8's 13K less.
const MIN_BUILD: f64 = 8192.0;
/// Probe rows with a key, per value of the range.
const MIN_PROBE: f64 = 0.5;

/// Whether `join`, left to its hash table at `density`, should address its
/// build directly.
fn pays_off(join: &HashJoinExec, density: f64) -> bool {
    let [(key, _)] = join.on() else {
        return false;
    };
    let Some(key) = key.downcast_ref::<Column>() else {
        return false;
    };
    // A residual filter looks at every match, and dominates the probe.
    if *join.partition_mode() != PartitionMode::CollectLeft
        || !matches!(join.join_type(), JoinType::Inner | JoinType::RightSemi)
        || join.null_equality() != NullEquality::NullEqualsNothing
        || join.filter().is_some()
        || !join
            .left()
            .schema()
            .field(key.index())
            .data_type()
            .is_integer()
    {
        return false;
    }
    let (Some(build), Some(probe)) = (estimate::rows(join.left()), estimate::rows(join.right()))
    else {
        return false;
    };
    build >= MIN_BUILD
        && estimate::key_range(join.left(), key.index()).is_some_and(|range| {
            range <= MAX_RANGE as f64 && build <= range * density && probe >= range * MIN_PROBE
        })
}

/// Wrap the joins whose build is worth addressing directly, though `density`,
/// the session's setting, leaves them to a hash table.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    density: f64,
) -> Result<Arc<dyn ExecutionPlan>> {
    if plan.is::<DirectBuildExec>() {
        return Ok(plan);
    }
    let originals: Vec<_> = plan.children().into_iter().cloned().collect();
    let mut children = originals
        .iter()
        .map(|c| rewrite(c.clone(), density))
        .collect::<Result<Vec<_>>>()?;
    let direct = plan
        .downcast_ref::<HashJoinExec>()
        .is_some_and(|j| pays_off(j, density));
    if direct {
        for child in &mut children {
            *child = Arc::new(DirectBuildExec {
                input: child.clone(),
                role: Role::Input,
            });
        }
    }
    let changed = children
        .iter()
        .zip(&originals)
        .any(|(a, b)| !Arc::ptr_eq(a, b));
    if !changed {
        return Ok(plan);
    }
    let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
    // A device parent that cannot read through the wrapper keeps its input.
    let Ok(rebuilt) = plan.clone().replace_children(children, options) else {
        return Ok(plan);
    };
    Ok(if direct {
        Arc::new(DirectBuildExec {
            input: rebuilt,
            role: Role::Join,
        })
    } else {
        rebuilt
    })
}

/// `plan` with its joins as they were before [`DirectBuildExec`] and
/// [`super::KeyBitmapJoinExec`]: the same rows.
pub(super) fn unwrapped(plan: &Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    if !plan.exists(|p| Ok(p.is::<DirectBuildExec>() || p.is::<super::KeyBitmapJoinExec>()))? {
        return Ok(plan.clone());
    }
    Ok(plan
        .clone()
        .transform_up(|p| {
            if let Some(join) = p.downcast_ref::<super::KeyBitmapJoinExec>() {
                return Ok(Transformed::yes(join.source_plan()));
            }
            Ok(match p.downcast_ref::<DirectBuildExec>() {
                Some(direct) => Transformed::yes(direct.input.clone()),
                None => Transformed::no(p),
            })
        })?
        .data)
}

/// The task context of the execution a direct join belongs to, carried by
/// the one it runs with.
struct Original(Arc<TaskContext>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// Runs its join with [`MAX_RANGE`] allowed.
    Join,
    /// Runs an input of that join as if there were no wrapper.
    Input,
}

/// A hash join that addresses its build directly, or an input of one.
#[derive(Debug)]
pub struct DirectBuildExec {
    input: Arc<dyn ExecutionPlan>,
    role: Role,
}

impl DirectBuildExec {
    fn context(&self, context: Arc<TaskContext>) -> Arc<TaskContext> {
        let config = context.session_config();
        match self.role {
            Role::Input => config
                .get_extension::<Original>()
                .map_or(context, |original| original.0.clone()),
            Role::Join => {
                let mut config = config.clone();
                config
                    .options_mut()
                    .execution
                    .perfect_hash_join_small_build_threshold = MAX_RANGE;
                Arc::new(TaskContext::new(
                    context.task_id(),
                    context.session_id(),
                    config.with_extension(Arc::new(Original(context.clone()))),
                    context.scalar_functions().clone(),
                    context.higher_order_functions().clone(),
                    context.aggregate_functions().clone(),
                    context.window_functions().clone(),
                    context.runtime_env(),
                ))
            }
        }
    }
}

impl DisplayAs for DirectBuildExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.role {
            Role::Join => write!(f, "DirectBuildExec: max_range={MAX_RANGE}"),
            Role::Input => write!(f, "DirectBuildExec: input"),
        }
    }
}

impl ExecutionPlan for DirectBuildExec {
    fn name(&self) -> &'static str {
        "DirectBuildExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(super::exec::execution("DirectBuildExec needs one child"));
        }
        Ok(Arc::new(Self {
            input: children.remove(0),
            role: self.role,
        }))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.input.execute(partition, self.context(context))
    }
}
