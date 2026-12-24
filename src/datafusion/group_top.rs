//! `ORDER BY an aggregate LIMIT k` above a GROUP BY on the device.
//!
//! The sort keeps `k` groups, so the aggregate below it may leave out groups
//! that cannot be among them. It still returns more than `k`, in no order, and
//! the sort stays: it decides between equal values, by its other expressions.
use super::{
    CubeGroupAggregateExec,
    global::{GlobalPlan, Kind, OutputColumn, Total},
};
use crate::group_top::TopGroups;
use ::datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TreeNode},
    },
    physical_expr::expressions::Column,
    physical_plan::{
        ExecutionPlan, coalesce_partitions::CoalescePartitionsExec,
        execution_plan::replace_children_if_necessary, projection::ProjectionExec,
        sorts::sort::SortExec,
    },
};
use std::sync::Arc;

/// More groups than this are read with all the others.
const MAX_FIRST: usize = 1 << 14;

/// The order by one aggregate of a GROUP BY.
#[derive(Clone, Copy, Debug)]
pub(super) struct TopOrder {
    /// Position among the plan's aggregate outputs.
    output: usize,
    descending: bool,
    nulls_first: bool,
    /// How many groups are kept.
    pub(super) groups: u32,
}

impl TopOrder {
    /// The same order by the state of `plan`, which must give each group a
    /// 64-bit value. `None` when it does not, or may not.
    pub(super) fn on_device(self, plan: &GlobalPlan) -> Option<TopGroups> {
        let rows = i128::from(plan.inspection.input_upper_bound);
        let (aggregate, base) = match plan.outputs.get(self.output)? {
            // An I32 sum has room for the most rows a table accepts.
            &OutputColumn::Direct(at, Kind::Count | Kind::Sum) => (at, 0),
            // The word of a MIN or MAX is 2^31 above its I32 state.
            &OutputColumn::Direct(at, Kind::Min | Kind::Max) => (at, i64::from(i32::MIN)),
            // Ranks tell small numbers best: a shifted state counts from the
            // least value of the column, so the word itself is right.
            &OutputColumn::Shifted { entry, offset, .. } => {
                let shifted = offset != 0;
                (entry, if shifted { 0 } else { i64::from(i32::MIN) })
            }
            OutputColumn::Sum { total, .. } => match *total {
                Total::Narrow { sum, .. } => (sum, 0),
                // No sum leaves the I64 range: none that fails is left out.
                Total::Offset { sum, base, .. }
                    if rows.checked_mul(base.abs() + (1 << 31))? < 1 << 62 =>
                {
                    (sum, i64::try_from(base).ok()?)
                }
                _ => return None,
            },
            OutputColumn::Avg(..) => return None,
        };
        Some(TopGroups {
            aggregate,
            base,
            descending: self.descending,
            nulls_first: self.nulls_first,
            groups: self.groups,
        })
    }
}

/// Tells the aggregates below a sort with a limit which groups it keeps.
pub(super) fn rewrite(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    let found = plan.transform_down(|plan| {
        Ok(match below(&plan)? {
            Some(plan) => Transformed::yes(plan),
            None => Transformed::no(plan),
        })
    })?;
    Ok(found.data)
}

fn below(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(sort) = plan.downcast_ref::<SortExec>() else {
        return Ok(None);
    };
    let Some(limit) = sort.fetch().filter(|&k| k > 0 && k <= MAX_FIRST) else {
        return Ok(None);
    };
    let first = sort.expr().first();
    let Some(column) = first.expr.downcast_ref::<Column>() else {
        return Ok(None);
    };
    // Through the nodes that keep every row and change no value.
    let mut at = column.index();
    let mut above = vec![plan.clone()];
    let mut node = sort.input().clone();
    let aggregate = loop {
        if let Some(aggregate) = node.downcast_ref::<CubeGroupAggregateExec>() {
            break aggregate;
        }
        if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
            let Some(from) = projection.expr()[at].expr.downcast_ref::<Column>() else {
                return Ok(None);
            };
            at = from.index();
        } else if !node.is::<CoalescePartitionsExec>() || node.fetch().is_some() {
            return Ok(None);
        }
        let input = node.children()[0].clone();
        above.push(node);
        node = input;
    };
    let Some(output) = at.checked_sub(aggregate.plan.key_outputs.len()) else {
        return Ok(None);
    };
    let order = TopOrder {
        output,
        descending: first.options.descending,
        nulls_first: first.options.nulls_first,
        groups: limit as u32,
    };
    let Some(aggregate) = aggregate.with_top(order) else {
        return Ok(None);
    };
    let mut node: Arc<dyn ExecutionPlan> = Arc::new(aggregate);
    for parent in above.into_iter().rev() {
        node = replace_children_if_necessary(parent, vec![node])?;
    }
    Ok(Some(node))
}
