//! Filter a hash join's probe side inside its key
//! (`docs/roadmap-2026-12.md`, Q5、Q7、Q8).
//!
//! `J(B, Filter(p, T)) ON b = t` copies every column of the rows `p` keeps,
//! and the join then copies the ones that match. When few of them match,
//! `J(B, T) ON b = CASE WHEN p THEN t END` copies only those: a row `p` drops
//! gets a NULL key, which matches nothing. TPC-H Q7 copied 18M of 60M
//! lineitem rows to keep 1.5M.
//!
//! The probe side must not be preserved by the join, and a NULL key must
//! match nothing. The rewrite runs after placement, on joins left on CPU;
//! [`masked_column`] lets the proofs that run later read the key.
use super::{
    estimate,
    semi_pushdown::{changes_between_reads, same_shape},
};
use ::datafusion::{
    common::{
        JoinSide, JoinType, NullEquality, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    physical_expr::{
        PhysicalExpr,
        expressions::{CaseExpr, Column, DynamicFilterPhysicalExpr},
    },
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties,
        filter::FilterExec,
        joins::{
            HashJoinExec,
            utils::{ColumnIndex, JoinFilter},
        },
    },
};
use std::sync::Arc;

/// Largest fraction of the filtered rows that may find a match: above it the
/// filter's copy is cheap next to what the join copies anyway.
const MAX_MATCHED: f64 = 0.5;
/// Smallest fraction of rows the filter keeps: below it the copy is small,
/// and the join would look at many more rows than now.
const MIN_KEPT: f64 = 0.1;
/// Smallest width of the filter's output row, in bytes. The masked join looks
/// at every row, which took about as long as copying 20 bytes of each: TPC-H
/// Q7's join gains with 52 bytes, Q21's lost with 16.
const MIN_WIDTH: usize = 32;

/// Bytes per row of `plan`'s output; a string view counts its 16 bytes.
fn width(plan: &Arc<dyn ExecutionPlan>) -> usize {
    plan.schema()
        .fields()
        .iter()
        .map(|f| f.data_type().primitive_width().unwrap_or(16))
        .sum()
}

/// The key column of `CASE WHEN p THEN column END`, or of a plain column.
/// A masked key is the column's value or NULL.
pub(super) fn masked_column(key: &Arc<dyn PhysicalExpr>) -> Option<usize> {
    if let Some(case) = key.downcast_ref::<CaseExpr>()
        && case.expr().is_none()
        && case.else_expr().is_none()
        && let [(_, then)] = case.when_then_expr()
    {
        return then.downcast_ref::<Column>().map(Column::index);
    }
    key.downcast_ref::<Column>().map(Column::index)
}

/// Estimated probe rows of `join` whose key is not masked to NULL.
pub(super) fn probe_rows(join: &HashJoinExec) -> Option<f64> {
    let masked = join.on().iter().find_map(|(_, r)| {
        let case = r.downcast_ref::<CaseExpr>()?;
        masked_column(r)?;
        Some(case.when_then_expr()[0].0.clone())
    });
    match masked {
        Some(p) => {
            let kept: Arc<dyn ExecutionPlan> =
                Arc::new(FilterExec::try_new(p, join.right().clone()).ok()?);
            estimate::rows(&kept)
        }
        None => estimate::rows(join.right()),
    }
}

/// Whether an operator of `plan` reads a dynamic filter, perhaps the one the
/// join above fills from its build: the rewritten join fills none.
fn reads_dynamic_filter(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|p| {
        let mut found = false;
        p.apply_expressions(&mut |root| {
            found |= root.exists(|e| Ok(e.is::<DynamicFilterPhysicalExpr>()))?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(found)
    })
}

fn mask(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(Transformed::no(plan));
    };
    let Some(filter) = join.right().downcast_ref::<FilterExec>() else {
        return Ok(Transformed::no(plan));
    };
    // Build columns before the probe's in the output. A join that outputs
    // build rows alone has few columns to copy: on TPC-H Q4, hashing
    // the keys of the dropped rows cost more than copying the kept ones.
    let left_columns = match join.join_type() {
        JoinType::Inner | JoinType::Left => join.left().schema().fields().len(),
        JoinType::RightSemi => 0,
        _ => return Ok(Transformed::no(plan)),
    };
    if join.null_aware
        || join.null_equality() != NullEquality::NullEqualsNothing
        || join.fetch().is_some()
        || reads_dynamic_filter(join.right())?
        || filter.fetch().is_some()
        || changes_between_reads(filter.predicate())
        || !join.on().iter().all(|(_, r)| r.is::<Column>())
    {
        return Ok(Transformed::no(plan));
    }
    let (Some(rows), Some(kept), Some(output)) = (
        estimate::rows(filter.input()),
        estimate::rows(join.right()),
        estimate::rows(&plan),
    ) else {
        return Ok(Transformed::no(plan));
    };
    if rows < min_rows as f64
        || kept < rows * MIN_KEPT
        || output > kept * MAX_MATCHED
        || width(join.right()) < MIN_WIDTH
    {
        return Ok(Transformed::no(plan));
    }

    // The filter's output columns in its input.
    let projection = filter.projection().as_ref();
    let source = |i: usize| projection.map_or(i, |p| p[i]);
    let input = filter.input();
    let schema = input.schema();
    let on = join
        .on()
        .iter()
        .enumerate()
        .map(|(i, (l, r))| {
            let at = source(r.downcast_ref::<Column>().expect("a column").index());
            let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(at).name(), at));
            // One NULL key is enough for the row to match nothing.
            let key = if i == 0 {
                Arc::new(CaseExpr::try_new(
                    None,
                    vec![(filter.predicate().clone(), key)],
                    None,
                )?)
            } else {
                key
            };
            Ok((l.clone(), key))
        })
        .collect::<Result<Vec<_>>>()?;
    let join_filter = join.filter().map(|f| {
        let columns = f
            .column_indices()
            .iter()
            .map(|c| ColumnIndex {
                index: match c.side {
                    JoinSide::Right => source(c.index),
                    _ => c.index,
                },
                side: c.side,
            })
            .collect();
        JoinFilter::new(f.expression().clone(), columns, f.schema().clone())
    });
    let all = left_columns + join.right().schema().fields().len();
    let output_columns: Vec<usize> = match &join.projection {
        Some(p) => p.to_vec(),
        None => (0..all).collect(),
    }
    .into_iter()
    .map(|i| match i.checked_sub(left_columns) {
        Some(right) => left_columns + source(right),
        None => i,
    })
    .collect();
    let masked: Arc<dyn ExecutionPlan> = Arc::new(
        join.builder()
            .reset_state()
            .with_new_children(vec![join.left().clone(), input.clone()])?
            .with_on(on)
            .with_filter(join_filter)
            .with_projection(Some(output_columns))
            .build()?,
    );
    Ok(
        if same_shape(&masked, &plan) && masked.output_ordering() == plan.output_ordering() {
            Transformed::yes(masked)
        } else {
            Transformed::no(plan)
        },
    )
}

/// Move the filter of every eligible probe side of `min_rows` rows or more
/// into the join key.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    // Top down: a join's own estimate reads the filters below it.
    Ok(plan.transform_down(|p| mask(p, min_rows))?.data)
}
