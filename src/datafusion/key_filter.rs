//! Build a join on the input another join's key set makes small
//! (`docs/experiments/roadmap-2026-12.md`, Q9).
//!
//! In `J(B, T) ON b = t`, `B`'s keys can come from a filtered table `S` that
//! was joined below: only `T`'s rows whose `t` is in `S` can match. When the
//! estimate finds those rows few next to the current build,
//! `J(RightSemi(S, T), B)` builds on them and streams `B`. TPC-H Q9 collected
//! 3.3M joined lineitem rows on one thread to probe them with the 8M rows of
//! `partsupp`, 437K of which belong to a part the query reads.
//!
//! `S` is found by [`super::magic_set::key_source`] and evaluated a second
//! time, so it must scan no more rows than `T`. The result is the same rows:
//! every `b` is in `S`, and a NULL key joins nothing on either side.
use super::{
    estimate,
    global::row_bound,
    magic_set::key_source,
    semi_pushdown::{Set, filter_by},
    semijoin::safe_join,
};
use ::datafusion::{
    common::Result,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions,
        joins::{HashJoinExec, PartitionMode},
        projection::ProjectionExec,
    },
};
use std::sync::Arc;

/// How many times smaller than the current build the filtered input must be
/// estimated.
const GAIN: f64 = 2.0;

/// The values of `source`'s column `column`, without its other columns.
fn key_set(source: Arc<dyn ExecutionPlan>, column: usize) -> Result<Set> {
    if source.schema().fields().len() == 1 {
        return Ok(Set::new(source, column));
    }
    let name = source.schema().field(column).name().clone();
    let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new(&name, column));
    let keys = ProjectionExec::try_new(vec![(key, name)], source)?;
    Ok(Set::new(Arc::new(keys), 0))
}

/// `plan`, an inner join DataFusion has not distributed yet, building on one
/// input filtered by the keys of the other. `None` keeps the plan.
pub(super) fn rebuild(
    plan: &Arc<dyn ExecutionPlan>,
    min_build: u64,
    max_build: u64,
    reorder: bool,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    if !safe_join(join) || *join.partition_mode() == PartitionMode::Auto {
        return Ok(None);
    }
    let (Some(left), Some(right)) = (estimate::rows(join.left()), estimate::rows(join.right()))
    else {
        return Ok(None);
    };
    // Join selection has already put the smaller input on the left, unless
    // the estimates are close.
    let build = left.min(right);
    if build < min_build as f64 {
        return Ok(None);
    }
    // (rows left, the filtered input is the left one, set, key column)
    let mut best: Option<(f64, bool, Set, usize)> = None;
    for (l, r) in join.on() {
        let (Some(l), Some(r)) = (l.downcast_ref::<Column>(), r.downcast_ref::<Column>()) else {
            continue;
        };
        for filter_left in [true, false] {
            if !filter_left && !reorder {
                continue;
            }
            let (rows, key, other, other_key) = if filter_left {
                (left, l.index(), join.right(), r.index())
            } else {
                (right, r.index(), join.left(), l.index())
            };
            let Some((source, column)) = key_source(other, other_key, 0) else {
                continue;
            };
            let (Some(kept), Ok(scanned)) =
                (estimate::kept_fraction(&source), row_bound(&source, 0))
            else {
                continue;
            };
            let remaining = rows * kept;
            if scanned as f64 > rows
                || remaining * GAIN > build
                || remaining > max_build as f64
                || best.as_ref().is_some_and(|b| b.0 <= remaining)
            {
                continue;
            }
            best = Some((remaining, filter_left, key_set(source, column)?, key));
        }
    }
    let Some((_, filter_left, set, key)) = best else {
        return Ok(None);
    };
    let target = if filter_left {
        join.left()
    } else {
        join.right()
    };
    let Some(filtered) = filter_by(target, key, &set)? else {
        return Ok(None);
    };
    let children = if filter_left {
        vec![filtered, join.right().clone()]
    } else {
        vec![join.left().clone(), filtered]
    };
    let rebuilt = plan.clone().replace_children(
        children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )?;
    let join: &HashJoinExec = rebuilt.downcast_ref().expect("the same join");
    if filter_left {
        return Ok(Some(Arc::new(
            join.builder()
                .with_partition_mode(PartitionMode::CollectLeft)
                .build()?,
        )));
    }
    join.swap_inputs(PartitionMode::CollectLeft).map(Some)
}
