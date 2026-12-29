//! Phase 2 of `docs/experiments/roadmap-2026-12.md`: filter a GROUP BY's input by the
//! keys a join will look up (a magic set).
//!
//! `J(B, Aggregate(T) GROUP BY g) ON b = g` reads only the groups whose key
//! appears among `B`'s keys when unmatched groups are dropped (inner, and
//! semi or anti joins keeping `B`). Filtering `T` to the rows whose `g` is in
//! a superset `S` of `B`'s keys removes whole groups, and leaves every other
//! group's aggregates unchanged: `J(B, Aggregate(RightSemi(S, T)))` has the
//! same result. TPC-H Q17 aggregated 60M lineitem rows into 2M groups to
//! compare 61K rows against 2040 of them.
//!
//! `S` is a join-free, filtered subtree that `B`'s key comes from, found by
//! following the key down through projections, repartitions, and inner and
//! semi joins (to the side with a filter, switching to the other side's key
//! where the key is joined on): in Q17 and Q20, the filtered `part` scan.
//! Evaluating it again is the rewrite's cost, so a key that only reaches a
//! join, an unfiltered input or one filtered only by a dynamic filter leaves
//! the plan as it is. Semi and anti joins keeping `B` include a left join
//! that does not preserve the groups. The filter itself is placed where `g` enters the aggregate's input,
//! as G25 places its semi joins ([`super::semi_pushdown::sink`]).
//!
//! Every rebuilt node keeps its schema and output partitioning; anything
//! else leaves the plan unchanged.
use super::exec::with_children;
use super::lineage::{Origin, join_origins};
use super::semi_pushdown::{Set, changes_between_reads, reduces, same_shape, sink};
use ::datafusion::{
    common::{
        JoinType, NullEquality, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    physical_expr::expressions::Column,
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties,
        aggregates::{AggregateExec, AggregateMode},
        coalesce_partitions::CoalescePartitionsExec,
        execution_plan::reset_plan_states,
        filter::FilterExec,
        joins::HashJoinExec,
        limit::GlobalLimitExec,
        projection::ProjectionExec,
        recursive_query::RecursiveQueryExec,
        repartition::RepartitionExec,
        windows::{BoundedWindowAggExec, WindowAggExec},
        work_table::WorkTableExec,
    },
};
use std::sync::Arc;

/// Nesting depth the searches stop at.
const MAX_DEPTH: usize = 32;

/// The column of `plan`'s input that output column `key` passes through
/// unchanged, for nodes that keep rows as they are.
fn through(plan: &Arc<dyn ExecutionPlan>, key: usize) -> Option<usize> {
    if plan.is::<RepartitionExec>() || plan.is::<CoalescePartitionsExec>() {
        return Some(key);
    }
    let projection = plan.downcast_ref::<ProjectionExec>()?;
    Some(
        projection.expr()[key]
            .expr
            .downcast_ref::<Column>()?
            .index(),
    )
}

/// `plan` with its only child replaced, keeping its schema and partitioning.
fn rebuild(
    plan: &Arc<dyn ExecutionPlan>,
    child: Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let rebuilt = with_children(plan.clone(), vec![child])?;
    Ok(same_shape(&rebuilt, plan).then_some(rebuilt))
}

/// A GROUP BY without grouping sets or a limit, whose output column `key` is
/// a group column taken as is from its input: that input column.
fn group_column(agg: &AggregateExec, key: usize) -> Option<usize> {
    let group = agg.group_expr();
    if !group.is_single() || agg.limit_options().is_some() || key >= group.expr().len() {
        return None;
    }
    Some(group.expr()[key].0.downcast_ref::<Column>()?.index())
}

/// `plan` (one side of the join) with its GROUP BY's input filtered to the
/// set, when `plan`'s column `key` is that GROUP BY's group column.
fn filter_groups(
    plan: &Arc<dyn ExecutionPlan>,
    key: usize,
    set: &Set,
    depth: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if depth >= MAX_DEPTH || plan.fetch().is_some() {
        return Ok(None);
    }
    // A filter above the GROUP BY (HAVING) tests each group on its own:
    // dropping whole groups below it keeps the other groups' outcome.
    let passed = through(plan, key).or_else(|| {
        let filter = plan.downcast_ref::<FilterExec>()?;
        Some(filter.projection().as_ref().map_or(key, |p| p[key]))
    });
    if let Some(inner) = passed {
        let child = plan.children()[0].clone();
        return match filter_groups(&child, inner, set, depth + 1)? {
            Some(lower) => rebuild(plan, lower),
            None => Ok(None),
        };
    }
    let Some(agg) = plan.downcast_ref::<AggregateExec>() else {
        return Ok(None);
    };
    let Some(column) = group_column(agg, key) else {
        return Ok(None);
    };
    let lower = match agg.mode() {
        // A partial aggregate below, possibly repartitioned or coalesced:
        // its group columns lead its output.
        AggregateMode::Final | AggregateMode::FinalPartitioned => {
            filter_groups(agg.input(), column, set, depth + 1)?
        }
        AggregateMode::Single | AggregateMode::SinglePartitioned | AggregateMode::Partial => {
            sink(agg.input(), column, set, depth + 1, true)?
        }
        _ => None,
    };
    match lower {
        Some(lower) => rebuild(plan, lower),
        None => Ok(None),
    }
}

/// A join-free, filtered subtree holding every value of `plan`'s column
/// `key`, and the key's column there.
pub(super) fn key_source(
    plan: &Arc<dyn ExecutionPlan>,
    key: usize,
    depth: usize,
) -> Option<(Arc<dyn ExecutionPlan>, usize)> {
    if depth >= MAX_DEPTH {
        return None;
    }
    if let Some(inner) = through(plan, key) {
        return key_source(plan.children()[0], inner, depth + 1);
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        if join.null_equality() != NullEquality::NullEqualsNothing {
            return None;
        }
        let origin = *join_origins(join).get(key)?;
        // Each candidate: (left side, column there). Inner and semi joins
        // keep only rows whose keys are equal on both sides.
        let mut candidates = Vec::new();
        match (origin, join.join_type()) {
            (Origin::Left(i), JoinType::Inner | JoinType::LeftSemi) => candidates.push((true, i)),
            (Origin::Right(i), JoinType::Inner | JoinType::RightSemi) => {
                candidates.push((false, i))
            }
            _ => return None,
        }
        for (l, r) in join.on() {
            let (l, r) = (l.downcast_ref::<Column>()?, r.downcast_ref::<Column>()?);
            match origin {
                Origin::Left(i) if l.index() == i => candidates.push((false, r.index())),
                Origin::Right(i) if r.index() == i => candidates.push((true, l.index())),
                _ => {}
            }
        }
        // The filtered side holds the fewest keys.
        return candidates
            .into_iter()
            .filter(|(left, _)| reduces(if *left { join.left() } else { join.right() }))
            .find_map(|(left, i)| {
                key_source(if left { join.left() } else { join.right() }, i, depth + 1)
            });
    }
    let joined = plan
        .exists(|p| Ok(p.is::<HashJoinExec>() || p.is::<AggregateExec>()))
        .unwrap_or(true);
    if joined || !filtered(plan) || !repeatable(plan) {
        return None;
    }
    // The plan runs the subtree where it is as well, and a repartition hands
    // out each of its partitions once.
    Some((reset_plan_states(plan.clone()).ok()?, key))
}

/// Whether reading `plan` twice gives the same rows. The set is a second
/// reading: a key that only the first one has would lose its group, and with
/// it the rows that the join must return. So nothing in it may be volatile,
/// such as a key made by `random()`, or depend on which rows come first, as a
/// limit and a window's numbering do. The rows of a recursion's last level can
/// be read once only.
pub(super) fn repeatable(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let changes = plan.exists(|p| {
        let mut changes = p.fetch().is_some()
            || p.is::<GlobalLimitExec>()
            || p.is::<WindowAggExec>()
            || p.is::<BoundedWindowAggExec>();
        p.apply_expressions(&mut |root| {
            changes |= root.exists(|e| Ok(e.is_volatile_node()))?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(changes)
    });
    !changes.unwrap_or(true) && !reads_level(plan, &mut vec![])
}

/// Whether `plan` reads the last level of a recursion that it is only a part
/// of. `whole`: the names of those around it that it has as a whole.
fn reads_level(plan: &Arc<dyn ExecutionPlan>, whole: &mut Vec<String>) -> bool {
    if let Some(level) = plan.downcast_ref::<WorkTableExec>() {
        return !whole.iter().any(|name| name == level.name());
    }
    let Some(recursion) = plan.downcast_ref::<RecursiveQueryExec>() else {
        let mut children = plan.children().into_iter();
        return children.any(|child| reads_level(child, whole));
    };
    if reads_level(recursion.static_term(), whole) {
        return true;
    }
    whole.push(recursion.name().to_string());
    let reads = reads_level(recursion.recursive_term(), whole);
    whole.pop();
    reads
}

/// Whether `plan` has a filter and none of its filters is a dynamic filter or
/// volatile: evaluated twice, `random() < 0.5` keeps two different sets.
/// A dynamic filter is filled at run time by a join, possibly the very join
/// whose GROUP BY input the set would filter; and the set would then differ
/// from the same subtree read elsewhere, which can no longer be shared.
fn filtered(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut any = false;
    let dynamic = plan
        .exists(|p| {
            let Some(filter) = p.downcast_ref::<FilterExec>() else {
                return Ok(false);
            };
            any = true;
            Ok(changes_between_reads(filter.predicate()))
        })
        .unwrap_or(true);
    any && !dynamic
}

/// Whether a join of this type drops the groups (on the left side when
/// `left`) that match no row of the other side.
fn drops_unmatched(join_type: JoinType, left: bool) -> bool {
    match join_type {
        JoinType::Inner => true,
        JoinType::LeftSemi | JoinType::LeftAnti | JoinType::Left => !left,
        JoinType::RightSemi | JoinType::RightAnti | JoinType::Right => left,
        _ => false,
    }
}

fn push(plan: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(Transformed::no(plan));
    };
    if join.null_aware
        || join.null_equality() != NullEquality::NullEqualsNothing
        || join.fetch().is_some()
    {
        return Ok(Transformed::no(plan));
    }
    for (l, r) in join.on() {
        let (Some(l), Some(r)) = (l.downcast_ref::<Column>(), r.downcast_ref::<Column>()) else {
            continue;
        };
        for groups_left in [false, true] {
            if !drops_unmatched(*join.join_type(), groups_left) {
                continue;
            }
            let (groups, group_key, other, other_key) = if groups_left {
                (join.left(), l.index(), join.right(), r.index())
            } else {
                (join.right(), r.index(), join.left(), l.index())
            };
            let Some((source, column)) = key_source(other, other_key, 0) else {
                continue;
            };
            let set = Set::new(source, column);
            let Some(filtered) = filter_groups(groups, group_key, &set, 0)? else {
                continue;
            };
            let children = if groups_left {
                vec![filtered, join.right().clone()]
            } else {
                vec![join.left().clone(), filtered]
            };
            let rebuilt = with_children(plan.clone(), children)?;
            if same_shape(&rebuilt, &plan) && rebuilt.output_ordering() == plan.output_ordering() {
                // A join rewritten once is not rewritten again on the way up.
                return Ok(Transformed::new(rebuilt, true, TreeNodeRecursion::Jump));
            }
        }
    }
    Ok(Transformed::no(plan))
}

/// Filter every eligible GROUP BY's input by the keys its join looks up.
pub(super) fn rewrite(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan.transform_down(push)?.data)
}
