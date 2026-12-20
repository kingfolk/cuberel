//! G25: evaluate a semi join where its key enters the plan.
//!
//! `LeftSemi(Inner(A, B), S) ON k = s` keeps the inner join's rows whose key
//! `k` equals some non-NULL `s`. When `k` is a plain column passed up from
//! `A`, filtering `A` first keeps exactly the same rows with the same
//! multiplicity: `Inner(RightSemi(S, A) ON s = k, B)`. The rewrite descends
//! through inner joins, filters, projections and repartitions as long as the
//! key stays a plain column, and places a `CollectLeft` `RightSemi` join over
//! the deepest input it reaches. `S` becomes a build side read once, and
//! every join above it sees only the matching rows: TPC-H Q18 built a
//! 6M-row table over the joined lineitem rows to keep 57 orders.
//! `RightSemi(S, Inner(A, B))` is handled the same way.
//!
//! The descent stops at an inner join whose other input is filtered, limited
//! or semi/anti joined: that join may drop most rows of the key's side, so
//! the semi join probes fewer rows above it (TPC-H Q20's supplier join with
//! one filtered nation).
//!
//! Every rebuilt node must keep its schema and output partitioning, and the
//! replacement for the outer semi join must keep its schema, partitioning
//! and ordering; anything else leaves the plan unchanged.
use super::lineage::{Origin, join_origins};
use ::datafusion::{
    common::{
        JoinType, NullEquality, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    physical_expr::{
        PhysicalExpr,
        expressions::{Column, DynamicFilterPhysicalExpr, UnKnownColumn},
    },
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        ReplaceChildrenOptions,
        coalesce_partitions::CoalescePartitionsExec,
        filter::FilterExec,
        joins::{HashJoinExec, PartitionMode},
        projection::ProjectionExec,
        repartition::RepartitionExec,
    },
};
use arrow_schema::DataType;
use std::sync::Arc;

/// Nesting depth the descent stops at.
const MAX_DEPTH: usize = 32;

/// The filtering side of a semi join without filter or fetch on one
/// plain-column key: (whether the left input is kept, the kept key's column,
/// the other side's key expression).
fn semi(join: &HashJoinExec) -> Option<(bool, usize, Arc<dyn PhysicalExpr>)> {
    let left_kept = match join.join_type() {
        JoinType::LeftSemi => true,
        JoinType::RightSemi => false,
        _ => return None,
    };
    if join.filter().is_some()
        || join.null_aware
        || join.null_equality() != NullEquality::NullEqualsNothing
        || join.on().len() != 1
        || join.fetch().is_some()
    {
        return None;
    }
    let (l, r) = &join.on()[0];
    let (kept, other) = if left_kept { (l, r) } else { (r, l) };
    other.downcast_ref::<Column>()?;
    Some((
        left_kept,
        kept.downcast_ref::<Column>()?.index(),
        other.clone(),
    ))
}

/// Whether `expr` changes between evaluations: a volatile function, or a
/// dynamic filter some operator fills at run time.
pub(super) fn changes_between_reads(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.exists(|e| Ok(e.is::<DynamicFilterPhysicalExpr>() || e.is_volatile_node()))
        .unwrap_or(true)
}

/// Whether an operator of `plan` reads a dynamic filter that another one
/// fills, perhaps the join above from its build: a rewritten join fills none.
pub(super) fn reads_dynamic_filter(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|p| {
        let own: Vec<_> = p
            .dynamic_expressions_produced()
            .iter()
            .map(|e| e.expression_id())
            .collect();
        let mut found = false;
        p.apply_expressions(&mut |root| {
            found |= root.exists(|e| {
                Ok(e.is::<DynamicFilterPhysicalExpr>() && !own.contains(&e.expression_id()))
            })?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(found)
    })
}

/// The set side of the semi join and its key.
pub(super) struct Set {
    pub(super) plan: Arc<dyn ExecutionPlan>,
    pub(super) key: Arc<dyn PhysicalExpr>,
    pub(super) data_type: DataType,
}

impl Set {
    /// The values of `plan`'s column `column`.
    pub(super) fn new(plan: Arc<dyn ExecutionPlan>, column: usize) -> Self {
        let field = plan.schema().field(column).clone();
        Self {
            plan: if plan.output_partitioning().partition_count() > 1 {
                Arc::new(CoalescePartitionsExec::new(plan))
            } else {
                plan
            },
            key: Arc::new(Column::new(field.name(), column)),
            data_type: field.data_type().clone(),
        }
    }
}

/// `plan` keeping only rows whose column `key` is in the set: below the joins
/// `key` comes through, or on top of a `plan` without any.
pub(super) fn filter_by(
    plan: &Arc<dyn ExecutionPlan>,
    key: usize,
    set: &Set,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    match sink(plan, key, set, 0, false)? {
        Some(filtered) => Ok(Some(filtered)),
        None => leaf(plan, key, set),
    }
}

/// `plan` keeping only rows whose column `key` is in the set, with the same
/// schema and output partitioning; `None` when that cannot be built. The
/// filter is placed only below at least one inner join (`below_join`):
/// directly above the semi join's own input it would only swap build sides.
pub(super) fn sink(
    plan: &Arc<dyn ExecutionPlan>,
    key: usize,
    set: &Set,
    depth: usize,
    below_join: bool,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if depth < MAX_DEPTH
        && plan.fetch().is_none()
        && let Some(lower) = descend(plan, key, set, depth, below_join)?
    {
        return Ok(Some(lower));
    }
    if !below_join {
        return Ok(None);
    }
    leaf(plan, key, set)
}

/// Push the filter into the input that supplies `key`, rebuilding `plan`.
fn descend(
    plan: &Arc<dyn ExecutionPlan>,
    key: usize,
    set: &Set,
    depth: usize,
    below_join: bool,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let below_join = below_join || plan.is::<HashJoinExec>();
    // (child index, column of that child)
    let target = if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        if !super::semijoin::safe_join(join) {
            return Ok(None);
        }
        let target = match join_origins(join).get(key) {
            Some(Origin::Left(i)) => (0, *i),
            Some(Origin::Right(i)) => (1, *i),
            _ => return Ok(None),
        };
        // A join with a filtered input may drop most rows of the side the
        // key comes from: the semi join probes fewer rows above it.
        let other = if target.0 == 0 {
            join.right()
        } else {
            join.left()
        };
        if reduces(other) {
            return Ok(None);
        }
        target
    } else if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        // Filtering earlier must not hide errors or skip observable work.
        if !super::semijoin::pure(filter.predicate(), &filter.input().schema()) {
            return Ok(None);
        }
        match filter.projection() {
            Some(p) => (0, p[key]),
            None => (0, key),
        }
    } else if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        if !projection
            .expr()
            .iter()
            .all(|e| super::semijoin::pure(&e.expr, &projection.input().schema()))
        {
            return Ok(None);
        }
        match projection.expr()[key].expr.downcast_ref::<Column>() {
            Some(c) => (0, c.index()),
            None => return Ok(None),
        }
    } else if plan.is::<RepartitionExec>() || plan.is::<CoalescePartitionsExec>() {
        if let Partitioning::Hash(keys, _) = plan.output_partitioning()
            && !keys.iter().all(|e| e.is::<Column>())
        {
            return Ok(None);
        }
        (0, key)
    } else {
        return Ok(None);
    };
    let mut children: Vec<Arc<dyn ExecutionPlan>> = plan.children().into_iter().cloned().collect();
    let Some(lower) = sink(&children[target.0], target.1, set, depth + 1, below_join)? else {
        return Ok(None);
    };
    children[target.0] = lower;
    let rebuilt = plan.clone().replace_children(
        children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )?;
    Ok(same_shape(&rebuilt, plan).then_some(rebuilt))
}

/// Whether `plan` may drop rows of its inputs: a filter, a limit or a
/// semi/anti join anywhere in it.
pub(super) fn reduces(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<FilterExec>()
        || plan.fetch().is_some()
        || plan.downcast_ref::<HashJoinExec>().is_some_and(|j| {
            matches!(
                j.join_type(),
                JoinType::LeftSemi | JoinType::RightSemi | JoinType::LeftAnti | JoinType::RightAnti
            )
        })
        || plan.children().into_iter().any(reduces)
}

/// `RightSemi(set, plan) CollectLeft ON set.key = plan[key]`.
fn leaf(
    plan: &Arc<dyn ExecutionPlan>,
    key: usize,
    set: &Set,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let schema = plan.schema();
    let field = schema.field(key);
    if field.data_type() != &set.data_type {
        return Ok(None);
    }
    let filtered: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
        set.plan.clone(),
        plan.clone(),
        vec![(
            set.key.clone(),
            Arc::new(Column::new(field.name(), key)) as _,
        )],
        None,
        &JoinType::RightSemi,
        None,
        PartitionMode::CollectLeft,
        NullEquality::NullEqualsNothing,
        false,
    )?);
    Ok(same_shape(&filtered, plan).then_some(filtered))
}

/// `new` has `old`'s schema and keeps its partitioning promise.
pub(super) fn same_shape(new: &Arc<dyn ExecutionPlan>, old: &Arc<dyn ExecutionPlan>) -> bool {
    new.schema() == old.schema() && covers(new.output_partitioning(), old.output_partitioning())
}

/// `new` promises at least what `old` did. `UnknownPartitioning(n)`, and a
/// hash partitioning on a column projected away (`UnKnownColumn`), promise
/// only the partition count; `Partitioning`'s own equality never holds for
/// either.
fn covers(new: &Partitioning, old: &Partitioning) -> bool {
    let count_only = match old {
        Partitioning::UnknownPartitioning(_) => true,
        Partitioning::Hash(exprs, _) => exprs.iter().any(|e| e.is::<UnKnownColumn>()),
        _ => false,
    };
    if count_only {
        new.partition_count() == old.partition_count()
    } else {
        new == old
    }
}

/// Apply a semi join's projection of its kept input to the rewritten input.
fn project(
    plan: &Arc<dyn ExecutionPlan>,
    projection: &[usize],
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return Ok(Some(Arc::new(
            join.with_projection(Some(projection.to_vec()))?,
        )));
    }
    if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
        return Ok(project(coalesce.input(), projection)?
            .map(|input| Arc::new(CoalescePartitionsExec::new(input)) as _));
    }
    Ok(None)
}

fn push(plan: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(outer) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(Transformed::no(plan));
    };
    let Some((left_kept, key, set_key)) = semi(outer) else {
        return Ok(Transformed::no(plan));
    };
    let (kept, set) = if left_kept {
        (outer.left(), outer.right())
    } else {
        (outer.right(), outer.left())
    };
    // Only a semi join over a join (possibly repartitioned or coalesced) is
    // moved: over a scan or filter it already filters where the key enters.
    let mut below = kept;
    while below.is::<CoalescePartitionsExec>() || below.is::<RepartitionExec>() {
        below = below.children()[0];
    }
    let over_join = below.is::<HashJoinExec>();
    if !over_join || kept.fetch().is_some() {
        return Ok(Transformed::no(plan));
    }
    let data_type = set_key.data_type(&set.schema())?;
    let set = Set {
        plan: if set.output_partitioning().partition_count() > 1 {
            Arc::new(CoalescePartitionsExec::new(set.clone()))
        } else {
            set.clone()
        },
        key: set_key,
        data_type,
    };
    let Some(mut rewritten) = descend(kept, key, &set, 0, false)? else {
        return Ok(Transformed::no(plan));
    };
    // The semi join's own projection selects columns of the kept input:
    // the rebuilt inner join applies it on top of its own, or a projection
    // above a repartition does.
    if let Some(projection) = &outer.projection {
        rewritten = match project(&rewritten, projection)? {
            Some(projected) => projected,
            None => {
                let schema = rewritten.schema();
                let columns: Vec<(Arc<dyn PhysicalExpr>, String)> = projection
                    .iter()
                    .map(|&i| {
                        let name = schema.field(i).name().clone();
                        (Arc::new(Column::new(&name, i)) as _, name)
                    })
                    .collect();
                Arc::new(ProjectionExec::try_new(columns, rewritten)?)
            }
        };
    }
    // A `CollectLeft` semi join keeping its build side reports the probe
    // side's partition count (one partition emits every row); its parent
    // was planned for that count.
    let count = plan.output_partitioning().partition_count();
    if matches!(
        plan.output_partitioning(),
        Partitioning::UnknownPartitioning(_)
    ) && rewritten.output_partitioning().partition_count() != count
    {
        rewritten = Arc::new(RepartitionExec::try_new(
            rewritten,
            Partitioning::RoundRobinBatch(count),
        )?);
    }
    if !same_shape(&rewritten, &plan) || rewritten.output_ordering() != plan.output_ordering() {
        return Ok(Transformed::no(plan));
    }
    Ok(Transformed::yes(rewritten))
}

/// Push every eligible semi join down to where its key enters the plan.
pub(super) fn rewrite(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan.transform_up(push)?.data)
}
