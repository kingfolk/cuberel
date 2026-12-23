//! G26: run repeated subplans of one query once.
//!
//! TPC-H Q11 joins nation, supplier and partsupp twice, once per group for
//! the main query and once for its scalar threshold; Q15 aggregates the same
//! lineitem revenue view twice. Two passes share such work:
//!
//! 1. Before placement, [`widen`] replaces a hash join subtree that reads a
//!    subset of another's columns with a projection of that other subtree:
//!    same rows, same multiplicity, because every operator matches after
//!    remapping columns. Projection pushdown made Q11's two copies differ
//!    only in which partsupp columns they carry.
//! 2. After placement, [`share`] wraps structurally identical join and
//!    aggregate subtrees (by the result cache's key of operators,
//!    expressions and source array identity) in [`SharedSubplanExec`]s with
//!    one state: whichever consumer polls first drives a single execution of
//!    every partition (always of the lowest consumer's copy), buffering
//!    batches for the others. Any consumer can
//!    drive, so consumers that wait on each other (a join's build and probe)
//!    cannot deadlock, and a dropped consumer leaves the stream to the next.
//!
//! Sharing is worth it when the estimated output fits the byte limit. What a
//! consumer still has to read is buffered, reserved in the query's memory
//! pool, and released once every consumer has read it. An output that turns
//! out larger than the limit is not held for a consumer that has read none of
//! it: that one runs its own copy of the subplan, for all of its partitions,
//! and the others read on.
use super::{
    CubeAggregateExec, CubeGroupAggregateExec, clustered::ClusteredAggregateExec, estimate,
    join::CubeHashJoinExec, narrow::NarrowSource, radix::RadixAggregateExec, result_cache,
};
use ::datafusion::{
    common::{
        DataFusionError, JoinType, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::{
        TaskContext,
        memory_pool::{MemoryConsumer, MemoryReservation},
    },
    physical_expr::{PhysicalExpr, expressions::Column, projection::ProjectionExpr},
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, Partitioning, PlanProperties, ReplaceChildrenOptions,
        SendableRecordBatchStream,
        aggregates::AggregateExec,
        coalesce_partitions::CoalescePartitionsExec,
        execution_plan::reset_plan_states,
        filter::FilterExec,
        joins::{HashJoinExec, utils::ColumnIndex},
        metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::RecordBatch;
use arrow_schema::Schema;
use futures::{StreamExt, lock::Mutex as AsyncMutex};
use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::{Arc, Mutex, Weak},
};

/// Joins and aggregates: the operators worth sharing.
fn expensive(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<HashJoinExec>()
        || plan.is::<CubeHashJoinExec>()
        || plan.is::<AggregateExec>()
        || plan.is::<CubeGroupAggregateExec>()
        || plan.is::<CubeAggregateExec>()
        || plan.is::<ClusteredAggregateExec>()
        || plan.is::<RadixAggregateExec>()
}

/// Whether the output, of fixed-width columns, is estimated to fit. The
/// actual memory decides while it runs ([`Part::push`]).
fn fits(plan: &Arc<dyn ExecutionPlan>, max_bytes: u64) -> bool {
    let width = plan
        .schema()
        .fields()
        .iter()
        .try_fold(1, |w, f| Some(w + f.data_type().primitive_width()?));
    // The rows of a limit or an unknown operator are not estimated.
    width
        .zip(estimate::rows(plan))
        .is_some_and(|(width, rows)| rows * width as f64 <= max_bytes as f64)
}

// --- Pass 1: widen ---------------------------------------------------------

/// Rewrite `e`, an expression over `y`'s input, to `x`'s input via `map`;
/// `None` when it reads a column that `map` takes past `schema`.
pub(super) fn remap(
    e: &Arc<dyn PhysicalExpr>,
    map: &[usize],
    schema: &Schema,
) -> Option<Arc<dyn PhysicalExpr>> {
    let mut ok = true;
    let out = Arc::clone(e)
        .transform(|e| {
            let Some(c) = e.downcast_ref::<Column>() else {
                return Ok(Transformed::no(e));
            };
            match map.get(c.index()) {
                Some(&i) if i < schema.fields().len() => Ok(Transformed::yes(Arc::new(
                    Column::new(schema.field(i).name(), i),
                ))),
                _ => {
                    ok = false;
                    Ok(Transformed::no(e))
                }
            }
        })
        .ok()?
        .data;
    ok.then_some(out)
}

/// Position in `xs` of each of `ys` (both index lists into one input).
fn positions(xs: &[usize], ys: impl IntoIterator<Item = usize>) -> Option<Vec<usize>> {
    ys.into_iter()
        .map(|y| xs.iter().position(|&x| x == y))
        .collect()
}

fn all(n: usize) -> Vec<usize> {
    (0..n).collect()
}

/// Same arrays in the same batches and partitions.
fn same_data(x: &MemorySourceConfig, y: &MemorySourceConfig) -> bool {
    x.partitions().len() == y.partitions().len()
        && x.partitions().iter().zip(y.partitions()).all(|(a, b)| {
            a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    a.num_rows() == b.num_rows()
                        && a.num_columns() == b.num_columns()
                        && a.columns()
                            .iter()
                            .zip(b.columns())
                            .all(|(a, b)| Arc::ptr_eq(a, b))
                })
        })
}

/// `map` such that `y`'s output column `j` is `x`'s column `map[j]` with the
/// same rows: `y` equals a projection of `x`.
fn cover(
    x: &Arc<dyn ExecutionPlan>,
    y: &Arc<dyn ExecutionPlan>,
    depth: usize,
) -> Option<Vec<usize>> {
    if depth > 64 {
        return None;
    }
    if x.fetch().is_some()
        || y.fetch().is_some()
        || x.output_partitioning().partition_count() != y.output_partitioning().partition_count()
    {
        return None;
    }
    let child =
        |i: usize| -> Option<Vec<usize>> { cover(x.children()[i], y.children()[i], depth + 1) };
    let map = if let (Some(xs), Some(ys)) = (
        x.downcast_ref::<DataSourceExec>(),
        y.downcast_ref::<DataSourceExec>(),
    ) {
        if let Some(xn) = NarrowSource::of(x) {
            return xn.columns_of(NarrowSource::of(y)?);
        }
        let xm = xs.data_source().downcast_ref::<MemorySourceConfig>()?;
        let ym = ys.data_source().downcast_ref::<MemorySourceConfig>()?;
        if !xm.sort_information().is_empty()
            || !ym.sort_information().is_empty()
            || xm.original_schema() != ym.original_schema()
            || !same_data(xm, ym)
        {
            return None;
        }
        let n = xm.original_schema().fields().len();
        let xp = xm.projection().clone().unwrap_or_else(|| all(n));
        let yp = ym.projection().clone().unwrap_or_else(|| all(n));
        positions(&xp, yp)?
    } else if x.is::<CoalescePartitionsExec>() && y.is::<CoalescePartitionsExec>() {
        child(0)?
    } else if let (Some(xr), Some(yr)) = (
        x.downcast_ref::<RepartitionExec>(),
        y.downcast_ref::<RepartitionExec>(),
    ) {
        let m = child(0)?;
        if xr.preserve_order() != yr.preserve_order() {
            return None;
        }
        let schema = xr.input().schema();
        match (xr.partitioning(), yr.partitioning()) {
            (Partitioning::Hash(xe, xn), Partitioning::Hash(ye, yn))
                if xn == yn && xe.len() == ye.len() =>
            {
                for (xe, ye) in xe.iter().zip(ye) {
                    if &remap(ye, &m, &schema)? != xe {
                        return None;
                    }
                }
            }
            (Partitioning::RoundRobinBatch(xn), Partitioning::RoundRobinBatch(yn)) if xn == yn => {}
            _ => return None,
        }
        m
    } else if let (Some(xf), Some(yf)) = (
        x.downcast_ref::<FilterExec>(),
        y.downcast_ref::<FilterExec>(),
    ) {
        let m = child(0)?;
        let schema = xf.input().schema();
        if &remap(yf.predicate(), &m, &schema)? != xf.predicate() {
            return None;
        }
        let n = schema.fields().len();
        let xp = xf
            .projection()
            .as_ref()
            .map_or_else(|| all(n), |p| p.to_vec());
        let yn = yf.input().schema().fields().len();
        let yp = yf
            .projection()
            .as_ref()
            .map_or_else(|| all(yn), |p| p.to_vec());
        positions(&xp, yp.iter().map(|&j| m[j]))?
    } else if let (Some(xp), Some(yp)) = (
        x.downcast_ref::<ProjectionExec>(),
        y.downcast_ref::<ProjectionExec>(),
    ) {
        // Extra computed columns can fail or have side effects before
        // either side is filtered. Only widen plain column projections.
        if !xp
            .expr()
            .iter()
            .chain(yp.expr().iter())
            .all(|e| e.expr.is::<Column>())
        {
            return None;
        }
        let m = child(0)?;
        let schema = xp.input().schema();
        yp.expr()
            .iter()
            .map(|e| {
                let e = remap(&e.expr, &m, &schema)?;
                xp.expr().iter().position(|x| x.expr.as_ref() == e.as_ref())
            })
            .collect::<Option<Vec<_>>>()?
    } else if let (Some(xj), Some(yj)) = (
        x.downcast_ref::<HashJoinExec>(),
        y.downcast_ref::<HashJoinExec>(),
    ) {
        join_cover(xj, yj, child(0)?, child(1)?)?
    } else {
        return None;
    };
    // Same output fields at the mapped positions.
    let (xs, ys) = (x.schema(), y.schema());
    (map.len() == ys.fields().len()
        && map.iter().enumerate().all(|(j, &i)| {
            i < xs.fields().len()
                && xs.field(i).data_type() == ys.field(j).data_type()
                && xs.field(i).is_nullable() == ys.field(j).is_nullable()
        }))
    .then_some(map)
}

fn join_cover(
    x: &HashJoinExec,
    y: &HashJoinExec,
    ml: Vec<usize>,
    mr: Vec<usize>,
) -> Option<Vec<usize>> {
    if x.join_type() != y.join_type()
        || x.partition_mode() != y.partition_mode()
        || x.null_equality() != y.null_equality()
        || x.null_aware != y.null_aware
        || x.on().len() != y.on().len()
    {
        return None;
    }
    let (ls, rs) = (x.left().schema(), x.right().schema());
    for ((xl, xr), (yl, yr)) in x.on().iter().zip(y.on()) {
        if &remap(yl, &ml, &ls)? != xl || &remap(yr, &mr, &rs)? != xr {
            return None;
        }
    }
    match (x.filter(), y.filter()) {
        (None, None) => {}
        (Some(xf), Some(yf)) => {
            // The filter reads an intermediate batch of these join columns.
            let indices: Option<Vec<ColumnIndex>> = yf
                .column_indices()
                .iter()
                .map(|c| {
                    let m = match c.side {
                        ::datafusion::common::JoinSide::Left => &ml,
                        ::datafusion::common::JoinSide::Right => &mr,
                        ::datafusion::common::JoinSide::None => return None,
                    };
                    Some(ColumnIndex {
                        index: *m.get(c.index)?,
                        side: c.side,
                    })
                })
                .collect();
            if indices? != xf.column_indices()
                || xf.expression() != yf.expression()
                || xf.schema() != yf.schema()
            {
                return None;
            }
        }
        _ => return None,
    }
    let (xl, xr) = (ls.fields().len(), rs.fields().len());
    let (yl, yr) = (
        y.left().schema().fields().len(),
        y.right().schema().fields().len(),
    );
    // y's unprojected output column -> x's unprojected output column.
    let (full, xn): (Vec<usize>, usize) = match x.join_type() {
        JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => (
            ml.iter()
                .copied()
                .chain(mr.iter().map(|&i| xl + i))
                .collect(),
            xl + xr,
        ),
        JoinType::LeftSemi | JoinType::LeftAnti => (ml.clone(), xl),
        JoinType::RightSemi | JoinType::RightAnti => (mr.clone(), xr),
        _ => return None,
    };
    let yn = match x.join_type() {
        JoinType::LeftSemi | JoinType::LeftAnti => yl,
        JoinType::RightSemi | JoinType::RightAnti => yr,
        _ => yl + yr,
    };
    if full.len() != yn {
        return None;
    }
    let xp = x
        .projection
        .as_ref()
        .map_or_else(|| all(xn), |p| p.to_vec());
    let yp = y
        .projection
        .as_ref()
        .map_or_else(|| all(yn), |p| p.to_vec());
    positions(&xp, yp.iter().map(|&j| full[j]))
}

/// `y` as a projection of `x`, if its schema, partitioning and ordering stay.
fn replacement(
    x: &Arc<dyn ExecutionPlan>,
    y: &Arc<dyn ExecutionPlan>,
    map: &[usize],
) -> Option<Arc<dyn ExecutionPlan>> {
    let xs = x.schema();
    let new: Arc<dyn ExecutionPlan> =
        if map.iter().copied().eq(0..xs.fields().len()) && xs == y.schema() {
            x.clone()
        } else {
            let exprs = map.iter().enumerate().map(|(j, &i)| ProjectionExpr {
                expr: Arc::new(Column::new(xs.field(i).name(), i)),
                alias: y.schema().field(j).name().clone(),
            });
            Arc::new(ProjectionExec::try_new(exprs, x.clone()).ok()?)
        };
    (super::semi_pushdown::same_shape(&new, y) && new.output_ordering() == y.output_ordering())
        .then_some(new)
}

fn joins(plan: &Arc<dyn ExecutionPlan>) -> Vec<Arc<dyn ExecutionPlan>> {
    let mut out = vec![];
    let _ = plan.apply(|p| {
        if p.is::<HashJoinExec>() {
            out.push(p.clone());
        }
        Ok(TreeNodeRecursion::Continue)
    });
    out
}

fn size(plan: &Arc<dyn ExecutionPlan>) -> usize {
    1 + plan.children().into_iter().map(size).sum::<usize>()
}

/// Replace hash join subtrees that a wider equal subtree covers.
pub(super) fn widen(
    mut plan: Arc<dyn ExecutionPlan>,
    max_bytes: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    'rounds: for _ in 0..32 {
        let mut candidates = joins(&plan);
        candidates.sort_by_key(|p| std::cmp::Reverse(size(p)));
        for (i, a) in candidates.iter().enumerate() {
            for b in &candidates[i + 1..] {
                if Arc::ptr_eq(a, b) || size(a) != size(b) {
                    continue;
                }
                let found = [(a, b), (b, a)].into_iter().find_map(|(x, y)| {
                    let map = cover(x, y, 0)?;
                    // Widening runs before sharing. Enforce the same
                    // determinism and fetch boundaries even if placement
                    // subsequently prevents a shared execution.
                    result_cache::subtree_key(x)?;
                    result_cache::subtree_key(y)?;
                    let new = replacement(x, y, &map)?;
                    fits(x, max_bytes).then(|| (y.clone(), new))
                });
                let Some((old, new)) = found else {
                    continue;
                };
                let rewritten = plan
                    .clone()
                    .transform_down(|p| {
                        Ok(if Arc::ptr_eq(&p, &old) {
                            Transformed::new(new.clone(), true, TreeNodeRecursion::Jump)
                        } else {
                            Transformed::no(p)
                        })
                    })?
                    .data;
                if rewritten.schema() != plan.schema() {
                    break 'rounds;
                }
                plan = rewritten;
                continue 'rounds;
            }
        }
        break;
    }
    Ok(plan)
}

// --- Pass 2: share ---------------------------------------------------------

struct Group {
    /// Taken by the group's [`Shared`] state.
    key: Option<result_cache::Key>,
    ordering: String,
    members: Vec<Arc<dyn ExecutionPlan>>,
}

/// A structural key always includes the output schema. Most join trees
/// have no repeated schemas, so avoid walking all their snapshot arrays
/// (once per ancestor) until at least two operators could possibly match.
fn groups(plan: &Arc<dyn ExecutionPlan>, max_bytes: u64) -> Result<Vec<Group>> {
    let mut counts = HashMap::new();
    let mut candidates = vec![];
    plan.apply(|p| {
        if expensive(p) {
            let schema = p.schema();
            if schema
                .fields()
                .iter()
                .all(|f| f.data_type().primitive_width().is_some())
            {
                *counts.entry(schema).or_insert(0usize) += 1;
                candidates.push(p.clone());
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut groups: Vec<Group> = vec![];
    for candidate in candidates {
        if counts[&candidate.schema()] < 2 {
            continue;
        }
        let Some(key) = result_cache::subtree_key(&candidate) else {
            continue;
        };
        let ordering = format!("{:?}", candidate.output_ordering());
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.ordering == ordering && g.key.as_ref().is_some_and(|k| k.same(&key)))
        {
            g.members.push(candidate);
        } else if fits(&candidate, max_bytes) {
            groups.push(Group {
                key: Some(key),
                ordering,
                members: vec![candidate],
            });
        }
    }
    groups.retain(|g| g.members.len() > 1);
    Ok(groups)
}

fn wrap(
    plan: Arc<dyn ExecutionPlan>,
    groups: &[Group],
    states: &[Arc<Shared>],
    next_slot: &mut [usize],
) -> Result<Arc<dyn ExecutionPlan>> {
    // We visit the original nodes before rebuilding their parents. Use
    // the identities already verified above, including repeated DAG edges.
    if expensive(&plan)
        && let Some(g) = groups
            .iter()
            .position(|g| g.members.iter().any(|m| Arc::ptr_eq(m, &plan)))
    {
        let slot = next_slot[g];
        next_slot[g] += 1;
        return Ok(Arc::new(SharedSubplanExec::new(
            plan,
            states[g].clone(),
            slot,
        )));
    }
    let originals: Vec<_> = plan.children().into_iter().cloned().collect();
    if originals.is_empty() {
        return Ok(plan);
    }
    let children = originals
        .iter()
        .map(|c| wrap(c.clone(), groups, states, next_slot))
        .collect::<Result<Vec<_>>>()?;
    if children
        .iter()
        .zip(&originals)
        .all(|(a, b)| Arc::ptr_eq(a, b))
    {
        return Ok(plan);
    }
    // A device parent that cannot read through the wrapper keeps its input.
    Ok(plan
        .clone()
        .replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap_or(plan))
}

/// The consumer slots of each group in `plan`.
fn wrapped(plan: &Arc<dyn ExecutionPlan>, groups: usize) -> Vec<Vec<usize>> {
    let mut slots = vec![vec![]; groups];
    let _ = plan.apply(|p| {
        if let Some(s) = p.downcast_ref::<SharedSubplanExec>()
            && let Some(slots) = slots.get_mut(s.shared.id)
        {
            slots.push(s.slot);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    slots
}

/// Wrap the outermost repeated join and aggregate subtrees. Copies nested
/// in a wrapped subtree run inside its one execution; a group left with one
/// wrapper outside them is unwrapped again.
pub(super) fn share(
    plan: Arc<dyn ExecutionPlan>,
    max_bytes: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut groups = groups(&plan, max_bytes)?;
    if groups.is_empty() {
        return Ok(plan);
    }
    let states: Vec<_> = groups
        .iter_mut()
        .enumerate()
        .map(|(id, g)| Arc::new(Shared::new(id, g.members.len(), max_bytes, g.key.take())))
        .collect();
    let mut next = vec![0; groups.len()];
    let plan = wrap(plan, &groups, &states, &mut next)?;
    // A parent may refuse a wrapper; a lone wrapper would only buffer.
    let slots = wrapped(&plan, groups.len());
    for (state, slots) in states.iter().zip(&slots) {
        *state.consumers.lock().unwrap() = slots.clone();
    }
    if slots.iter().all(|s| s.len() != 1) {
        return Ok(plan);
    }
    Ok(plan
        .transform_up(|p| {
            Ok(match p.downcast_ref::<SharedSubplanExec>() {
                Some(s) if slots[s.shared.id].len() == 1 => Transformed::yes(s.input.clone()),
                _ => Transformed::no(p),
            })
        })?
        .data)
}

// --- Execution ---------------------------------------------------------------

/// The state of one group of equal subtrees, shared by its wrappers.
struct Shared {
    /// What every input computes; `None`: nothing else may replace one.
    key: Option<result_cache::Key>,
    max_bytes: u64,
    id: usize,
    /// Consumer slots handed out; some may have been refused.
    slots: usize,
    /// Slots of the wrappers in the plan: the readers of every partition.
    consumers: Mutex<Vec<usize>>,
    rounds: Mutex<Vec<Round>>,
    /// The latest input of each slot. A round runs the lowest live one, so
    /// every execution of the plan runs the same copy whoever polls first:
    /// state warmed per fragment (kernels, estimates) stays warm.
    inputs: Mutex<Vec<Option<Weak<dyn ExecutionPlan>>>>,
}

/// One execution of the group in one task context.
struct Round {
    task: Weak<TaskContext>,
    /// Partitions each consumer slot has executed.
    executed: Vec<Vec<bool>>,
    parts: Vec<Arc<Part>>,
}

enum Driver {
    Pending(Arc<dyn ExecutionPlan>),
    Live(SendableRecordBatchStream),
    Done,
}

/// How a consumer reads, the same for all of its partitions: rows partitioned
/// by batch timing must not mix two executions.
#[derive(Clone)]
enum Reads {
    /// It has not polled any partition yet.
    Undecided,
    Shared,
    /// The output did not fit: it runs this copy, made when it first polls.
    Alone(Option<Arc<dyn ExecutionPlan>>),
}

/// What the partitions of a round have in common.
struct Budget {
    /// Negative while consumers that have started need more than the limit.
    remaining: i64,
    /// By slot.
    reads: Vec<Reads>,
}

struct Buffer {
    /// The batches some consumer has not read, and how many were released
    /// before them.
    batches: VecDeque<(RecordBatch, usize)>,
    released: usize,
    done: bool,
    error: Option<Arc<DataFusionError>>,
    reservation: MemoryReservation,
    /// How many batches each slot has read; `None` once it reads no more.
    read: Vec<Option<usize>>,
}

/// One partition of one execution.
struct Part {
    budget: Arc<Mutex<Budget>>,
    partition: usize,
    driver: AsyncMutex<Driver>,
    buffer: Mutex<Buffer>,
}

enum Ready {
    Batch(RecordBatch),
    End,
    Error(Arc<DataFusionError>),
}

impl Drop for Part {
    fn drop(&mut self) {
        // An incomplete round can be discarded before every slot opens.
        self.budget.lock().unwrap().remaining +=
            self.buffer.get_mut().unwrap().reservation.size() as i64;
    }
}

impl Buffer {
    /// Release the batches every consumer has read.
    fn release(&mut self, budget: &mut Budget) {
        for (read, reads) in self.read.iter_mut().zip(&budget.reads) {
            if matches!(reads, Reads::Alone(_)) {
                *read = None;
            }
        }
        let read = self.read.iter().flatten().min().copied();
        while read.is_none_or(|read| self.released < read)
            && let Some((_, bytes)) = self.batches.pop_front()
        {
            self.released += 1;
            self.reservation.shrink(bytes);
            budget.remaining += bytes as i64;
        }
    }
}

impl Part {
    fn ready(&self, slot: usize) -> Option<Ready> {
        // Batches before an error come first, as from an unshared input: a
        // consumer that stops early (LIMIT) never sees the error.
        let mut budget = self.budget.lock().unwrap();
        let mut b = self.buffer.lock().unwrap();
        let index = b.read[slot]? - b.released;
        if let Some((batch, _)) = b.batches.get(index) {
            let batch = batch.clone();
            b.read[slot] = Some(b.released + index + 1);
            b.release(&mut budget);
            return Some(Ready::Batch(batch));
        }
        if let Some(e) = &b.error {
            return Some(Ready::Error(e.clone()));
        }
        b.done.then_some(Ready::End)
    }
    fn fail(&self, error: DataFusionError) {
        self.buffer.lock().unwrap().error = Some(Arc::new(error));
    }
    fn push(&self, batch: RecordBatch) -> Result<()> {
        let mut budget = self.budget.lock().unwrap();
        let mut b = self.buffer.lock().unwrap();
        let bytes = batch.get_array_memory_size();
        if bytes as i64 > budget.remaining || b.reservation.try_grow(bytes).is_err() {
            // Too large to hold for a consumer that has not started.
            for reads in &mut budget.reads {
                if matches!(reads, Reads::Undecided) {
                    *reads = Reads::Alone(None);
                }
            }
            b.release(&mut budget);
            // The last reader takes the batch right away, as from an unshared
            // input.
            if b.read.iter().flatten().count() <= 1 {
                b.batches.push_back((batch, 0));
                return Ok(());
            }
            // Consumers that have started need the rest, whatever its size.
            b.reservation.try_grow(bytes)?;
        }
        budget.remaining -= bytes as i64;
        b.batches.push_back((batch, bytes));
        Ok(())
    }
    /// The copy of `input` the consumer runs on its own, if it does not read
    /// this part.
    fn alone(
        &self,
        slot: usize,
        input: &Arc<dyn ExecutionPlan>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let mut budget = self.budget.lock().unwrap();
        Ok(match &mut budget.reads[slot] {
            reads @ Reads::Undecided => {
                *reads = Reads::Shared;
                None
            }
            Reads::Shared => None,
            Reads::Alone(Some(copy)) => Some(copy.clone()),
            // The shared execution may run this very plan.
            Reads::Alone(copy) => Some(copy.insert(reset_plan_states(input.clone())?).clone()),
        })
    }
    /// A consumer reads no more; the last one ends the execution.
    fn close(&self, slot: usize) {
        let mut budget = self.budget.lock().unwrap();
        let mut b = self.buffer.lock().unwrap();
        b.read[slot] = None;
        b.release(&mut budget);
        if b.read.iter().all(Option::is_none) {
            drop(b);
            drop(budget);
            // Nobody reads on: stop the execution now, not with the plan.
            // A driver holding the lock is a consumer that has not closed.
            if let Some(mut driver) = self.driver.try_lock() {
                *driver = Driver::Done;
            }
        }
    }
    /// The next item for the consumer at `slot`, driving the one execution
    /// of this partition when nothing buffered is ready.
    async fn next(&self, slot: usize, task: &Arc<TaskContext>) -> Option<Result<RecordBatch>> {
        let given = |r| match r {
            Ready::Batch(b) => Some(Ok(b)),
            Ready::End => None,
            Ready::Error(e) => Some(Err(DataFusionError::Shared(e))),
        };
        loop {
            if let Some(r) = self.ready(slot) {
                return given(r);
            }
            let mut driver = self.driver.lock().await;
            if let Some(r) = self.ready(slot) {
                return given(r);
            }
            if let Driver::Pending(plan) = &*driver {
                match plan.execute(self.partition, task.clone()) {
                    Ok(s) => *driver = Driver::Live(s),
                    Err(e) => {
                        *driver = Driver::Done;
                        self.fail(e);
                        continue;
                    }
                }
            }
            let Driver::Live(stream) = &mut *driver else {
                return Some(Err(super::exec::execution(
                    "shared subplan ended without a result",
                )));
            };
            let item = stream.next().await;
            let result = match item {
                Some(Ok(batch)) => self.push(batch),
                Some(Err(e)) => Err(e),
                None => {
                    self.buffer.lock().unwrap().done = true;
                    *driver = Driver::Done;
                    continue;
                }
            };
            if let Err(e) = result {
                *driver = Driver::Done;
                self.fail(e);
            }
        }
    }
}

/// Closes its part when the consumer drops the stream.
struct Consumer {
    // Only an actual reader keeps its context alive. Unopened partitions
    // must not prevent removal of abandoned rounds on the next execution.
    task: Arc<TaskContext>,
    part: Arc<Part>,
    slot: usize,
}

impl Drop for Consumer {
    fn drop(&mut self) {
        self.part.close(self.slot);
    }
}

/// Where a consumer's stream reads one partition.
enum Reader {
    Open(Consumer, Arc<dyn ExecutionPlan>),
    Shared(Consumer),
    Alone(SendableRecordBatchStream),
}

impl Reader {
    /// The next item, and where to read on unless it was an error.
    async fn next(self) -> Option<(Result<RecordBatch>, Option<Self>)> {
        let reader = match self {
            Self::Open(consumer, input) => match consumer.part.alone(consumer.slot, &input) {
                Ok(None) => Self::Shared(consumer),
                Ok(Some(copy)) => {
                    match copy.execute(consumer.part.partition, consumer.task.clone()) {
                        Ok(stream) => Self::Alone(stream),
                        Err(e) => return Some((Err(e), None)),
                    }
                }
                Err(e) => return Some((Err(e), None)),
            },
            reader => reader,
        };
        let (item, reader) = match reader {
            Self::Alone(mut stream) => (stream.next().await?, Self::Alone(stream)),
            Self::Shared(consumer) => (
                consumer.part.next(consumer.slot, &consumer.task).await?,
                Self::Shared(consumer),
            ),
            Self::Open(..) => unreachable!("opened above"),
        };
        let reader = item.is_ok().then_some(reader);
        Some((item, reader))
    }
}

impl Shared {
    fn new(id: usize, slots: usize, max_bytes: u64, key: Option<result_cache::Key>) -> Self {
        Self {
            key,
            max_bytes,
            id,
            slots,
            consumers: Mutex::new((0..slots).collect()),
            rounds: Mutex::new(vec![]),
            inputs: Mutex::new(vec![]),
        }
    }
    fn register(&self, slot: usize, input: &Arc<dyn ExecutionPlan>) {
        let mut inputs = self.inputs.lock().unwrap();
        if inputs.len() <= slot {
            inputs.resize(slot + 1, None);
        }
        inputs[slot] = Some(Arc::downgrade(input));
    }
    /// The input every partition of a new round runs.
    fn driver(&self, caller: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        self.inputs
            .lock()
            .unwrap()
            .iter()
            .find_map(|i| i.as_ref()?.upgrade())
            .unwrap_or_else(|| caller.clone())
    }
    /// The part a consumer slot reads for one partition. Every partition of
    /// a round runs from one plan, so rows partitioned by batch timing never
    /// mix two executions.
    fn part(
        &self,
        slot: usize,
        partition: usize,
        plan: &Arc<dyn ExecutionPlan>,
        task: &Arc<TaskContext>,
    ) -> Arc<Part> {
        let consumers = self.consumers.lock().unwrap().clone();
        let slots = self.slots.max(slot + 1);
        let partitions = plan.output_partitioning().partition_count();
        let mut rounds = self.rounds.lock().unwrap();
        // Never evict a live, partially opened round. A later partition
        // must not be read from another execution of a repartitioned input.
        rounds.retain(|r| {
            r.task.strong_count() > 0 && !r.executed.iter().flatten().all(|open| *open)
        });
        if let Some(r) = rounds.iter_mut().find(|r| {
            r.task.as_ptr() == Arc::as_ptr(task)
                && r.executed.get(slot).is_some_and(|e| !e[partition])
        }) {
            r.executed[slot][partition] = true;
            return r.parts[partition].clone();
        }
        // A repeated partition starts a new execution of this task.
        rounds.retain(|r| r.task.as_ptr() != Arc::as_ptr(task));
        let plan = self.driver(plan);
        let budget = Arc::new(Mutex::new(Budget {
            remaining: i64::try_from(self.max_bytes).unwrap_or(i64::MAX),
            reads: vec![Reads::Undecided; slots],
        }));
        let parts: Vec<_> = (0..partitions)
            .map(|p| {
                Arc::new(Part {
                    budget: budget.clone(),
                    partition: p,
                    driver: AsyncMutex::new(Driver::Pending(plan.clone())),
                    buffer: Mutex::new(Buffer {
                        batches: VecDeque::new(),
                        released: 0,
                        done: false,
                        error: None,
                        reservation: MemoryConsumer::new(format!(
                            "SharedSubplanExec[{}:{p}]",
                            self.id
                        ))
                        .register(task.memory_pool()),
                        read: (0..slots)
                            .map(|s| (s == slot || consumers.contains(&s)).then_some(0))
                            .collect(),
                    }),
                })
            })
            .collect();
        let mut executed = vec![vec![false; partitions]; slots];
        executed[slot][partition] = true;
        let part = parts[partition].clone();
        rounds.push(Round {
            task: Arc::downgrade(task),
            executed,
            parts,
        });
        part
    }
}

/// One consumer of a subtree that equal subtrees of the same query share:
/// all of them read one execution. See the module documentation.
pub struct SharedSubplanExec {
    input: Arc<dyn ExecutionPlan>,
    shared: Arc<Shared>,
    slot: usize,
    metrics: ExecutionPlanMetricsSet,
}

impl SharedSubplanExec {
    fn new(input: Arc<dyn ExecutionPlan>, shared: Arc<Shared>, slot: usize) -> Self {
        shared.register(slot, &input);
        Self {
            input,
            shared,
            slot,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }
}

impl fmt::Debug for SharedSubplanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSubplanExec")
            .field("group", &self.shared.id)
            .field("slot", &self.slot)
            .field("input", &self.input.name())
            .finish()
    }
}

impl DisplayAs for SharedSubplanExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SharedSubplanExec: group={}, consumer={}",
            self.shared.id, self.slot
        )
    }
}

impl ExecutionPlan for SharedSubplanExec {
    fn name(&self) -> &'static str {
        "SharedSubplanExec"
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
            return Err(super::exec::execution("SharedSubplanExec needs one child"));
        }
        let input = children.remove(0);
        // Another subtree may compute something else: run it on its own.
        let same = input.schema() == self.input.schema()
            && (self.shared.key.as_ref())
                .zip(result_cache::subtree_key(&input))
                .is_some_and(|(key, new)| key.same(&new));
        Ok(if same {
            Arc::new(Self::new(input, self.shared.clone(), self.slot))
        } else {
            input
        })
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let part = self
            .shared
            .part(self.slot, partition, &self.input, &context);
        let rows = MetricBuilder::new(&self.metrics).output_rows(partition);
        let consumer = Consumer {
            part,
            task: context,
            slot: self.slot,
        };
        // Ends after the first error.
        let stream = futures::stream::unfold(
            Some(Reader::Open(consumer, self.input.clone())),
            move |reader| {
                let rows = rows.clone();
                async move {
                    let (item, reader) = reader?.next().await?;
                    if let Ok(batch) = &item {
                        rows.add(batch.num_rows());
                    }
                    Some((item, reader))
                }
            },
        );
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{physical_plan::stream::RecordBatchStreamAdapter, prelude::SessionContext};
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Counts executions; optionally fails after the first batch.
    #[derive(Debug)]
    struct Counting {
        input: Arc<dyn ExecutionPlan>,
        calls: Arc<AtomicUsize>,
        fail: bool,
    }
    impl DisplayAs for Counting {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Counting")
        }
    }
    impl ExecutionPlan for Counting {
        fn name(&self) -> &'static str {
            "Counting"
        }
        fn properties(&self) -> &Arc<PlanProperties> {
            self.input.properties()
        }
        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }
        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }
        fn with_new_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }
        fn execute(&self, p: usize, task: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let input = self.input.execute(p, task)?;
            let fail = self.fail;
            let stream = input.enumerate().map(move |(i, b)| {
                if fail && i == 1 {
                    Err(DataFusionError::Execution("boom".into()))
                } else {
                    b
                }
            });
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema(),
                stream,
            )))
        }
    }

    /// Two partitions of three batches; returns the plan and its counter.
    fn input(fail: bool) -> (Arc<dyn ExecutionPlan>, Arc<AtomicUsize>) {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let batch = |start: i64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from_iter_values(start..start + 100))],
            )
            .unwrap()
        };
        let partitions = vec![
            vec![batch(0), batch(100), batch(200)],
            vec![batch(300), batch(400), batch(500)],
        ];
        let memory = MemorySourceConfig::try_new_exec(&partitions, schema, None).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let plan = Arc::new(Counting {
            input: memory,
            calls: calls.clone(),
            fail,
        });
        (plan, calls)
    }

    fn consumers(plan: &Arc<dyn ExecutionPlan>) -> [SharedSubplanExec; 2] {
        limited(plan, usize::MAX)
    }

    /// The memory of `n` batches of [`input`].
    fn batches(n: usize) -> usize {
        let values = Arc::new(Int64Array::from_iter_values(0..100));
        let batch = RecordBatch::try_from_iter([("v", values as _)]).unwrap();
        n * batch.get_array_memory_size()
    }

    fn limited(plan: &Arc<dyn ExecutionPlan>, max_bytes: usize) -> [SharedSubplanExec; 2] {
        let shared = Arc::new(Shared::new(0, 2, max_bytes as u64, None));
        [0, 1].map(|slot| SharedSubplanExec::new(plan.clone(), shared.clone(), slot))
    }

    async fn drain(mut s: SendableRecordBatchStream) -> Result<Vec<i64>> {
        let mut out = vec![];
        while let Some(b) = s.next().await {
            let b = b?;
            let a = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            out.extend(a.values().iter().copied());
        }
        Ok(out)
    }

    fn expected(partition: usize) -> Vec<i64> {
        let start = partition as i64 * 300;
        (start..start + 300).collect()
    }

    #[tokio::test]
    async fn one_execution_for_every_consumer_order() {
        let ctx = SessionContext::new();
        // Sequential, interleaved, and a stream created first but read last:
        // whichever consumer polls drives, so none waits on another.
        for order in 0..3 {
            let (plan, calls) = input(false);
            let [a, b] = consumers(&plan);
            let task = ctx.task_ctx();
            for p in 0..2 {
                let sa = a.execute(p, task.clone()).unwrap();
                let sb = b.execute(p, task.clone()).unwrap();
                let (ra, rb) = match order {
                    0 => (drain(sa).await.unwrap(), drain(sb).await.unwrap()),
                    1 => {
                        let (ra, rb) = futures::join!(drain(sa), drain(sb));
                        (ra.unwrap(), rb.unwrap())
                    }
                    _ => {
                        let rb = drain(sb).await.unwrap();
                        (drain(sa).await.unwrap(), rb)
                    }
                };
                assert_eq!(ra, expected(p));
                assert_eq!(rb, expected(p));
            }
            assert_eq!(calls.load(Ordering::SeqCst), 2, "order {order}");
            assert_eq!(task.memory_pool().reserved(), 0);
        }
    }

    #[tokio::test]
    async fn interleaved_tasks_keep_their_own_execution() {
        let ctx = SessionContext::new();
        let (plan, calls) = input(false);
        let [a, b] = consumers(&plan);
        let tasks: Vec<_> = (0..10).map(|_| ctx.task_ctx()).collect();
        for task in &tasks {
            assert_eq!(
                drain(a.execute(0, task.clone()).unwrap()).await.unwrap(),
                expected(0)
            );
        }
        for task in &tasks {
            assert_eq!(
                drain(b.execute(0, task.clone()).unwrap()).await.unwrap(),
                expected(0)
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), tasks.len());
        // The other partition was never opened.
        let weak = Arc::downgrade(&tasks[0]);
        drop(tasks);
        assert!(weak.upgrade().is_none());
    }

    #[tokio::test]
    async fn a_dropped_driver_hands_over() {
        let ctx = SessionContext::new();
        let (plan, calls) = input(false);
        let [a, b] = consumers(&plan);
        let task = ctx.task_ctx();
        let mut sa = a.execute(0, task.clone()).unwrap();
        let first = sa.next().await.unwrap().unwrap();
        assert_eq!(first.num_rows(), 100);
        drop(sa);
        // The other consumer reads the buffered batch, then drives on.
        assert_eq!(
            drain(b.execute(0, task.clone()).unwrap()).await.unwrap(),
            expected(0)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(task.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn errors_reach_every_consumer_once() {
        let ctx = SessionContext::new();
        let (plan, calls) = input(true);
        let [a, b] = consumers(&plan);
        let task = ctx.task_ctx();
        for c in [&a, &b] {
            let mut s = c.execute(1, task.clone()).unwrap();
            assert!(s.next().await.unwrap().is_ok());
            assert!(s.next().await.unwrap().is_err());
            assert!(s.next().await.is_none());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(task.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn a_late_consumer_of_a_large_output_runs_its_own_copy() {
        let ctx = SessionContext::new();
        // Room for four of the six batches.
        let (plan, calls) = input(false);
        let [a, b] = limited(&plan, batches(4));
        let task = ctx.task_ctx();
        let (b0, b1) = (
            b.execute(0, task.clone()).unwrap(),
            b.execute(1, task.clone()).unwrap(),
        );
        for p in 0..2 {
            let got = drain(a.execute(p, task.clone()).unwrap()).await.unwrap();
            assert_eq!(got, expected(p));
        }
        // It did not fit: nothing is held once each stream is open.
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(drain(b1).await.unwrap(), expected(1));
        assert_eq!(drain(b0).await.unwrap(), expected(0));
        // Both partitions, also the one that had fitted.
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(task.memory_pool().reserved(), 0);
        // With room it reads what was held.
        let [a, b] = limited(&plan, batches(6));
        for c in [&a, &b] {
            for p in 0..2 {
                let got = drain(c.execute(p, task.clone()).unwrap()).await.unwrap();
                assert_eq!(got, expected(p));
            }
        }
        assert_eq!(calls.load(Ordering::SeqCst), 6);
    }

    #[tokio::test]
    async fn consumers_that_started_finish_beyond_the_limit() {
        let ctx = SessionContext::new();
        let (plan, calls) = input(false);
        let [a, b] = limited(&plan, batches(1));
        let task = ctx.task_ctx();
        let (mut sa, mut sb) = (
            a.execute(0, task.clone()).unwrap(),
            b.execute(0, task.clone()).unwrap(),
        );
        for s in [&mut sa, &mut sb] {
            assert_eq!(s.next().await.unwrap().unwrap().num_rows(), 100);
        }
        // What both have read is gone.
        assert_eq!(task.memory_pool().reserved(), 0);
        assert_eq!(drain(sa).await.unwrap(), expected(0)[100..]);
        assert_eq!(task.memory_pool().reserved(), batches(2));
        assert_eq!(drain(sb).await.unwrap(), expected(0)[100..]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(task.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn a_new_task_runs_again() {
        let ctx = SessionContext::new();
        let (plan, calls) = input(false);
        let [a, b] = consumers(&plan);
        for _ in 0..2 {
            let task = ctx.task_ctx();
            assert_eq!(
                drain(a.execute(0, task.clone()).unwrap()).await.unwrap(),
                expected(0)
            );
            assert_eq!(
                drain(b.execute(0, task.clone()).unwrap()).await.unwrap(),
                expected(0)
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
