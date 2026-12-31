//! Column lineage through joins (TPC-H stage D0).
//!
//! Three planning-time facts about a plan's output, each proven from the
//! immutable memory snapshots the plan later streams, or left unknown:
//!
//! - [`column_range`]: a column's value interval (B2's range proofs), which
//!   pass unchanged through filters, column projections and joins: every
//!   output value of a join is a value of one of its inputs (or NULL).
//! - [`unique`]: whether a set of output columns has no two rows with equal
//!   non-NULL values. A snapshot is scanned; filters and column projections
//!   keep uniqueness; an inner join keeps the uniqueness of one side's columns
//!   when the other side's join keys are unique (each row then matches at
//!   most once); semi and anti joins keep their side's; a grouped aggregate's
//!   key columns are unique.
//! - [`join_bound`]: an upper bound of a join's output rows: the probe side's
//!   bound when the build keys are unique, and so on (see the function).
//!
//! Rows with a NULL key column are ignored by [`unique`]: they never match an
//! equi-join key, so they cannot multiply join output.
use super::{CubeExec, bounds::Blocks, fragment::reject, join::CubeHashJoinExec, range::Interval};
use ::datafusion::{
    arrow::row::{RowConverter, SortField},
    common::{JoinType, NullEquality},
    datasource::source::DataSourceExec,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties,
        aggregates::{AggregateExec, AggregateMode},
        coalesce_partitions::CoalescePartitionsExec,
        filter::FilterExec,
        joins::HashJoinExec,
        projection::ProjectionExec,
        repartition::RepartitionExec,
    },
};
use arrow_array::{
    Array, ArrayRef,
    cast::AsArray,
    types::{Date32Type, Int8Type, Int16Type, Int32Type, Int64Type},
};
use arrow_schema::DataType;
use std::{
    collections::{BTreeMap, HashSet},
    sync::{Arc, Mutex, Weak},
};

type Placement<T> = std::result::Result<T, super::Unsupported>;

const MAX_DEPTH: usize = 128;

/// Which input of a join an output column comes from, and its index there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    Left(usize),
    Right(usize),
    /// A mark column (LeftMark / RightMark): not an input column.
    Mark,
}

/// The origin of each output column of `join`, after its projection.
pub(crate) fn join_origins(join: &HashJoinExec) -> Vec<Origin> {
    let left = join.left().schema().fields().len();
    let right = join.right().schema().fields().len();
    let lefts = (0..left).map(Origin::Left);
    let rights = (0..right).map(Origin::Right);
    let all: Vec<Origin> = match join.join_type() {
        JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
            lefts.chain(rights).collect()
        }
        JoinType::LeftSemi | JoinType::LeftAnti => lefts.collect(),
        JoinType::RightSemi | JoinType::RightAnti => rights.collect(),
        JoinType::LeftMark => lefts.chain([Origin::Mark]).collect(),
        JoinType::RightMark => rights.chain([Origin::Mark]).collect(),
    };
    match join.projection.as_deref() {
        Some(p) => p.iter().map(|&i| all[i]).collect(),
        None => all,
    }
}

/// The hash join behind `plan`, original or replaced by the device.
pub(crate) fn hash_join(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.is::<HashJoinExec>() {
        return Some(plan.clone());
    }
    if let Some(join) = plan.downcast_ref::<super::KeyBitmapJoinExec>() {
        return Some(join.source_plan());
    }
    plan.downcast_ref::<CubeHashJoinExec>()
        .map(CubeHashJoinExec::source_plan)
}

/// Join key columns of one side, when they are plain columns and NULL keys
/// match nothing (otherwise NULL keys, which [`unique`] ignores, could match).
pub(crate) fn key_columns(join: &HashJoinExec, left: bool) -> Option<Vec<usize>> {
    if join.null_equality() != NullEquality::NullEqualsNothing {
        return None;
    }
    columns(
        join.on()
            .iter()
            .map(|(l, r)| if left { l.clone() } else { r.clone() }),
    )
}

/// Column indices of `exprs` when every one is a plain column.
fn columns(exprs: impl IntoIterator<Item = Arc<dyn PhysicalExpr>>) -> Option<Vec<usize>> {
    exprs
        .into_iter()
        .map(|e| e.downcast_ref::<Column>().map(Column::index))
        .collect()
}

/// The columns of a batch of a snapshot, as they are stored.
type Stored<'a> = &'a [ArrayRef];

/// The memory snapshot behind `plan`, and the source column of each output
/// column.
fn memory(plan: &Arc<dyn ExecutionPlan>) -> Option<(Vec<Stored<'_>>, Vec<usize>)> {
    let (batches, columns) = super::narrow::stored(plan.downcast_ref::<DataSourceExec>()?)?;
    let width = plan.schema().fields().len();
    let known = |b: &Stored| columns.iter().all(|&c| c < b.len());
    (columns.len() == width && batches.iter().all(known)).then_some((batches, columns))
}

/// The plan a device node replaced, which produces the same rows: lineage
/// proofs read through device fragments and aggregates (joins are handled by
/// [`hash_join`]).
fn device_source(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    if let Some(fragment) = plan.downcast_ref::<CubeExec>() {
        return Some(fragment.source_plan());
    }
    if let Some(group) = plan.downcast_ref::<super::CubeGroupAggregateExec>() {
        return Some(group.source_plan());
    }
    if let Some(clustered) = plan.downcast_ref::<super::clustered::ClusteredAggregateExec>() {
        return Some(clustered.source_plan());
    }
    if let Some(radix) = plan.downcast_ref::<super::radix::RadixAggregateExec>() {
        return Some(radix.source_plan());
    }
    if let Some(first) = plan.downcast_ref::<super::first_rows::FirstRowsExec>() {
        return Some(first.source_plan());
    }
    if let Some(fused) = plan.downcast_ref::<super::fused::FusedAggregateExec>() {
        return Some(fused.source_plan());
    }
    plan.downcast_ref::<super::CubeAggregateExec>()
        .map(super::CubeAggregateExec::source_plan)
}

/// Plans whose output rows are input rows with the same columns.
pub(crate) fn passthrough(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<RepartitionExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<super::CachedJoinResultExec>()
        || plan.is::<super::SharedSubplanExec>()
        || plan.is::<super::SharedViewsExec>()
        || plan.is::<super::DirectBuildExec>()
        || plan.is::<super::BalancedScanExec>()
        || plan.is::<super::yields::YieldExec>()
}

/// The interval of output column `column` of `plan`; `None` is unknown. Only
/// the snapshot column it comes from is scanned.
pub(crate) fn column_range(
    plan: &Arc<dyn ExecutionPlan>,
    column: usize,
    depth: usize,
) -> Option<Interval> {
    if depth > MAX_DEPTH {
        return None;
    }
    if let Some((batches, columns)) = memory(plan) {
        return snapshot_range(&batches, *columns.get(column)?);
    }
    if passthrough(plan) {
        return column_range(plan.children()[0], column, depth + 1);
    }
    if let Some(source) = device_source(plan) {
        return column_range(&source, column, depth + 1);
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let column = match filter.projection() {
            Some(p) => *p.get(column)?,
            None => column,
        };
        return column_range(filter.input(), column, depth + 1);
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let expr = &projection.expr().get(column)?.expr;
        let column = expr.downcast_ref::<Column>()?.index();
        return column_range(projection.input(), column, depth + 1);
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        // A key of a group is the value of one of its rows.
        let group = aggregate.group_expr();
        let (expr, _) = group.expr().get(column).filter(|_| group.is_single())?;
        let column = expr.downcast_ref::<Column>()?.index();
        return column_range(aggregate.input(), column, depth + 1);
    }
    let join = hash_join(plan)?;
    let join: &HashJoinExec = join.downcast_ref().expect("hash join");
    match *join_origins(join).get(column)? {
        Origin::Left(i) => column_range(join.left(), i, depth + 1),
        Origin::Right(i) => column_range(join.right(), i, depth + 1),
        Origin::Mark => None,
    }
}

/// Whether `cols` of `plan`'s output never hold two rows with equal values
/// (rows with a NULL in `cols` ignored). `false` is "not proven".
pub(crate) fn unique(plan: &Arc<dyn ExecutionPlan>, cols: &[usize], depth: usize) -> bool {
    if cols.is_empty() || depth > MAX_DEPTH {
        return false;
    }
    if let Some((batches, columns)) = memory(plan) {
        let source: Vec<usize> = cols.iter().map(|&c| columns[c]).collect();
        let schema = plan.schema();
        let types: Vec<_> = (cols.iter())
            .map(|&c| schema.field(c).data_type().clone())
            .collect();
        return snapshot_unique(&batches, &source, &types);
    }
    if passthrough(plan) {
        return unique(plan.children()[0], cols, depth + 1);
    }
    if let Some(source) = device_source(plan) {
        return unique(&source, cols, depth + 1);
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let mapped: Vec<usize> = match filter.projection() {
            Some(p) => cols.iter().map(|&c| p[c]).collect(),
            None => cols.to_vec(),
        };
        return unique(filter.input(), &mapped, depth + 1);
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let exprs = projection.expr();
        let Some(mapped) = columns(cols.iter().map(|&c| exprs[c].expr.clone())) else {
            return false;
        };
        return unique(projection.input(), &mapped, depth + 1);
    }
    if let Some(join) = hash_join(plan) {
        let join: &HashJoinExec = join.downcast_ref().expect("hash join");
        let origins = join_origins(join);
        let picked: Vec<Origin> = cols.iter().map(|&c| origins[c]).collect();
        let lefts: Option<Vec<usize>> = picked
            .iter()
            .map(|o| match o {
                Origin::Left(i) => Some(*i),
                _ => None,
            })
            .collect();
        let rights: Option<Vec<usize>> = picked
            .iter()
            .map(|o| match o {
                Origin::Right(i) => Some(*i),
                _ => None,
            })
            .collect();
        let left_keys = key_columns(join, true);
        let right_keys = key_columns(join, false);
        return match join.join_type() {
            JoinType::LeftSemi | JoinType::LeftAnti => {
                lefts.is_some_and(|l| unique(join.left(), &l, depth + 1))
            }
            JoinType::RightSemi | JoinType::RightAnti => {
                rights.is_some_and(|r| unique(join.right(), &r, depth + 1))
            }
            JoinType::Inner => {
                // Columns of one side stay unique when each of its rows
                // matches at most one row of the other side.
                (rights
                    .as_ref()
                    .is_some_and(|r| unique(join.right(), r, depth + 1))
                    && left_keys.is_some_and(|k| unique(join.left(), &k, depth + 1)))
                    || (lefts
                        .as_ref()
                        .is_some_and(|l| unique(join.left(), l, depth + 1))
                        && right_keys.is_some_and(|k| unique(join.right(), &k, depth + 1)))
            }
            _ => false,
        };
    }
    if let Some(agg) = plan.downcast_ref::<AggregateExec>() {
        let group = agg.group_expr();
        let keys = group.expr().len();
        let complete = matches!(
            agg.mode(),
            AggregateMode::Single
                | AggregateMode::SinglePartitioned
                | AggregateMode::Final
                | AggregateMode::FinalPartitioned
        );
        // Output columns 0..keys are the group keys: unique together.
        return complete
            && keys > 0
            && group.groups().len() == 1
            && group.null_expr().is_empty()
            && (0..keys).all(|k| cols.contains(&k));
    }
    false
}

/// What was proven of snapshot columns, by the addresses of their arrays. Each
/// placement attempt of each query asks again, and a scan of a large snapshot
/// costs as much as running the query on the CPU. Arrays do not change, and a
/// weak handle keeps an address from being used again, but not the memory of
/// a column that left its cache.
struct Proofs<T>(Mutex<BTreeMap<Vec<usize>, Proof<T>>>);
struct Proof<T> {
    holds: T,
    arrays: Vec<Weak<dyn Array>>,
}
const PROOFS: usize = 256;

static RANGES: Proofs<Option<Interval>> = Proofs(Mutex::new(BTreeMap::new()));
static UNIQUE: Proofs<bool> = Proofs(Mutex::new(BTreeMap::new()));
static BLOCKS: Proofs<Option<Blocks>> = Proofs(Mutex::new(BTreeMap::new()));
static SAMPLES: Proofs<Option<Blocks>> = Proofs(Mutex::new(BTreeMap::new()));

impl<T: Clone> Proofs<T> {
    /// What `prove` finds of the columns `cols` of `batches`, or found before.
    fn get(&self, batches: &[Stored], cols: &[usize], prove: impl FnOnce() -> T) -> T {
        let arrays = || batches.iter().flat_map(|b| cols.iter().map(|&c| &b[c]));
        let key = arrays().map(|array| Arc::as_ptr(array) as *const () as usize);
        let key: Vec<usize> = key.chain([cols.len()]).collect();
        if let Some(proof) = self.0.lock().unwrap().get(&key) {
            return proof.holds.clone();
        }
        let proof = Proof {
            holds: prove(),
            arrays: arrays().map(Arc::downgrade).collect(),
        };
        let holds = proof.holds.clone();
        let mut proofs = self.0.lock().unwrap();
        if proofs.len() >= PROOFS {
            proofs.retain(|_, proof| proof.arrays.iter().all(|a| a.strong_count() > 0));
        }
        if proofs.len() >= PROOFS {
            proofs.clear();
        }
        proofs.insert(key, proof);
        holds
    }
}

/// [`super::range::column_range`] of column `c` of `batches`, cached.
fn snapshot_range(batches: &[Stored], c: usize) -> Option<Interval> {
    RANGES.get(batches, &[c], || {
        let _span = super::profile::planning_span("snapshot_range");
        let arrays: Vec<ArrayRef> = batches.iter().map(|b| b[c].clone()).collect();
        super::range::column_range(&arrays)
    })
}

/// [`super::range::blocks`] of the column `column` of `scan`, cached; `None`
/// too if it reads no snapshot in memory.
pub(crate) fn blocks(
    scan: &Arc<dyn ExecutionPlan>,
    column: usize,
    sampled: Option<usize>,
) -> Option<Blocks> {
    let (batches, columns) = memory(scan)?;
    let c = *columns.get(column)?;
    let known = if sampled.is_some() { &SAMPLES } else { &BLOCKS };
    known.get(&batches, &[c], || {
        let _span = super::profile::planning_span("snapshot_blocks");
        let arrays: Vec<ArrayRef> = batches.iter().map(|b| b[c].clone()).collect();
        super::range::blocks(&arrays, sampled)
    })
}

/// Whether no two rows of `cols` of `batches`, which have `types`, are valid
/// and equal, cached.
fn snapshot_unique(batches: &[Stored], cols: &[usize], types: &[DataType]) -> bool {
    UNIQUE.get(batches, cols, || {
        let _span = super::profile::planning_span("snapshot_unique");
        scan_unique(batches, cols, types)
    })
}

/// An increasing primary key closes each run permanently, so the secondary
/// values need only be distinct within that run. Carry the open run across
/// batch and partition boundaries. Partitioned snapshots can store their
/// individually ordered batches in arbitrary order. Visit them by their
/// first valid primary key; overlapping or disordered batches still give
/// no proof and send the entire input to the general check.
fn ordered_unique(batches: &[Stored], primary: usize, secondary: usize) -> Option<bool> {
    use arrow_array::Int64Array;
    let mut ordered = Vec::with_capacity(batches.len());
    for batch in batches {
        let keys = batch[primary].as_any().downcast_ref::<Int64Array>()?;
        let values = batch[secondary].as_any().downcast_ref::<Int64Array>()?;
        if let Some(first) = keys
            .iter()
            .enumerate()
            .find_map(|(i, key)| key.filter(|_| values.is_valid(i)))
        {
            ordered.push((first, keys, values));
        }
    }
    ordered.sort_unstable_by_key(|(first, _, _)| *first);
    let mut last = None;
    let mut run = [0i64; 16];
    let mut len = 0;
    for (_, keys, values) in ordered {
        for (i, key) in keys.iter().enumerate() {
            let Some(key) = key else { continue };
            if values.is_null(i) {
                continue;
            }
            if last.is_some_and(|prev| key < prev) {
                return None;
            }
            if last != Some(key) {
                last = Some(key);
                len = 0;
            }
            let v = values.value(i);
            if run[..len].contains(&v) {
                return Some(false);
            }
            *run.get_mut(len)? = v;
            len += 1;
        }
    }
    Some(true)
}

/// Whether an Int64 column has no repeated value, proven on every core when
/// it increases: within each batch, then across the batches' ends. Disorder
/// gives no proof, as in [`ordered_unique`].
fn increasing(batches: &[Stored], column: usize) -> Option<bool> {
    use arrow_array::Int64Array;
    use std::sync::atomic::{AtomicBool, Ordering};
    let keys: Vec<&Int64Array> = batches
        .iter()
        .map(|b| b[column].as_primitive_opt::<Int64Type>())
        .collect::<Option<_>>()?;
    let mut ends: Vec<Option<(i64, i64)>> = vec![None; keys.len()];
    let (unordered, repeated) = (AtomicBool::new(false), AtomicBool::new(false));
    super::scan::parallel(
        keys.iter().map(|k| k.len()).sum(),
        keys.iter().zip(&mut ends),
        || (),
        |_, (keys, ends)| {
            if unordered.load(Ordering::Relaxed) || repeated.load(Ordering::Relaxed) {
                return;
            }
            for key in keys.iter().flatten() {
                match ends {
                    None => *ends = Some((key, key)),
                    Some((_, last)) if *last < key => *last = key,
                    Some((_, last)) => {
                        let flag = if *last == key { &repeated } else { &unordered };
                        flag.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            }
        },
    );
    // Equal neighbors are a repeated key whatever the order of the rest.
    if repeated.into_inner() {
        return Some(false);
    }
    if unordered.into_inner() {
        return None;
    }
    let mut ranges: Vec<_> = ends.into_iter().flatten().collect();
    ranges.sort_unstable_by_key(|(first, _)| *first);
    let mut last = None;
    for (first, end) in ranges {
        match last {
            Some(last) if first == last => return Some(false),
            Some(last) if first < last => return None,
            _ => last = Some(end),
        }
    }
    Some(true)
}

/// Distinct keys a uniqueness set has room for up front. Most scanned
/// columns are not unique and repeat a key long before this; reserving the
/// whole column would cost more than finding that out.
const UNIQUE_SET_ROWS: usize = 1 << 16;

fn scan_unique(batches: &[Stored], cols: &[usize], types: &[DataType]) -> bool {
    let ordered = match cols {
        [c] => increasing(batches, *c),
        [a, b] => ordered_unique(batches, *a, *b).or_else(|| ordered_unique(batches, *b, *a)),
        _ => None,
    };
    ordered.unwrap_or_else(|| hash_unique(batches, cols, types))
}

fn hash_unique(batches: &[Stored], cols: &[usize], types: &[DataType]) -> bool {
    if let [c] = cols {
        let integral = |b: &Stored| -> Option<Vec<Option<i64>>> {
            let a = &b[*c];
            Some(match a.data_type() {
                DataType::Int8 => a
                    .as_primitive::<Int8Type>()
                    .iter()
                    .map(|v| v.map(i64::from))
                    .collect(),
                DataType::Int16 => a
                    .as_primitive::<Int16Type>()
                    .iter()
                    .map(|v| v.map(i64::from))
                    .collect(),
                DataType::Int32 => a
                    .as_primitive::<Int32Type>()
                    .iter()
                    .map(|v| v.map(i64::from))
                    .collect(),
                DataType::Date32 => a
                    .as_primitive::<Date32Type>()
                    .iter()
                    .map(|v| v.map(i64::from))
                    .collect(),
                DataType::Int64 => a.as_primitive::<Int64Type>().iter().collect(),
                _ => return None,
            })
        };
        if batches.iter().all(|b| {
            matches!(
                b[*c].data_type(),
                DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Date32
                    | DataType::Int64
            )
        }) {
            let mut seen = HashSet::with_capacity(UNIQUE_SET_ROWS);
            for b in batches {
                for v in integral(b).expect("integral").into_iter().flatten() {
                    if !seen.insert(v) {
                        return false;
                    }
                }
            }
            return true;
        }
    }
    if batches.is_empty() {
        return true;
    }
    let fields: Vec<SortField> = types.iter().cloned().map(SortField::new).collect();
    let Ok(converter) = RowConverter::new(fields) else {
        return false;
    };
    let mut seen = HashSet::with_capacity(UNIQUE_SET_ROWS);
    for b in batches {
        let wide = |(&c, t): (&usize, &DataType)| super::narrow::widen(&b[c], t);
        let Ok(arrays) = cols
            .iter()
            .zip(types)
            .map(wide)
            .collect::<Result<Vec<_>, _>>()
        else {
            return false;
        };
        let Ok(converted) = converter.convert_columns(&arrays) else {
            return false;
        };
        for (i, row) in converted.iter().enumerate() {
            if arrays.iter().any(|a| a.is_null(i)) {
                continue;
            }
            if !seen.insert(row.owned()) {
                return false;
            }
        }
    }
    true
}

/// An upper bound of `join`'s output rows from its inputs' bounds.
///
/// Inner: the probe (right) bound when the build keys are unique, the build
/// bound when the probe keys are unique, else their product. Semi and anti
/// joins: their side's bound. Outer joins: the preserved side's bound when
/// the other side's keys are unique, else that bound plus the product. A join
/// filter only removes pairs, so it never raises a bound.
pub(crate) fn join_bound(
    plan: &Arc<dyn ExecutionPlan>,
    depth: usize,
    bound: impl Fn(&Arc<dyn ExecutionPlan>, usize) -> Placement<u64>,
) -> Option<Placement<u64>> {
    let join = hash_join(plan)?;
    let join: &HashJoinExec = join.downcast_ref().expect("hash join");
    let overflow = || reject("unknown_aggregate_bound", "join row bound overflow");
    let left_keys = key_columns(join, true);
    let right_keys = key_columns(join, false);
    let left_unique = || {
        left_keys
            .as_ref()
            .is_some_and(|k| unique(join.left(), k, depth + 1))
    };
    let right_unique = || {
        right_keys
            .as_ref()
            .is_some_and(|k| unique(join.right(), k, depth + 1))
    };
    Some((|| {
        let l = || bound(join.left(), depth + 1);
        let r = || bound(join.right(), depth + 1);
        let product = |l: u64, r: u64| l.checked_mul(r).ok_or_else(overflow);
        Ok(match join.join_type() {
            JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => l()?,
            JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => r()?,
            JoinType::Inner => {
                if left_unique() {
                    r()?
                } else if right_unique() {
                    l()?
                } else {
                    product(l()?, r()?)?
                }
            }
            JoinType::Left => {
                let l = l()?;
                if right_unique() {
                    l
                } else {
                    l.checked_add(product(l, r()?)?).ok_or_else(overflow)?
                }
            }
            JoinType::Right => {
                let r = r()?;
                if left_unique() {
                    r
                } else {
                    r.checked_add(product(l()?, r)?).ok_or_else(overflow)?
                }
            }
            JoinType::Full => {
                let (l, r) = (l()?, r()?);
                l.checked_add(r)
                    .and_then(|s| s.checked_add(l.checked_mul(r)?))
                    .ok_or_else(overflow)?
            }
        })
    })())
}

/// An upper bound of an aggregate's output rows: its input's bound when
/// grouped (each group has a row), one per input partition otherwise.
pub(crate) fn aggregate_bound(
    plan: &Arc<dyn ExecutionPlan>,
    depth: usize,
    bound: impl Fn(&Arc<dyn ExecutionPlan>, usize) -> Placement<u64>,
) -> Option<Placement<u64>> {
    let agg = plan.downcast_ref::<AggregateExec>()?;
    if agg.group_expr().is_true_no_grouping() {
        let parts = agg.input().output_partitioning().partition_count().max(1);
        return Some(Ok(parts as u64));
    }
    let sets = agg.group_expr().groups().len().max(1) as u64;
    Some(bound(agg.input(), depth + 1).and_then(|b| {
        b.checked_mul(sets)
            .ok_or_else(|| reject("unknown_aggregate_bound", "aggregate row bound overflow"))
    }))
}

#[cfg(test)]
mod tests {
    use super::{hash_unique, increasing, ordered_unique, scan_unique};
    use arrow_array::{ArrayRef, Decimal128Array, Int64Array, RecordBatch};
    use arrow_schema::DataType;
    use std::sync::Arc;

    const TYPES: [DataType; 2] = [DataType::Int64, DataType::Int64];

    fn batch(a: Vec<Option<i64>>, b: Vec<Option<i64>>) -> RecordBatch {
        RecordBatch::try_from_iter([
            ("a", Arc::new(Int64Array::from(a)) as ArrayRef),
            ("b", Arc::new(Int64Array::from(b)) as ArrayRef),
        ])
        .unwrap()
    }

    #[test]
    fn proofs_do_not_keep_columns() {
        let column: ArrayRef = Arc::new(Int64Array::from(vec![3, 1, 2]));
        let weak = Arc::downgrade(&column);
        let rows = [std::slice::from_ref(&column)];
        assert!(super::snapshot_range(&rows, 0).is_some());
        assert!(super::snapshot_unique(&rows, &[0], &TYPES[..1]));
        // Not asked again while the column lives.
        let known = super::UNIQUE.get(&rows, &[0], || panic!("it was proven"));
        assert!(known);
        drop(column);
        assert_eq!(weak.strong_count(), 0);
    }

    #[test]
    fn ordered_proofs_match_hashing_across_nulls_and_batch_boundaries() {
        // Exhaust four rows of two columns over three values. Include an
        // empty batch and nonzero slice offsets. Skip a key if any part is NULL.
        for mut n in 0..3usize.pow(8) {
            let mut next = || {
                let v = [None, Some(i64::MIN), Some(i64::MAX)][n % 3];
                n /= 3;
                v
            };
            let input = batch(
                (0..4).map(|_| next()).collect(),
                (0..4).map(|_| next()).collect(),
            );
            let pieces = [input.slice(0, 2), input.slice(2, 0), input.slice(2, 2)];
            let refs = pieces.each_ref().map(RecordBatch::columns);
            for cols in [&[0][..], &[0, 1], &[1, 0]] {
                assert_eq!(
                    scan_unique(&refs, cols, &TYPES[..cols.len()]),
                    hash_unique(&refs, cols, &TYPES[..cols.len()]),
                    "{input:?} {cols:?}"
                );
            }
        }
    }

    #[test]
    fn long_runs_and_disorder_fall_back_without_losing_prior_keys() {
        let a = batch(vec![Some(3); 32], (0..32).rev().map(Some).collect());
        let b = batch(vec![Some(3)], vec![Some(31)]);
        assert_eq!(ordered_unique(&[a.columns()], 0, 1), None);
        assert!(scan_unique(&[a.columns()], &[0, 1], &TYPES));
        assert!(!scan_unique(&[a.columns(), b.columns()], &[0, 1], &TYPES));
        let c = batch(
            vec![Some(2), Some(1), Some(2)],
            vec![Some(7), Some(9), Some(7)],
        );
        assert_eq!(increasing(&[c.columns()], 0), None);
        assert!(!scan_unique(&[c.columns()], &[0], &TYPES[..1]));
        assert!(!scan_unique(&[c.columns()], &[0, 1], &TYPES));
        let d = batch(
            vec![Some(2), Some(1), Some(2)],
            vec![Some(7), Some(7), Some(8)],
        );
        assert_eq!(ordered_unique(&[d.columns()], 1, 0), Some(true));
        assert!(scan_unique(&[d.columns()], &[0, 1], &TYPES));
    }

    #[test]
    fn ordered_proofs_accept_interleaved_partition_batches() {
        let first = batch(vec![Some(1), Some(2)], vec![Some(10), Some(11)]);
        let middle = batch(vec![Some(3), Some(4)], vec![Some(10), Some(11)]);
        let last = batch(vec![Some(5), Some(6)], vec![Some(10), Some(11)]);
        let interleaved = [&last, &first, &middle].map(RecordBatch::columns);
        assert_eq!(increasing(&interleaved, 0), Some(true));
        assert_eq!(ordered_unique(&interleaved, 0, 1), Some(true));

        // A duplicate split across batches still cannot be proven unique.
        let duplicate = batch(vec![Some(2), Some(3)], vec![Some(11), Some(12)]);
        let interleaved = [&last, &duplicate, &first].map(RecordBatch::columns);
        assert!(!scan_unique(&interleaved, &[0], &TYPES[..1]));
        assert!(!scan_unique(&interleaved, &[0, 1], &TYPES));
    }

    #[test]
    fn columns_stored_narrow_keep_their_proofs() {
        let decimal = DataType::Decimal128(15, 2);
        let column = |values: Vec<Option<i128>>| -> ArrayRef {
            let wide = Decimal128Array::from(values).with_data_type(decimal.clone());
            super::super::narrow::narrow(&(Arc::new(wide) as ArrayRef))
        };
        // Stored as Int8, Int16 and as it is: the same value is the same key.
        let small = [column(vec![Some(1), None, Some(2)])];
        let medium = [column(vec![Some(1000), None])];
        let wide = [column(vec![Some(1 << 80), Some(3)])];
        let again = [column(vec![Some(1 << 90), Some(2)])];
        let types = [decimal.clone()];
        let distinct = [&small[..], &medium, &wide];
        assert!(scan_unique(&distinct, &[0], &types));
        assert!(!scan_unique(&[&small, &medium, &again], &[0], &types));
        assert!(scan_unique(&distinct[..2], &[0], &types));
        assert!(!scan_unique(&[&small, &medium, &medium], &[0], &types));
        let range = super::snapshot_range(&distinct, 0).unwrap();
        assert_eq!((range.lo, range.hi), (1, 1 << 80));
    }
}
