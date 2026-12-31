//! Aggregate the large input of a join before it
//! (`docs/experiments/heldout-2026-12.md`).
//!
//! A query that adds up orders by the name and address of their customer
//! groups the joined rows by strings:
//!
//! ```text
//! Aggregate(Customer ⋈ Orders) GROUP BY name, address
//! ```
//!
//! The join carries the strings to every order, and both phases of the
//! aggregate hash and compare them there. The strings are the same for every
//! order of one customer, so this rule adds up the orders of each customer
//! first, by the integer the join compares, and then what the customers of
//! one name and address have:
//!
//! ```text
//! Merge(Customer ⋈ Aggregate(Orders) GROUP BY customer) GROUP BY name, address
//! ```
//!
//! This holds for any inner equi-join: rows of the large input with equal
//! keys find the same rows of the other one, so whatever a group has of them
//! it has of all of them, and as often. It needs no proof about the other
//! input's keys. The large input may itself be reached through more joins.
//!
//! Rows that find no partner are added up too, which must not fail: only
//! arguments that never fail are taken, and no sum of 64-bit integers that is
//! checked ([`super::checked`]).
//!
//! The rule runs before DataFusion's join selection, which places the new
//! joins like any other. It is worth it when most rows find a partner, the
//! keys are few next to the rows, and the groups are many: the rows of a few
//! groups are added up as they come ([`super::fused`]).
use super::{
    checked::{CheckedSum, is_sum},
    dictionary::{self, HashedHasher},
    estimate,
    exec::with_children,
    filter_order,
    late_columns::{Tables, column, places, prune, through},
    lineage::{Origin, join_origins},
    shared::remap,
};
use ::datafusion::{
    common::{
        JoinType, Result, ScalarValue,
        config::ConfigOptions,
        hash_utils::create_hashes,
        tree_node::{Transformed, TreeNode},
    },
    execution::SessionStateBuilder,
    functions_aggregate::{
        average::Avg,
        count::{Count, count_udaf},
        min_max::{Max, Min},
        sum::sum_udaf,
    },
    logical_expr::{AggregateUDF, Operator},
    physical_expr::{
        PhysicalExpr,
        aggregate::{AggregateExprBuilder, AggregateFunctionExpr},
        expressions::{BinaryExpr, CastExpr, Column, Literal, case},
        projection::ProjectionExpr,
        utils::collect_columns,
    },
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan,
        aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
        joins::{HashJoinExec, PartitionMode},
        projection::ProjectionExec,
        repartition::REPARTITION_RANDOM_STATE,
    },
};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    hash::BuildHasherDefault,
    sync::Arc,
};

mod computed;
mod sets;

const MAX_DEPTH: usize = 64;
/// Keys an early aggregate may group by: more are rarely few.
const MAX_KEYS: usize = 2;
/// Rows per key from which adding them up first is worth a second aggregate.
const ROWS_PER_KEY: f64 = 4.0;
/// The part of the rows that must reach the aggregate: the rest is added up
/// for nothing.
const REACHING: f64 = 0.5;
/// Groups from which their rows are better added up by key. A fused aggregate
/// has at most as many.
const MANY_GROUPS: u64 = 4096;
/// Blocks of a table's rows needed to tell how many values there are.
const FEWEST_BLOCKS: usize = 3;
/// Rows of each that are looked at.
const BLOCK_ROWS: usize = 256;

#[derive(Debug)]
struct EarlyGroups {
    min_rows: u64,
}

/// Run [`EarlyGroups`] right before DataFusion's join selection. A caller
/// that removed join selection keeps its plans as they are.
pub(super) fn install(mut builder: SessionStateBuilder, min_rows: u64) -> SessionStateBuilder {
    let mut rules = builder
        .physical_optimizers()
        .take()
        .unwrap_or_default()
        .rules;
    if let Some(at) = rules.iter().position(|r| r.name() == "join_selection") {
        rules.insert(at, Arc::new(EarlyGroups { min_rows }));
    }
    builder.with_physical_optimizer_rules(rules)
}

impl PhysicalOptimizerRule for EarlyGroups {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let _span = super::profile::planning_span("early_groups");
        plan.transform_down(|plan| {
            let rules = [sets::rewrite, computed::rewrite, rewrite];
            let mut new = None;
            for rule in rules {
                new = rule(&plan, self.min_rows)?;
                if new.is_some() {
                    break;
                }
            }
            Ok(match new {
                Some(new) => Transformed::yes(new),
                None => Transformed::no(plan),
            })
        })
        .map(|t| t.data)
    }
    fn name(&self) -> &str {
        "cuberel_early_groups"
    }
    fn schema_check(&self) -> bool {
        true
    }
}

// --- What is added up --------------------------------------------------------

/// An aggregate of the large input's rows.
#[derive(Clone)]
struct Early {
    function: Arc<AggregateUDF>,
    arguments: Vec<Arc<dyn PhysicalExpr>>,
    filter: Option<Arc<dyn PhysicalExpr>>,
    name: String,
}

impl Early {
    fn expressions(&self) -> impl Iterator<Item = &Arc<dyn PhysicalExpr>> {
        self.arguments.iter().chain(&self.filter)
    }

    /// The same over another input.
    fn over(
        &self,
        map: impl Fn(&Arc<dyn PhysicalExpr>) -> Option<Arc<dyn PhysicalExpr>>,
    ) -> Option<Self> {
        Some(Self {
            function: self.function.clone(),
            arguments: self.arguments.iter().map(&map).collect::<Option<_>>()?,
            filter: match &self.filter {
                Some(filter) => Some(map(filter)?),
                None => None,
            },
            name: self.name.clone(),
        })
    }
}

/// The small integer behind the 64-bit integer or float `argument`.
fn small_integer(
    argument: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Option<Arc<dyn PhysicalExpr>> {
    use DataType::{Int8, Int16, Int32, UInt8, UInt16, UInt32};
    let inner = argument.downcast_ref::<CastExpr>()?.expr();
    matches!(
        inner.data_type(schema).ok()?,
        Int8 | Int16 | Int32 | UInt8 | UInt16 | UInt32
    )
    .then(|| inner.clone())
}

/// What to compute of the rows of each key, so that its results are the
/// states of `aggregate`, one for one, but for their type ([`state`]).
/// `checked`: also a sum that fails when the rows of a key do not fit it.
fn early(
    aggregate: &AggregateFunctionExpr,
    filter: Option<&Arc<dyn PhysicalExpr>>,
    schema: &Schema,
    checked: bool,
) -> Option<Vec<Early>> {
    if aggregate.is_distinct() || aggregate.ignore_nulls() || !aggregate.order_bys().is_empty() {
        return None;
    }
    let arguments = aggregate.expressions();
    let one = |function: Arc<AggregateUDF>, arguments: Vec<Arc<dyn PhysicalExpr>>| Early {
        function,
        name: format!("early {}", aggregate.name()),
        arguments,
        filter: filter.cloned(),
    };
    let udf = aggregate.fun().inner();
    let [argument] = &arguments[..] else {
        return (udf.is::<Count>()).then(|| vec![one(count_udaf(), arguments)]);
    };
    // Sums that do not leave 64 bits need no check.
    let integers = small_integer(argument, schema);
    Some(if udf.is::<Avg>() {
        let sum = match integers {
            // Exact, and what the radix aggregate takes.
            Some(integer) if argument.data_type(schema).ok()? == DataType::Float64 => {
                Arc::new(CastExpr::new(integer, DataType::Int64, None)) as _
            }
            _ => argument.clone(),
        };
        vec![one(count_udaf(), arguments), one(sum_udaf(), vec![sum])]
    } else if is_sum(udf) {
        if udf.is::<CheckedSum>() && integers.is_none() {
            return checked.then(|| vec![one(Arc::new(aggregate.fun().clone()), arguments)]);
        }
        vec![one(sum_udaf(), arguments)]
    } else if udf.is::<Count>() || udf.is::<Min>() || udf.is::<Max>() {
        vec![one(Arc::new(aggregate.fun().clone()), arguments)]
    } else {
        return None;
    })
}

/// The state `to` of an aggregate from what [`early`] found for it, `result`.
fn state(
    result: Arc<dyn PhysicalExpr>,
    from: &DataType,
    to: &DataType,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    use DataType::{Decimal128, Float64, Int64, UInt64};
    let cast = |e| Arc::new(CastExpr::new(e, to.clone(), None)) as Arc<dyn PhysicalExpr>;
    Ok(Some(match (from, to) {
        _ if from == to => result,
        // The rows of an average, which has NULL for none.
        (Int64, UInt64) => {
            let none = Arc::new(Literal::new(ScalarValue::Int64(Some(0))));
            let some = Arc::new(BinaryExpr::new(result.clone(), Operator::NotEq, none));
            case(None, vec![(some, cast(result))], None)?
        }
        // The sum of small integers that is averaged.
        (Int64, Float64) => cast(result),
        // The state of a checked sum.
        (Int64 | UInt64, Decimal128(38, 0)) => cast(result),
        (Decimal128(p, s), Decimal128(q, t)) if p <= q && s == t => cast(result),
        _ => return Ok(None),
    }))
}

/// Whether `expr` never fails, also not on rows the query does not ask about.
fn safe(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    filter_order::safe(expr, schema) || digits(expr, schema).is_some_and(|n| n <= DIGITS)
}

/// Decimal digits that 128 bits hold.
const DIGITS: i32 = 38;

/// The most digits of the decimal `expr`, when computing it never fails.
fn digits(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Option<i32> {
    let DataType::Decimal128(precision, _) = expr.data_type(schema).ok()? else {
        return None;
    };
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        // `1 - discount` has a 1 of 20 digits.
        return Some(match literal.value() {
            ScalarValue::Decimal128(Some(v), _, _) => v
                .unsigned_abs()
                .checked_ilog10()
                .map_or(1, |n| n as i32 + 1),
            _ => 0,
        });
    }
    if expr.is::<Column>() {
        return Some(precision.into());
    }
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let side = |e: &Arc<dyn PhysicalExpr>| match e.data_type(schema) {
        Ok(DataType::Decimal128(_, scale)) => Some((digits(e, schema)?, i32::from(scale))),
        _ => None,
    };
    let ((p, s), (q, t)) = (side(binary.left())?, side(binary.right())?);
    let result = match binary.op() {
        Operator::Plus | Operator::Minus => s.max(t) + (p - s).max(q - t) + 1,
        Operator::Multiply => p + q,
        _ => return None,
    };
    (result <= DIGITS).then_some(result)
}

// --- Where it is added up ----------------------------------------------------

/// The column `index` of a plan, and an estimate of its different values.
#[derive(Clone, Copy)]
struct Key {
    index: usize,
    values: Option<f64>,
}

struct Rule {
    mode: AggregateMode,
    min_rows: f64,
    /// Rows that reach the aggregate.
    reaching: f64,
}

impl Rule {
    /// `plan` with its rows added up below the joins it is made of. Its
    /// columns are the `keep`, then the `early`.
    fn lower(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        keep: &[Key],
        early: &[Early],
        depth: usize,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if depth > MAX_DEPTH || plan.fetch().is_some() {
            return Ok(None);
        }
        if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
            return self.below_projection(projection, keep, early, depth);
        }
        match plan.downcast_ref::<HashJoinExec>() {
            Some(join) => self.below_join(join, keep, early, depth),
            None => Ok(None),
        }
    }

    fn below_projection(
        &self,
        projection: &ProjectionExec,
        keep: &[Key],
        early: &[Early],
        depth: usize,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let exprs = projection.expr();
        let sources: Option<Vec<usize>> = (keep.iter())
            .map(|k| Some(exprs[k.index].expr.downcast_ref::<Column>()?.index()))
            .collect();
        let Some(sources) = sources else {
            return Ok(None);
        };
        let Some(early) = (early.iter())
            .map(|e| e.over(|e| through(e, exprs).ok()))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let below =
            distinct((keep.iter().zip(&sources)).map(|(key, &index)| Key { index, ..*key }));
        let Some(input) = self.lower(projection.input(), &below, &early, depth + 1)? else {
            return Ok(None);
        };
        let at = |source: usize| {
            (below.iter().position(|k| k.index == source)).expect("every source is kept")
        };
        let schema = input.schema();
        let kept = (keep.iter().zip(&sources)).map(|(key, &source)| ProjectionExpr {
            expr: column(&schema, at(source)),
            alias: exprs[key.index].alias.clone(),
        });
        let states = (below.len()..schema.fields().len()).map(|c| ProjectionExpr {
            expr: column(&schema, c),
            alias: schema.field(c).name().clone(),
        });
        let exprs: Vec<ProjectionExpr> = kept.chain(states).collect();
        Ok(Some(Arc::new(ProjectionExec::try_new(exprs, input)?)))
    }

    fn below_join(
        &self,
        join: &HashJoinExec,
        keep: &[Key],
        early: &[Early],
        depth: usize,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if *join.join_type() != JoinType::Inner || join.filter().is_some() || join.null_aware {
            return Ok(None);
        }
        let origins = join_origins(join);
        let read: BTreeSet<usize> = (early.iter())
            .flat_map(Early::expressions)
            .flat_map(|e| collect_columns(e).into_iter().map(|c| c.index()))
            .collect();
        let of_left = |c: &usize| matches!(origins[*c], Origin::Left(_));
        let (left, right) = (join.left(), join.right());
        // Counting reads no column: count the rows of the larger input.
        let large_left = match read.first() {
            Some(first) => of_left(first),
            None => estimate::rows(left) > estimate::rows(right),
        };
        if !read.iter().all(|c| of_left(c) == large_left) {
            return Ok(None);
        }
        let (large, other) = if large_left {
            (left, right)
        } else {
            (right, left)
        };
        let on: Vec<_> = (join.on().iter())
            .map(|(l, r)| if large_left { (l, r) } else { (r, l) })
            .collect();
        let inner = |c: usize| match origins[c] {
            Origin::Left(i) | Origin::Right(i) => i,
            Origin::Mark => unreachable!("an inner join has no mark"),
        };

        // The large input's keys: those above, and what this join compares.
        // It has no more values than the table it is the key of.
        let values = estimate::rows(other).map(|rows| {
            let kept = estimate::kept_fraction(other).filter(|&kept| kept > 0.0);
            rows / kept.unwrap_or(1.0)
        });
        let mut keys: Vec<Key> = (keep.iter())
            .filter(|k| of_left(&k.index) == large_left)
            .map(|k| Key {
                index: inner(k.index),
                ..*k
            })
            .collect();
        for (key, _) in &on {
            let Some(key) = key.downcast_ref::<Column>() else {
                return Ok(None);
            };
            keys.push(Key {
                index: key.index(),
                values: values.filter(|_| on.len() == 1),
            });
        }
        let keys = distinct(keys.into_iter());
        let map: Vec<usize> = (0..origins.len())
            .map(|c| match of_left(&c) == large_left {
                true => inner(c),
                false => usize::MAX,
            })
            .collect();
        let schema = large.schema();
        let Some(early) = (early.iter())
            .map(|e| e.over(|e| remap(e, &map, &schema)))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let grouped = match self.lower(large, &keys, &early, depth + 1)? {
            Some(plan) => plan,
            None => match self.group(large, &keys, &early)? {
                Some(plan) => plan,
                None => return Ok(None),
            },
        };

        // The other input's columns.
        let mut needed: BTreeSet<usize> = (keep.iter())
            .filter(|k| of_left(&k.index) != large_left)
            .map(|k| inner(k.index))
            .collect();
        for (_, key) in &on {
            needed.extend(collect_columns(key).iter().map(Column::index));
        }
        let needed: Vec<usize> = needed.into_iter().collect();
        let width = other.schema().fields().len();
        let other = prune(other, &needed, 0)?;
        let of_other = places(width, &needed);
        let of_large =
            |index: usize| (keys.iter().position(|k| k.index == index)).expect("every key is kept");

        let mut pairs = vec![];
        for (large, key) in &on {
            let large = large.downcast_ref::<Column>().expect("checked above");
            let large = column(&grouped.schema(), of_large(large.index()));
            let Some(key) = remap(key, &of_other, &other.schema()) else {
                return Ok(None);
            };
            pairs.push(if large_left {
                (large, key)
            } else {
                (key, large)
            });
        }
        let (large_width, other_width) = (
            grouped.schema().fields().len(),
            other.schema().fields().len(),
        );
        let (large_base, other_base) = match large_left {
            true => (0, large_width),
            false => (other_width, 0),
        };
        let output = (keep.iter())
            .map(|k| match of_left(&k.index) == large_left {
                true => large_base + of_large(inner(k.index)),
                false => other_base + of_other[inner(k.index)],
            })
            .chain((keys.len()..large_width).map(|state| large_base + state))
            .collect();
        let (left, right) = match large_left {
            true => (grouped, other),
            false => (other, grouped),
        };
        Ok(Some(Arc::new(HashJoinExec::try_new(
            left,
            right,
            pairs,
            None,
            &JoinType::Inner,
            Some(output),
            *join.partition_mode(),
            join.null_equality(),
            false,
        )?)))
    }

    /// `early` of the rows of `plan` with equal `keys`, when it is worth it.
    fn group(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        keys: &[Key],
        early: &[Early],
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let schema = plan.schema();
        let Some(rows) = estimate::rows(plan) else {
            return Ok(None);
        };
        let plain = |k: &Key| {
            let data_type = schema.field(k.index).data_type();
            data_type.is_integer() || *data_type == DataType::Date32
        };
        if rows < self.min_rows
            || self.reaching < rows * REACHING
            || keys.len() > MAX_KEYS
            || !keys.iter().all(plain)
            || !(early.iter().flat_map(Early::expressions)).all(|e| safe(e, &schema))
        {
            return Ok(None);
        }
        let values = |key: &Key| {
            let range = estimate::key_range(plan, key.index);
            match (key.values, range) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        };
        let groups: Option<f64> = keys.iter().map(values).product();
        if groups.is_none_or(|groups| groups * ROWS_PER_KEY > rows) {
            return Ok(None);
        }
        let keys = (keys.iter())
            .map(|k| {
                let name = schema.field(k.index).name().clone();
                (column(&schema, k.index), name)
            })
            .collect();
        grouped(self.mode, keys, early, plan).map(Some)
    }
}

/// `early` of the rows of `input` with equal `keys`; the last phase is `mode`.
fn grouped(
    mode: AggregateMode,
    keys: Vec<(Arc<dyn PhysicalExpr>, String)>,
    early: &[Early],
    input: &Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let aggregates = (early.iter())
        .map(|e| {
            AggregateExprBuilder::new(e.function.clone(), e.arguments.clone())
                .schema(schema.clone())
                .alias(&e.name)
                .build()
                .map(Arc::new)
        })
        .collect::<Result<Vec<_>>>()?;
    let filters: Vec<_> = early.iter().map(|e| e.filter.clone()).collect();
    let group = PhysicalGroupBy::new_single(keys);
    let partial = AggregateExec::try_new(
        AggregateMode::Partial,
        group.clone(),
        aggregates.clone(),
        filters.clone(),
        input.clone(),
        schema.clone(),
    )?;
    Ok(Arc::new(AggregateExec::try_new(
        mode,
        group.as_final(),
        aggregates,
        filters,
        Arc::new(partial),
        schema,
    )?))
}

/// `keys` without repeating a column, in the order of the columns.
fn distinct(keys: impl Iterator<Item = Key>) -> Vec<Key> {
    let mut found: BTreeMap<usize, Option<f64>> = BTreeMap::new();
    for key in keys {
        let values = found.entry(key.index).or_insert(key.values);
        *values = match (*values, key.values) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
    (found.into_iter())
        .map(|(index, values)| Key { index, values })
        .collect()
}

// --- The rewrite -------------------------------------------------------------

/// The final and the partial phase of a GROUP BY.
fn two_phases(plan: &Arc<dyn ExecutionPlan>) -> Option<(&AggregateExec, &AggregateExec)> {
    let last = plan.downcast_ref::<AggregateExec>()?;
    let first = last.input().downcast_ref::<AggregateExec>()?;
    let plain = |a: &AggregateExec| {
        a.group_expr().is_single()
            && !a.group_expr().expr().is_empty()
            && a.limit_options().is_none()
    };
    (matches!(
        last.mode(),
        AggregateMode::Final | AggregateMode::FinalPartitioned
    ) && *first.mode() == AggregateMode::Partial
        && plain(last)
        && plain(first))
    .then_some((last, first))
}

/// An estimate of the different rows of the `columns` of a table, from how
/// many pairs of sampled ones are equal: as if all were equally frequent, so
/// too few when some are not.
fn different(table: &Arc<dyn ExecutionPlan>, columns: &[usize]) -> Option<f64> {
    let (batches, scale) = estimate::sample(&prune(table, columns, 0).ok()?, 0)?;
    let (mut seen, mut rows, mut equal) = (HashMap::<u64, u32>::new(), 0.0, 0.0);
    for batch in batches.iter().filter(|b| b.num_rows() > 0) {
        for hash in hashes(batch).ok()? {
            let before = seen.entry(hash).or_default();
            equal += f64::from(*before);
            *before += 1;
            rows += 1.0;
        }
    }
    let all: f64 = rows * scale;
    Some(all.min(rows * (rows - 1.0) / 2.0 / equal))
}

/// Whether samples of the tables show that `keys` make up to `most` groups of
/// `input`. False when they do not tell.
///
/// Estimated for the keys of each table as if those of others were in every
/// combination with them, and from how many blocks of rows a value is seen in
/// (Chao's estimate from incidences): rows of a block may belong together, and
/// a few values may have most rows.
pub(super) fn few_groups(
    input: &Arc<dyn ExecutionPlan>,
    keys: &[Arc<dyn PhysicalExpr>],
    most: f64,
) -> bool {
    up_to(input, keys, most) == Some(true)
}

/// As [`few_groups`], but `None` when the samples do not tell.
pub(super) fn up_to(
    input: &Arc<dyn ExecutionPlan>,
    keys: &[Arc<dyn PhysicalExpr>],
    most: f64,
) -> Option<bool> {
    let mut tables = Tables::default();
    let sources = tables.trace(input, 0);
    let mut of_table: BTreeMap<usize, Vec<Arc<dyn PhysicalExpr>>> = BTreeMap::new();
    for key in keys {
        let mut table = None;
        let mut places = vec![usize::MAX; sources.len()];
        for column in dictionary::columns(key) {
            let source = sources[column].filter(|s| *table.get_or_insert(s.0) == s.0);
            let (of, source) = source?;
            places[column] = source;
            table = Some(of);
        }
        let Some(table) = table else { continue };
        let schema = tables.scans[table].schema();
        let key = remap(key, &places, &schema).filter(dictionary::deterministic)?;
        of_table.entry(table).or_default().push(key);
    }
    let mut groups = 1.0;
    for (table, keys) in of_table {
        groups *= combinations(&tables.scans[table], &keys, most / groups)?;
        if groups > most {
            return Some(false);
        }
    }
    Some(true)
}

/// An estimate of how many values `keys` have together in a `table`. Beyond
/// `most` it may be too low.
fn combinations(
    table: &Arc<dyn ExecutionPlan>,
    keys: &[Arc<dyn PhysicalExpr>],
    most: f64,
) -> Option<f64> {
    let read: BTreeSet<usize> = keys.iter().flat_map(dictionary::columns).collect();
    let read: Vec<usize> = read.into_iter().collect();
    let scan = prune(table, &read, 0).ok()?;
    let map = places(table.schema().fields().len(), &read);
    let keys = (keys.iter())
        .map(|key| remap(key, &map, &scan.schema()))
        .collect::<Option<Vec<_>>>()?;
    let (blocks, scale) = estimate::sample(&scan, 0)?;
    // In how many blocks each is, and in which last.
    let rows = blocks.iter().map(|b| b.num_rows().min(BLOCK_ROWS)).sum();
    let mut seen = HashMap::<u64, (u32, usize), BuildHasherDefault<HashedHasher>>::default();
    seen.reserve(rows);
    let mut count = 0_usize;
    for block in blocks.iter().filter(|b| b.num_rows() > 0) {
        let some = if scale <= 1.0 { usize::MAX } else { BLOCK_ROWS };
        let block = block.slice(0, block.num_rows().min(some));
        count += 1;
        let values = (keys.iter())
            .map(|key| key.evaluate(&block)?.into_array(block.num_rows()))
            .collect::<Result<Vec<_>>>()
            .ok()?;
        let mut hashes = vec![0; block.num_rows()];
        create_hashes(
            &values,
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hashes,
        )
        .ok()?;
        for hash in hashes {
            let (blocks, last) = seen.entry(hash).or_default();
            if *last != count {
                (*blocks, *last) = (*blocks + 1, count);
            }
        }
        // The estimate is not below what was seen.
        if seen.len() as f64 > most {
            return Some(seen.len() as f64);
        }
    }
    let found = seen.len() as f64;
    if scale <= 1.0 {
        return Some(found);
    }
    if count < FEWEST_BLOCKS {
        return None;
    }
    let in_blocks = |n: u32| seen.values().filter(|(blocks, _)| *blocks == n).count() as f64;
    let (once, twice) = (in_blocks(1), in_blocks(2));
    let unseen = if twice > 0.0 {
        once * once / (2.0 * twice)
    } else {
        once * (once - 1.0).max(0.0) / 2.0
    };
    Some(found + unseen * (count - 1) as f64 / count as f64)
}

fn hashes(batch: &RecordBatch) -> Result<Vec<u64>> {
    let mut hashes = vec![0; batch.num_rows()];
    let state = REPARTITION_RANDOM_STATE.random_state();
    create_hashes(batch.columns(), state, &mut hashes)?;
    Ok(hashes)
}

/// The most groups the `keys` of `input` make with those of one table, if
/// they are `many` or more.
fn groups(input: &Arc<dyn ExecutionPlan>, keys: &[usize], many: f64) -> Option<f64> {
    let mut tables = Tables::default();
    let sources = tables.trace(input, 0);
    let mut columns: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (table, column) in keys.iter().filter_map(|&k| sources[k]) {
        columns.entry(table).or_default().insert(column);
    }
    (columns.into_iter())
        .filter_map(|(table, columns)| {
            let scan = &tables.scans[table];
            let columns: Vec<usize> = columns.into_iter().collect();
            estimate::rows(scan).filter(|&rows| rows >= many)?;
            different(scan, &columns).filter(|&groups| groups >= many)
        })
        .max_by(f64::total_cmp)
}

/// The columns `first` groups by, when some are strings: integers are cheap
/// to group by where they are.
fn wide_keys(first: &AggregateExec) -> Option<Vec<usize>> {
    let schema = first.input().schema();
    let wide = |key: &usize| schema.field(*key).data_type().primitive_width().is_none();
    (first.group_expr().expr().iter())
        .map(|(e, _)| Some(e.downcast_ref::<Column>()?.index()))
        .collect::<Option<Vec<usize>>>()
        .filter(|keys| keys.iter().any(wide))
}

fn rewrite(plan: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some((last, first)) = two_phases(plan) else {
        return Ok(None);
    };
    let input = first.input();
    let schema = input.schema();
    let Some(keys) = wide_keys(first) else {
        return Ok(None);
    };
    let mut early_ones = vec![];
    for (aggregate, filter) in first.aggr_expr().iter().zip(first.filter_expr()) {
        let Some(early) = early(aggregate, filter.as_ref(), &schema, false) else {
            return Ok(None);
        };
        early_ones.extend(early);
    }
    let Some(reaching) = estimate::rows(input).filter(|&rows| rows >= min_rows as f64) else {
        return Ok(None);
    };
    let rule = Rule {
        mode: *last.mode(),
        min_rows: min_rows as f64,
        reaching,
    };
    let kept = distinct(keys.iter().map(|&index| Key {
        index,
        values: None,
    }));
    let Some(joined) = rule.lower(input, &kept, &early_ones, 0)? else {
        return Ok(None);
    };
    // Last, as it reads the tables.
    if groups(input, &keys, MANY_GROUPS.min(min_rows / 32) as f64).is_none() {
        return Ok(None);
    }

    // What the partial phase had, from the new join.
    let states = first.schema();
    let found = joined.schema();
    if states.fields().len() != keys.len() + early_ones.len() {
        return Ok(None);
    }
    let mut exprs = vec![];
    for (at, field) in states.fields().iter().enumerate() {
        let from = match keys.get(at) {
            Some(key) => (kept.iter().position(|k| k.index == *key)).expect("every key is kept"),
            None => kept.len() + at - keys.len(),
        };
        let have = found.field(from).data_type();
        let Some(expr) = state(column(&found, from), have, field.data_type())? else {
            return Ok(None);
        };
        exprs.push(ProjectionExpr {
            expr,
            alias: field.name().clone(),
        });
    }
    let partial = ProjectionExec::try_new(exprs, joined)?;
    let new = with_children(plan.clone(), vec![Arc::new(partial)])?;
    Ok((new.schema() == plan.schema()).then_some(new))
}

// --- What is not rewritten ----------------------------------------------------

/// Joined rows for each group and partition from which an aggregate finds the
/// groups in whichever partition their rows are.
const ROWS_PER_GROUP: f64 = 8.0;

/// `plan`, an aggregate, with the collected join below it that finds its many
/// groups partitioned instead: the rows of a group are then in one partition,
/// whose aggregate leaves few rows to exchange and merge.
pub(super) fn partition_groups(
    plan: &Arc<dyn ExecutionPlan>,
    min_rows: u64,
    partitions: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some((last, first)) = two_phases(plan) else {
        return Ok(None);
    };
    let input = first.input();
    let (Some(keys), Some(rows)) = (wide_keys(first), estimate::rows(input)) else {
        return Ok(None);
    };
    if rows < min_rows as f64 {
        return Ok(None);
    }
    let Some(join) = partitioned(input, &keys, rows, 0)? else {
        return Ok(None);
    };
    let many = groups(input, &keys, MANY_GROUPS as f64);
    if many.is_none_or(|groups| groups * partitions as f64 * ROWS_PER_GROUP < rows) {
        return Ok(None);
    }
    let over = |plan: &Arc<dyn ExecutionPlan>, input| with_children(plan.clone(), vec![input]);
    over(plan, over(last.input(), join)?).map(Some)
}

/// `plan` with the join partitioned whose build has the most of the `keys`,
/// when most rows of its other input are among the `rows` of the aggregate.
fn partitioned(
    plan: &Arc<dyn ExecutionPlan>,
    keys: &[usize],
    rows: f64,
    depth: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if depth > MAX_DEPTH || plan.fetch().is_some() {
        return Ok(None);
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let keys: Vec<usize> = (keys.iter())
            .filter_map(|&k| Some(projection.expr()[k].expr.downcast_ref::<Column>()?.index()))
            .collect();
        return partitioned(projection.input(), &keys, rows, depth + 1)?
            .map(|input| with_children(plan.clone(), vec![input]))
            .transpose();
    }
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    if *join.join_type() != JoinType::Inner || *join.partition_mode() != PartitionMode::CollectLeft
    {
        return Ok(None);
    }
    let origins = join_origins(join);
    let probe: Vec<usize> = (keys.iter())
        .filter_map(|&k| match origins[k] {
            Origin::Right(i) => Some(i),
            _ => None,
        })
        .collect();
    let Some(build) = estimate::rows(join.left()) else {
        return Ok(None);
    };
    // A small build adds nothing to the groups its probe has.
    if build < MANY_GROUPS as f64 {
        return partitioned(join.right(), &probe, rows, depth + 1)?
            .map(|probe| with_children(plan.clone(), vec![join.left().clone(), probe]))
            .transpose();
    }
    if probe.len() == keys.len()
        || estimate::rows(join.right()).is_none_or(|probe| rows < probe * REACHING)
    {
        return Ok(None);
    }
    let join = join
        .builder()
        .with_partition_mode(PartitionMode::Partitioned);
    Ok(Some(Arc::new(join.build()?)))
}
