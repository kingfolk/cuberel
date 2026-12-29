//! Group by the key alone and look up what it determines after the limit
//! (`docs/experiments/roadmap-2026-12.md`, Q10).
//!
//! SQL makes a query group by every column it shows. TPC-H Q10 groups 1.1M
//! rows by a customer's key, name, address, phone, balance, nation and
//! comment, then shows 20 customers: every join below carries the strings and
//! both aggregation phases hash and compare them. The key alone makes the
//! same groups when it determines the other columns, so this rule turns
//!
//! ```text
//! TopK(Aggregate(X) GROUP BY key, columns...)
//! ```
//!
//! into
//!
//! ```text
//! TopK(Customer ⋈ TopK(Aggregate(X without columns) GROUP BY key))
//! ```
//!
//! A column is determined when it comes from a table, read through inner
//! joins, whose rows one key identifies, and the group's key equals that
//! table's key, or the table is joined on a column already determined (the
//! customer's nation). The table's key is proven unique and free of NULLs
//! from its immutable snapshot ([`lineage::unique`]). Every group then has
//! exactly one row in each such table, the one its columns came from.
//!
//! The rule runs before DataFusion's join selection, which places the new
//! joins like any other.
use super::{
    estimate,
    lineage::{self, Origin, join_origins},
    shared::remap,
};
use ::datafusion::{
    common::{
        JoinSide, JoinType, NullEquality, Result,
        config::ConfigOptions,
        tree_node::{Transformed, TreeNode},
    },
    datasource::source::DataSourceExec,
    execution::SessionStateBuilder,
    physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr, aggregate::AggregateExprBuilder,
        expressions::Column, projection::ProjectionExpr, utils::collect_columns,
    },
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan,
        aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
        coalesce_partitions::CoalescePartitionsExec,
        filter::{FilterExec, FilterExecBuilder},
        joins::{
            HashJoinExec, HashJoinExecBuilder, PartitionMode,
            utils::{ColumnIndex, JoinFilter},
        },
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::sort::SortExec,
    },
};
use arrow_schema::{DataType, Schema};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const MAX_DEPTH: usize = 64;
/// Largest limit: the rows looked up are collected into one join build.
const MAX_FETCH: usize = 4096;
/// Bytes a string column costs per row of the joins and the aggregate: a view
/// and the data it is hashed and compared by.
const STRING_WIDTH: usize = 32;
/// How many times the bytes read to look the columns up must be saved.
const GAIN: f64 = 4.0;

#[derive(Debug)]
struct LateColumns {
    min_rows: u64,
}

/// Run [`LateColumns`] right before DataFusion's join selection. A caller
/// that removed join selection keeps its plans as they are.
pub(super) fn install(mut builder: SessionStateBuilder, min_rows: u64) -> SessionStateBuilder {
    let mut rules = builder
        .physical_optimizers()
        .take()
        .unwrap_or_default()
        .rules;
    if let Some(at) = rules.iter().position(|r| r.name() == "join_selection") {
        rules.insert(at, Arc::new(LateColumns { min_rows }));
    }
    builder.with_physical_optimizer_rules(rules)
}

impl PhysicalOptimizerRule for LateColumns {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let _span = super::profile::planning_span("late_columns");
        plan.transform_down(|plan| {
            Ok(match rewrite(&plan, self.min_rows)? {
                Some(new) => Transformed::yes(new),
                None => Transformed::no(plan),
            })
        })
        .map(|t| t.data)
    }
    fn name(&self) -> &str {
        "cuberel_late_columns"
    }
    fn schema_check(&self) -> bool {
        true
    }
}

// --- Where columns come from -------------------------------------------------

/// A column of a table.
pub(super) type Source = (usize, usize);

/// The scans inner joins read, and the columns those joins equate.
#[derive(Default)]
pub(super) struct Tables {
    pub(super) scans: Vec<Arc<dyn ExecutionPlan>>,
    equal: Vec<(Source, Source)>,
}

impl Tables {
    /// The table column behind each output column of `plan`.
    pub(super) fn trace(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        depth: usize,
    ) -> Vec<Option<Source>> {
        let unknown = || vec![None; plan.schema().fields().len()];
        if depth > MAX_DEPTH || plan.fetch().is_some() {
            return unknown();
        }
        if plan.is::<DataSourceExec>() {
            self.scans.push(plan.clone());
            let table = self.scans.len() - 1;
            return (0..plan.schema().fields().len())
                .map(|c| Some((table, c)))
                .collect();
        }
        if plan.is::<CoalescePartitionsExec>() || plan.is::<RepartitionExec>() {
            return self.trace(plan.children()[0], depth + 1);
        }
        if let Some(filter) = plan.downcast_ref::<FilterExec>() {
            let input = self.trace(filter.input(), depth + 1);
            return match filter.projection() {
                Some(p) => p.iter().map(|&c| input[c]).collect(),
                None => input,
            };
        }
        if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
            let input = self.trace(projection.input(), depth + 1);
            return (projection.expr().iter())
                .map(|e| input[e.expr.downcast_ref::<Column>()?.index()])
                .collect();
        }
        let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
            return unknown();
        };
        // An outer join makes rows its other input does not have.
        let (left, right) = match join.join_type() {
            JoinType::Inner => (
                self.trace(join.left(), depth + 1),
                self.trace(join.right(), depth + 1),
            ),
            JoinType::LeftSemi | JoinType::LeftAnti => (self.trace(join.left(), depth + 1), vec![]),
            JoinType::RightSemi | JoinType::RightAnti => {
                (vec![], self.trace(join.right(), depth + 1))
            }
            _ => return unknown(),
        };
        if *join.join_type() == JoinType::Inner {
            for (l, r) in join.on() {
                if let (Some(l), Some(r)) = (l.downcast_ref::<Column>(), r.downcast_ref::<Column>())
                    && let (Some(l), Some(r)) = (left[l.index()], right[r.index()])
                {
                    self.equal.push((l, r));
                }
            }
        }
        join_origins(join)
            .into_iter()
            .map(|o| match o {
                Origin::Left(i) => left[i],
                Origin::Right(i) => right[i],
                Origin::Mark => None,
            })
            .collect()
    }

    /// `column` and every column the joins make equal to it.
    fn class(&self, column: Source) -> BTreeSet<Source> {
        let mut class = BTreeSet::from([column]);
        loop {
            let size = class.len();
            for &(a, b) in &self.equal {
                if class.contains(&a) || class.contains(&b) {
                    class.extend([a, b]);
                }
            }
            if class.len() == size {
                return class;
            }
        }
    }

    fn data_type(&self, (table, column): Source) -> DataType {
        self.scans[table].schema().field(column).data_type().clone()
    }

    /// Whether each of the table's rows has its own value in `column`.
    fn identifies(&self, (table, column): Source) -> bool {
        let scan = &self.scans[table];
        self.data_type((table, column)).is_integer()
            && super::dictionary::snapshot_arrays(scan, column)
                .is_some_and(|arrays| arrays.iter().all(|a| a.null_count() == 0))
            && lineage::unique(scan, &[column], 0)
    }

    /// The tables with one row per value of `root`, each after the table the
    /// column it is found by comes from.
    fn determined(&self, root: Source) -> Vec<Lookup> {
        let mut found: Vec<Lookup> = vec![];
        let mut open: Vec<Option<Source>> = vec![None];
        while let Some(by) = open.pop() {
            for key in self.class(by.unwrap_or(root)) {
                if found.iter().any(|l| l.key.0 == key.0)
                    || self.data_type(key) != self.data_type(by.unwrap_or(root))
                    || !self.identifies(key)
                {
                    continue;
                }
                found.push(Lookup { key, by });
                let joined: BTreeSet<Source> = (self.equal.iter())
                    .flat_map(|&(a, b)| [a, b])
                    .filter(|c| c.0 == key.0)
                    .collect();
                open.extend(joined.into_iter().map(Some));
            }
        }
        found
    }
}

/// A table whose one row for a group is found by its `key`, which equals
/// `by`, a column of an earlier table, or the group's key (`None`).
#[derive(Clone, Copy, Debug)]
struct Lookup {
    key: Source,
    by: Option<Source>,
}

// --- Dropping columns --------------------------------------------------------

/// A column of `schema`.
pub(super) fn column(schema: &Schema, index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(schema.field(index).name(), index))
}

/// For each of `width` columns, its place in `kept`; the rest are past every
/// schema, so that [`remap`] refuses them.
pub(super) fn places(width: usize, kept: &[usize]) -> Vec<usize> {
    let mut places = vec![usize::MAX; width];
    for (to, &from) in kept.iter().enumerate() {
        places[from] = to;
    }
    places
}

/// `plan` with only its columns `keep`, in that order, reading as few columns
/// below as that needs.
pub(super) fn prune(
    plan: &Arc<dyn ExecutionPlan>,
    keep: &[usize],
    depth: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = plan.schema();
    if keep.iter().copied().eq(0..schema.fields().len()) {
        return Ok(plan.clone());
    }
    if depth <= MAX_DEPTH
        && plan.fetch().is_none()
        && let Some(pruned) = prune_inputs(plan, keep, depth)?
    {
        return Ok(pruned);
    }
    let projection = ProjectionExec::try_new(
        keep.iter().map(|&c| ProjectionExpr {
            expr: column(&schema, c),
            alias: schema.field(c).name().clone(),
        }),
        plan.clone(),
    )?;
    Ok(match plan.try_swapping_with_projection(&projection)? {
        Some(scan) if plan.is::<DataSourceExec>() => scan,
        _ => Arc::new(projection),
    })
}

fn prune_inputs(
    plan: &Arc<dyn ExecutionPlan>,
    keep: &[usize],
    depth: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let read = |expr: &Arc<dyn PhysicalExpr>| collect_columns(expr).into_iter().map(|c| c.index());
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let exprs: Vec<_> = keep.iter().map(|&c| &projection.expr()[c]).collect();
        let needed: BTreeSet<usize> = exprs.iter().flat_map(|e| read(&e.expr)).collect();
        let needed: Vec<usize> = needed.into_iter().collect();
        let width = projection.input().schema().fields().len();
        let input = prune(projection.input(), &needed, depth + 1)?;
        let map = places(width, &needed);
        let Some(exprs) = exprs
            .iter()
            .map(|e| {
                Some(ProjectionExpr {
                    expr: remap(&e.expr, &map, &input.schema())?,
                    alias: e.alias.clone(),
                })
            })
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        return Ok(Some(Arc::new(ProjectionExec::try_new(exprs, input)?)));
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let output: Vec<usize> = match filter.projection() {
            Some(p) => keep.iter().map(|&c| p[c]).collect(),
            None => keep.to_vec(),
        };
        let needed: BTreeSet<usize> = (output.iter().copied())
            .chain(read(filter.predicate()))
            .collect();
        let needed: Vec<usize> = needed.into_iter().collect();
        let width = filter.input().schema().fields().len();
        let input = prune(filter.input(), &needed, depth + 1)?;
        let map = places(width, &needed);
        let Some(predicate) = remap(filter.predicate(), &map, &input.schema()) else {
            return Ok(None);
        };
        let output = output.iter().map(|&c| map[c]).collect();
        let filter = FilterExecBuilder::new(predicate, input)
            .with_default_selectivity(filter.default_selectivity())
            .with_batch_size(filter.batch_size())
            .apply_projection(Some(output))?
            .build()?;
        return Ok(Some(Arc::new(filter)));
    }
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    let origins = join_origins(join);
    let (mut left, mut right) = (BTreeSet::new(), BTreeSet::new());
    for &c in keep {
        match origins[c] {
            Origin::Left(i) => left.insert(i),
            Origin::Right(i) => right.insert(i),
            Origin::Mark => return Ok(None),
        };
    }
    for (l, r) in join.on() {
        left.extend(read(l));
        right.extend(read(r));
    }
    for c in join.filter().iter().flat_map(|f| f.column_indices()) {
        match c.side {
            JoinSide::Left => left.insert(c.index),
            JoinSide::Right => right.insert(c.index),
            JoinSide::None => return Ok(None),
        };
    }
    let side = |input: &Arc<dyn ExecutionPlan>, needed: BTreeSet<usize>| {
        let needed: Vec<usize> = needed.into_iter().collect();
        let map = places(input.schema().fields().len(), &needed);
        prune(input, &needed, depth + 1).map(|pruned| (pruned, map))
    };
    let (l, left) = side(join.left(), left)?;
    let (r, right) = side(join.right(), right)?;
    let Some(on) = (join.on().iter())
        .map(|(a, b)| {
            Some((
                remap(a, &left, &l.schema())?,
                remap(b, &right, &r.schema())?,
            ))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let filter = join.filter().map(|f| {
        let indices = f.column_indices().iter().map(|c| ColumnIndex {
            index: match c.side {
                JoinSide::Left => left[c.index],
                _ => right[c.index],
            },
            side: c.side,
        });
        JoinFilter::new(
            f.expression().clone(),
            indices.collect(),
            f.schema().clone(),
        )
    });
    let lefts = match join.join_type() {
        JoinType::RightSemi | JoinType::RightAnti => 0,
        _ => l.schema().fields().len(),
    };
    let output = keep
        .iter()
        .map(|&c| match origins[c] {
            Origin::Left(i) => left[i],
            Origin::Right(i) => lefts + right[i],
            Origin::Mark => unreachable!("refused above"),
        })
        .collect();
    let joined = HashJoinExecBuilder::new(l, r, on, *join.join_type())
        .with_filter(filter)
        .with_projection(Some(output))
        .with_partition_mode(*join.partition_mode())
        .with_null_equality(join.null_equality())
        .with_null_aware(join.null_aware)
        .with_null_aware_value_keys(join.null_aware_value_keys);
    Ok(Some(joined.build_exec()?))
}

// --- The rewrite -------------------------------------------------------------

/// A two-phase GROUP BY of plain keys: the final aggregate over the partial.
fn two_phases(plan: &Arc<dyn ExecutionPlan>) -> Option<(&AggregateExec, &AggregateExec)> {
    let last = plan.downcast_ref::<AggregateExec>()?;
    let first = last.input().downcast_ref::<AggregateExec>()?;
    let plain = |a: &AggregateExec| {
        a.group_expr().is_single() && a.group_expr().expr().len() > 1 && a.limit_options().is_none()
    };
    (matches!(
        last.mode(),
        AggregateMode::Final | AggregateMode::FinalPartitioned
    ) && *first.mode() == AggregateMode::Partial
        && plain(last)
        && plain(first)
        && first.aggr_expr().iter().all(|a| a.order_bys().is_empty()))
    .then_some((last, first))
}

fn width(data_type: &DataType) -> usize {
    data_type.primitive_width().unwrap_or(STRING_WIDTH)
}

/// The group keys to drop: their place among the keys, and their source.
struct Choice {
    /// The key that determines them, and its source.
    root: usize,
    dropped: BTreeMap<usize, Source>,
    lookups: Vec<Lookup>,
}

/// The key that determines the most of the others `sorted` does not need.
fn choose(
    tables: &Tables,
    keys: &[Option<Source>],
    sorted: &BTreeSet<usize>,
    rows: f64,
) -> Option<Choice> {
    let mut best: Option<(f64, Choice)> = None;
    for (root, source) in keys.iter().enumerate() {
        let Some(source) = *source else { continue };
        if !tables.data_type(source).is_integer() {
            continue;
        }
        let mut lookups = tables.determined(source);
        let dropped: BTreeMap<usize, Source> = (keys.iter().enumerate())
            .filter(|&(at, _)| at != root && !sorted.contains(&at))
            .filter_map(|(at, key)| Some((at, (*key)?)))
            .filter(|(_, key)| lookups.iter().any(|l| l.key.0 == key.0))
            .collect();
        // Only the tables that hold a dropped key, or lead to one.
        let mut needed: BTreeSet<usize> = dropped.values().map(|key| key.0).collect();
        for lookup in lookups.iter().rev() {
            if needed.contains(&lookup.key.0) {
                needed.extend(lookup.by.map(|by| by.0));
            }
        }
        lookups.retain(|l| needed.contains(&l.key.0));
        let saved: usize = dropped.values().map(|&k| width(&tables.data_type(k))).sum();
        // A lookup reads the table's keys.
        let read: Option<f64> = (lookups.iter())
            .map(|l| {
                Some(
                    estimate::rows(&tables.scans[l.key.0])?
                        * width(&tables.data_type(l.key)) as f64,
                )
            })
            .sum();
        let gain = rows * saved as f64 - read? * GAIN;
        if gain > 0.0 && best.as_ref().is_none_or(|(g, _)| gain > *g) {
            best = Some((
                gain,
                Choice {
                    root,
                    dropped,
                    lookups,
                },
            ));
        }
    }
    best.map(|(_, choice)| choice)
}

/// `e` over the output of `exprs`, rewritten to their input.
pub(super) fn through(
    e: &Arc<dyn PhysicalExpr>,
    exprs: &[ProjectionExpr],
) -> Result<Arc<dyn PhysicalExpr>> {
    Ok(e.clone()
        .transform_down(|e| {
            Ok(match e.downcast_ref::<Column>() {
                Some(c) => Transformed::new(
                    exprs[c.index()].expr.clone(),
                    true,
                    ::datafusion::common::tree_node::TreeNodeRecursion::Jump,
                ),
                None => Transformed::no(e),
            })
        })?
        .data)
}

fn ordering(
    sort: &SortExec,
    mut map: impl FnMut(&Arc<dyn PhysicalExpr>) -> Option<Arc<dyn PhysicalExpr>>,
) -> Option<LexOrdering> {
    let exprs = (sort.expr().iter())
        .map(|s| Some(PhysicalSortExpr::new(map(&s.expr)?, s.options)))
        .collect::<Option<Vec<_>>>()?;
    // The same expressions, one for one: no duplicate to drop.
    LexOrdering::new(exprs).filter(|o| o.len() == sort.expr().len())
}

fn rewrite(plan: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(sort) = plan.downcast_ref::<SortExec>() else {
        return Ok(None);
    };
    let Some(fetch) = sort.fetch().filter(|&n| n <= MAX_FETCH) else {
        return Ok(None);
    };
    let (shown, aggregate) = match sort.input().downcast_ref::<ProjectionExec>() {
        Some(p) => (Some(p), p.input()),
        None => (None, sort.input()),
    };
    let Some((last, first)) = two_phases(aggregate) else {
        return Ok(None);
    };
    let input = first.input();
    let keys = first.group_expr().expr();
    // What the rewrite saves is the copying and hashing of wide columns.
    let wide = |e: &Arc<dyn PhysicalExpr>| {
        e.data_type(&input.schema())
            .is_ok_and(|t| t.primitive_width().is_none())
    };
    if !keys.iter().any(|(e, _)| wide(e)) {
        return Ok(None);
    }
    let Some(rows) = estimate::rows(input).filter(|&r| r >= min_rows as f64) else {
        return Ok(None);
    };
    // Every output column over the aggregate.
    let grouped = aggregate.schema();
    let output: Vec<ProjectionExpr> = match shown {
        Some(p) => p.expr().to_vec(),
        None => (0..grouped.fields().len())
            .map(|c| ProjectionExpr {
                expr: column(&grouped, c),
                alias: grouped.field(c).name().clone(),
            })
            .collect(),
    };
    let mut sorted = BTreeSet::new();
    for s in sort.expr().iter() {
        let expr = through(&s.expr, &output)?;
        sorted.extend(collect_columns(&expr).iter().map(Column::index));
    }
    let mut tables = Tables::default();
    let sources = tables.trace(input, 0);
    let sources: Vec<Option<Source>> = (keys.iter())
        .map(|(e, _)| sources[e.downcast_ref::<Column>()?.index()])
        .collect();
    let Some(Choice {
        root,
        dropped,
        lookups,
    }) = choose(&tables, &sources, &sorted, rows)
    else {
        return Ok(None);
    };

    // The aggregate over the other keys.
    let kept: Vec<usize> = (0..keys.len())
        .filter(|at| !dropped.contains_key(at))
        .collect();
    let mut needed = BTreeSet::new();
    let filters = || first.filter_expr().iter().flatten().cloned();
    for expr in (kept.iter().map(|&at| keys[at].0.clone()))
        .chain(first.aggr_expr().iter().flat_map(|a| a.expressions()))
        .chain(filters())
    {
        needed.extend(collect_columns(&expr).iter().map(Column::index));
    }
    let needed: Vec<usize> = needed.into_iter().collect();
    let pruned = prune(input, &needed, 0)?;
    let schema = pruned.schema();
    let map = places(input.schema().fields().len(), &needed);
    let moved = |e: &Arc<dyn PhysicalExpr>| remap(e, &map, &schema);
    let (Some(group), Some(filters)) = (
        (kept.iter())
            .map(|&at| Some((moved(&keys[at].0)?, keys[at].1.clone())))
            .collect::<Option<Vec<_>>>(),
        (first.filter_expr().iter())
            .map(|f| match f {
                Some(f) => moved(f).map(Some),
                None => Some(None),
            })
            .collect::<Option<Vec<_>>>(),
    ) else {
        return Ok(None);
    };
    let mut aggregates = vec![];
    for a in first.aggr_expr() {
        let Some(arguments) = (a.expressions().iter())
            .map(moved)
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        aggregates.push(Arc::new(
            AggregateExprBuilder::new(Arc::new(a.fun().clone()), arguments)
                .schema(schema.clone())
                .alias(a.name())
                .with_distinct(a.is_distinct())
                .with_ignore_nulls(a.ignore_nulls())
                .with_reversed(a.is_reversed())
                .build()?,
        ));
    }
    let group = PhysicalGroupBy::new_single(group);
    let partial = AggregateExec::try_new(
        AggregateMode::Partial,
        group.clone(),
        aggregates.clone(),
        filters.clone(),
        pruned,
        schema.clone(),
    )?;
    let narrow: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
        *last.mode(),
        group.as_final(),
        aggregates,
        filters,
        Arc::new(partial),
        schema,
    )?);
    // The aggregate's old output columns among the new ones.
    let old: Vec<usize> = (kept.iter().copied())
        .chain(keys.len()..grouped.fields().len())
        .collect();
    let narrowed = places(grouped.fields().len(), &old);

    // The first rows of it.
    let Some(order) = ordering(sort, |e| {
        remap(&through(e, &output).ok()?, &narrowed, &narrow.schema())
    }) else {
        return Ok(None);
    };
    let mut found: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(order, narrow)
            .with_fetch(Some(fetch))
            .with_preserve_partitioning(sort.preserve_partitioning()),
    );

    // Each lookup appends the columns that are shown or lead to a later one.
    let mut places: BTreeMap<Source, usize> = BTreeMap::new();
    for (at, lookup) in lookups.iter().enumerate() {
        let table = lookup.key.0;
        let columns: BTreeSet<usize> = (dropped.values().copied())
            .chain(lookups[at + 1..].iter().filter_map(|l| l.by))
            .filter(|c| c.0 == table)
            .map(|c| c.1)
            .chain([lookup.key.1])
            .collect();
        let columns: Vec<usize> = columns.into_iter().collect();
        let scan = prune(&tables.scans[table], &columns, 0)?;
        let by = lookup.by.map_or(narrowed[root], |by| places[&by]);
        let key = columns
            .iter()
            .position(|&c| c == lookup.key.1)
            .expect("the key is read");
        let left = found.schema().fields().len();
        let on = vec![(column(&found.schema(), by), column(&scan.schema(), key))];
        found = Arc::new(HashJoinExec::try_new(
            found,
            scan,
            on,
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?);
        for (i, &c) in columns.iter().enumerate() {
            places.insert((table, c), left + i);
        }
    }

    // The old columns, in the old order.
    let found_schema = found.schema();
    let all: Vec<usize> = (0..grouped.fields().len())
        .map(|c| dropped.get(&c).map_or(narrowed[c], |source| places[source]))
        .collect();
    let Some(exprs) = (output.iter())
        .map(|e| {
            Some(ProjectionExpr {
                expr: remap(&e.expr, &all, &found_schema)?,
                alias: e.alias.clone(),
            })
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let shown = ProjectionExec::try_new(exprs, found)?;
    let new: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(sort.expr().clone(), Arc::new(shown))
            .with_fetch(Some(fetch))
            .with_preserve_partitioning(sort.preserve_partitioning()),
    );
    Ok((new.schema() == plan.schema()).then_some(new))
}
