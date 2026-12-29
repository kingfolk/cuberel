//! `WITH RECURSIVE` whose recursive term filters, computes and joins.
//!
//! DataFusion runs the plan of the recursive term anew for every level: it
//! resets each operator, hands the few rows of the level to a task for every
//! thread and gathers them again, and builds the hash tables of its joins
//! again. On an M1 a level took 0.12 ms for one row and an addition, and
//! 1.1 ms with a join to a table of 150 thousand rows.
//!
//! [`RecursionExec`] reads the plan of the term as a list of [`Step`]s from
//! the rows of the last level to those of the next one. A level of one batch
//! goes through the steps where it is, and only a larger one is given to tasks.
//!
//! The other input of each join, its table, does not depend on the level, so it
//! is read once and kept. A [`Table`] finds its rows by their keys. To make one
//! of many rows takes longer than to compare them with the few of a level, and
//! there may be few levels. So those of a large table are kept as they are at
//! first, in [`Zone`]s that know the range of their keys, until the levels took
//! as long: see [`Input`].
use super::{
    estimate,
    magic_set::repeatable,
    shared::SharedSubplanExec,
    task::Task,
    yields::{self, Turn},
};
use ::datafusion::{
    arrow::{
        buffer::NullBuffer,
        compute::{
            SortOptions, cast, concat, concat_batches, filter, filter_record_batch, max, min, take,
        },
    },
    common::{
        JoinSide, JoinType, NullEquality, Result, exec_datafusion_err,
        hash_utils::create_hashes,
        resources_err,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    error::DataFusionError,
    execution::{
        SendableRecordBatchStream, TaskContext,
        memory_pool::{MemoryConsumer, MemoryReservation},
    },
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_expr_common::physical_expr::is_volatile,
    physical_plan::{
        DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, ExecutionPlanProperties,
        PlanProperties,
        aggregates::{
            group_values::{GroupValues, new_group_values},
            order::GroupClustering,
        },
        coalesce_partitions::CoalescePartitionsExec,
        execution_plan::reset_plan_states,
        filter::FilterExec,
        joins::{
            CrossJoinExec, HashJoinExec, NestedLoopJoinExec,
            utils::{JoinFilter, JoinKeyComparator},
        },
        metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        projection::ProjectionExec,
        recursive_query::RecursiveQueryExec,
        repartition::{REPARTITION_RANDOM_STATE, RepartitionExec},
        stream::RecordBatchStreamAdapter,
        work_table::WorkTableExec,
    },
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchOptions, UInt32Array,
    cast::AsArray,
};
use arrow_schema::{DataType, Field, SchemaRef};
use cubecl::benchmark::Instant;
use futures::{TryStreamExt, stream};
use std::{
    collections::VecDeque,
    fmt,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// Rows that go through the steps at once, and pairs that a join looks at
/// before it hands on those it found.
const CHUNK: usize = 8192;
/// Rows of a batch that is handed on as it is. Smaller ones are gathered.
const LARGE: usize = 1024;
/// Rows that a task adds to a table.
const PIECE: usize = 1 << 16;
/// Rows of a table for which a [`Table`] is made from the start.
const SMALL: usize = 1 << 18;
/// About what each row takes in making one, after it was read.
const INDEX: Duration = Duration::from_nanos(8);
/// The most bytes of a table that is kept.
const MOST: usize = 1 << 30;
/// The time after which the gathered rows are handed on in any case. A limit
/// may need no more of them.
const WAIT: Duration = Duration::from_millis(10);
/// What a task should at least take, if a level has enough to do.
const TASK: Duration = Duration::from_micros(500);
/// Zones that are worth a task.
const ZONES: usize = 8;
/// The same for a join without keys, in pairs.
const TASK_PAIRS: usize = 1 << 17;

/// What the recursive term does with the rows of a level, one after the other.
#[derive(Clone, Debug)]
enum Step {
    Filter {
        predicate: Arc<dyn PhysicalExpr>,
        projection: Option<Vec<usize>>,
        schema: SchemaRef,
    },
    Project {
        exprs: Vec<Arc<dyn PhysicalExpr>>,
        schema: SchemaRef,
    },
    Join(Join),
}

/// An inner join of the rows with one of the tables.
#[derive(Clone, Debug)]
struct Join {
    table: usize,
    /// The equal keys of the rows and of the table; none for a cross join.
    keys: Vec<Arc<dyn PhysicalExpr>>,
    table_keys: Vec<Arc<dyn PhysicalExpr>>,
    nulls_equal: bool,
    filter: Option<JoinFilter>,
    /// Which input of the join the rows are.
    side: JoinSide,
    output: Vec<(JoinSide, usize)>,
    schema: SchemaRef,
}

/// See the module documentation.
#[derive(Debug)]
pub(crate) struct RecursionExec {
    name: String,
    distinct: bool,
    properties: Arc<PlanProperties>,
    /// The rows of the first level, and then the tables.
    children: Vec<Arc<dyn ExecutionPlan>>,
    steps: Arc<Vec<Step>>,
    metrics: ExecutionPlanMetricsSet,
}

impl RecursionExec {
    fn try_new(source: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let recursion = source.downcast_ref::<RecursiveQueryExec>()?;
        let mut terms = Terms {
            name: recursion.name(),
            rows: source.schema(),
            children: vec![recursion.static_term().clone()],
            steps: vec![],
        };
        terms.read(recursion.recursive_term())?;
        Some(Self {
            name: recursion.name().to_string(),
            distinct: recursion.is_distinct(),
            properties: source.properties().clone(),
            children: terms.children,
            steps: Arc::new(terms.steps),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

/// Reads the plan of a recursive term.
struct Terms<'a> {
    name: &'a str,
    /// The columns of a level.
    rows: SchemaRef,
    children: Vec<Arc<dyn ExecutionPlan>>,
    steps: Vec<Step>,
}

impl Terms<'_> {
    /// Append what `plan` does with the rows of a level.
    fn read(&mut self, plan: &Arc<dyn ExecutionPlan>) -> Option<()> {
        let schema = plan.schema();
        if let Some(rows) = plan.downcast_ref::<WorkTableExec>() {
            return self.level(rows);
        }
        if let Some(input) = moved(plan) {
            return self.read(input);
        }
        if plan.fetch().is_some() {
            return None;
        }
        let step = if let Some(filter) = plan.downcast_ref::<FilterExec>() {
            self.read(filter.input())?;
            Step::Filter {
                predicate: filter.predicate().clone(),
                projection: filter.projection().as_ref().map(|p| p.to_vec()),
                schema,
            }
        } else if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
            self.read(projection.input())?;
            let exprs = projection.expr().iter().map(|e| e.expr.clone()).collect();
            Step::Project { exprs, schema }
        } else {
            Step::Join(self.join(plan)?)
        };
        self.steps.push(step);
        Some(())
    }

    /// The columns that `rows` reads. It does not tell which they are.
    fn level(&mut self, rows: &WorkTableExec) -> Option<()> {
        let schema = rows.schema();
        let columns = schema.fields().iter().map(|field| {
            let named = |(_, own): &(usize, &Arc<Field>)| own.name() == field.name();
            let mut named = self.rows.fields().iter().enumerate().filter(named);
            let (index, own) = named.next()?;
            let only = named.next().is_none() && own.data_type() == field.data_type();
            only.then_some(index)
        });
        let columns = columns.collect::<Option<Vec<_>>>()?;
        if rows.name() != self.name {
            return None;
        }
        if !columns.iter().copied().eq(0..self.rows.fields().len()) {
            let exprs = columns.into_iter().map(|index| {
                let name = self.rows.field(index).name();
                Arc::new(Column::new(name, index)) as _
            });
            self.steps.push(Step::Project {
                exprs: exprs.collect(),
                schema,
            });
        }
        Some(())
    }

    fn join(&mut self, plan: &Arc<dyn ExecutionPlan>) -> Option<Join> {
        let (kind, on, filter, projection, null_equality);
        if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            if join.null_aware {
                return None;
            }
            kind = *join.join_type();
            on = join.on().to_vec();
            filter = join.filter().cloned();
            projection = join.projection.as_ref().map(|p| p.to_vec());
            null_equality = join.null_equality();
        } else if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
            kind = *join.join_type();
            on = vec![];
            filter = join.filter().cloned();
            projection = join.projection().as_ref().map(|p| p.to_vec());
            null_equality = NullEquality::NullEqualsNothing;
        } else if plan.is::<CrossJoinExec>() {
            (kind, on, filter, projection) = (JoinType::Inner, vec![], None, None);
            null_equality = NullEquality::NullEqualsNothing;
        } else {
            return None;
        }
        let inputs = plan.children();
        let (left, right) = (*inputs.first()?, *inputs.get(1)?);
        let side = match (self.reads_level(left), self.reads_level(right)) {
            (true, false) => JoinSide::Left,
            (false, true) => JoinSide::Right,
            _ => return None,
        };
        let (rows, table) = match side {
            JoinSide::Left => (left, right),
            _ => (right, left),
        };
        let same_keys = on.iter().all(|(l, r)| {
            let l = l.data_type(&left.schema());
            let r = r.data_type(&right.schema());
            matches!((l, r), (Ok(l), Ok(r)) if l == r && hashed(&l))
        });
        // It is read once, where DataFusion reads it for every level.
        if kind != JoinType::Inner || !same_keys || !repeatable(table) {
            return None;
        }
        self.read(rows)?;
        let (left_keys, right_keys): (Vec<_>, Vec<_>) = on.into_iter().unzip();
        let (keys, table_keys) = match side {
            JoinSide::Left => (left_keys, right_keys),
            _ => (right_keys, left_keys),
        };
        let fields = left.schema().fields().len();
        let all = 0..fields + right.schema().fields().len();
        let output = projection.unwrap_or_else(|| all.collect());
        let output = output.into_iter().map(|index| match index < fields {
            true => (JoinSide::Left, index),
            false => (JoinSide::Right, index - fields),
        });
        let mut table = table;
        while let Some(input) = moved(table) {
            table = input;
        }
        self.children.push(table.clone());
        Some(Join {
            table: self.children.len() - 2,
            keys,
            table_keys,
            nulls_equal: null_equality == NullEquality::NullEqualsNull,
            filter,
            side,
            output: output.collect(),
            schema: plan.schema(),
        })
    }

    fn reads_level(&self, plan: &Arc<dyn ExecutionPlan>) -> bool {
        let level = |p: &WorkTableExec| p.name() == self.name;
        plan.exists(|p| Ok(p.downcast_ref::<WorkTableExec>().is_some_and(level)))
            .unwrap_or(true)
    }
}

/// The input of `plan` if it only moves the rows between partitions and threads.
fn moved(plan: &Arc<dyn ExecutionPlan>) -> Option<&Arc<dyn ExecutionPlan>> {
    let moves = plan.is::<CoalescePartitionsExec>()
        || plan.is::<RepartitionExec>()
        || yields::same_rows(plan);
    (moves && plan.fetch().is_none()).then(|| plan.children()[0])
}

/// Whether equal keys of this type have equal bytes. Zeros of both signs are
/// equal, and values in a dictionary can be there twice.
fn hashed(key: &DataType) -> bool {
    key.is_integer()
        || (key.is_temporal() && !matches!(key, DataType::Interval(_)))
        || key.is_decimal()
        || key.is_string()
        || key.is_binary()
        || *key == DataType::Boolean
}

impl DisplayAs for RecursionExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |exprs: &[Arc<dyn PhysicalExpr>]| {
            let exprs: Vec<_> = exprs.iter().map(ToString::to_string).collect();
            exprs.join(", ")
        };
        let steps = self.steps.iter().map(|step| match step {
            Step::Filter { predicate, .. } => format!("filter {predicate}"),
            Step::Project { exprs, .. } => format!("project {}", list(exprs)),
            Step::Join(join) => {
                let on = join.keys.iter().zip(&join.table_keys);
                let on: Vec<_> = on.map(|(own, other)| format!("{own} = {other}")).collect();
                let filter = join.filter.as_ref();
                let filter = filter.map(|f| format!(" where {}", f.expression()));
                let filter = filter.unwrap_or_default();
                format!("join {} on ({}){filter}", join.table, on.join(", "))
            }
        });
        let steps: Vec<_> = steps.collect();
        write!(
            f,
            "RecursionExec: name={}, is_distinct={}, steps=[{}]",
            self.name,
            self.distinct,
            steps.join("; ")
        )
    }
}

impl ExecutionPlan for RecursionExec {
    fn name(&self) -> &'static str {
        "RecursionExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.children.iter().collect()
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        let mut inputs = vec![Distribution::UnspecifiedDistribution; self.children.len()];
        inputs[0] = Distribution::SinglePartition;
        inputs
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false; self.children.len()]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false; self.children.len()]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for step in self.steps.iter() {
            let exprs: Vec<_> = match step {
                Step::Filter { predicate, .. } => vec![predicate],
                Step::Project { exprs, .. } => exprs.iter().collect(),
                Step::Join(join) => (join.keys.iter().chain(&join.table_keys))
                    .chain(join.filter.as_ref().map(JoinFilter::expression))
                    .collect(),
            };
            for expr in exprs {
                if f(expr)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            name: self.name.clone(),
            distinct: self.distinct,
            properties: self.properties.clone(),
            children,
            steps: self.steps.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let counter = |name| MetricBuilder::new(&self.metrics).counter(name, partition);
        let reservation = |name: &str| {
            let consumer = MemoryConsumer::new(format!("RecursionExec {name}"));
            Arc::new(consumer.register(context.memory_pool()))
        };
        let distinct = match self.distinct {
            true => Some(Distinct::new(schema.clone(), reservation("distinct"))?),
            false => None,
        };
        let inputs = self.children[1..].iter().cloned();
        let inputs = inputs.map(|plan| Input::new(plan, reservation("table").new_empty()));
        let recursion = Recursion {
            steps: self.steps.clone(),
            schema: schema.clone(),
            threads: context.session_config().target_partitions().max(1),
            first: Some(self.children[0].execute(0, context.clone())?),
            inputs: inputs.collect::<Result<_>>()?,
            span: None,
            here: None,
            tasks: VecDeque::new(),
            rows: 0,
            spent: Duration::ZERO,
            waiting: vec![],
            scan: None,
            next: vec![],
            memory: [reservation("level"), reservation("next level")],
            held: [reservation("rows"), reservation("next rows")],
            distinct,
            out: Out::new(schema.clone()),
            failed: None,
            turn: Turn::new(metrics.elapsed_compute().clone()),
            levels: counter("levels"),
            scans: counter("scans"),
            context,
            metrics,
        };
        let rows = stream::try_unfold(recursion, |mut recursion| async move {
            Ok(recursion.batch().await?.map(|batch| (batch, recursion)))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, rows)))
    }
}

/// The other input of a join.
struct Input {
    plan: Arc<dyn ExecutionPlan>,
    /// Whether the plan was executed, and so must be reset to run again.
    used: bool,
    /// Whether it can run only once, since it shares rows with other plans.
    once: bool,
    /// How many it has, by an estimate until they were read.
    rows: Option<usize>,
    /// Its rows as they came, and the memory for them.
    zones: Option<Vec<Zone>>,
    memory: Arc<MemoryReservation>,
    /// What the levels took so far to look at those.
    spent: Duration,
    /// Whether they, and a table of them, fit into memory as far as is known.
    fits: bool,
    indexed: bool,
    table: Option<Arc<Table>>,
}

/// Where a level looks up its rows.
enum Way {
    /// In a [`Table`], which is to be made first.
    Table,
    /// In the rows that are kept.
    Zones,
    /// In the rows as they are read, which are kept if they fit.
    Read,
}

impl Input {
    fn new(plan: Arc<dyn ExecutionPlan>, memory: MemoryReservation) -> Result<Self> {
        Ok(Self {
            used: false,
            once: plan.exists(|p| Ok(p.is::<SharedSubplanExec>()))?,
            plan,
            rows: None,
            zones: None,
            memory: Arc::new(memory),
            spent: Duration::ZERO,
            fits: true,
            indexed: true,
            table: None,
        })
    }

    /// The way for a level of `level` rows.
    fn way(&mut self, level: usize) -> Way {
        let estimate = || estimate::rows(&self.plan).map_or(0, |rows| rows as usize);
        let rows = *self.rows.get_or_insert_with(estimate);
        // Without a table, those of the level are indexed.
        let many = rows <= SMALL || level >= rows / 4;
        let long = self.spent.as_nanos() >= INDEX.as_nanos() * rows as u128;
        match &self.zones {
            _ if self.once => Way::Table,
            _ if !self.fits => Way::Read,
            Some(_) if self.indexed && (many || long) => Way::Table,
            Some(_) => Way::Zones,
            None if many && self.indexed => Way::Table,
            None => Way::Read,
        }
    }

    /// Run it, with a stream for each partition.
    fn open(&mut self, context: &Arc<TaskContext>) -> Result<Vec<SendableRecordBatchStream>> {
        if std::mem::replace(&mut self.used, true) {
            self.plan = reset_plan_states(self.plan.clone())?;
        }
        let partitions = 0..self.plan.output_partitioning().partition_count();
        let streams = partitions.map(|partition| self.plan.execute(partition, context.clone()));
        streams.collect()
    }

    /// Make a table, or tell that it does not fit.
    async fn index(&mut self, join: &Join, context: &Arc<TaskContext>) -> Result<bool> {
        let schema = self.plan.schema();
        let table = match &self.zones {
            Some(zones) => {
                let rows = zones.iter().map(|zone| zone.rows.clone()).collect();
                Table::new(join, schema, rows, self.memory.clone()).await
            }
            None => {
                let parts = self.open(context)?;
                // There is no other way if it can run only once.
                let most = if self.once { usize::MAX } else { MOST };
                Table::read(join, schema, parts, most, self.memory.clone()).await
            }
        };
        match table {
            Ok(table) => {
                self.table = Some(Arc::new(table));
                self.zones = None;
                return Ok(true);
            }
            Err(error) if self.once || !exhausted(&error) => return Err(error),
            Err(_) => self.indexed = false,
        }
        if self.zones.is_none() {
            // It counts what it had read.
            self.memory = Arc::new(self.memory.new_empty());
        }
        Ok(false)
    }
}

/// Some rows of a table one after the other.
struct Zone {
    rows: RecordBatch,
    /// The least and the greatest value of the first key, if it has numbers.
    /// Without any, the first one is greater.
    range: Option<(i64, i64)>,
}

impl Zone {
    fn new(join: &Join, rows: RecordBatch) -> Result<Self> {
        let numbers = join.numbers(&join.table_keys, &rows)?;
        let range = numbers.map(|numbers| {
            let (least, most) = (min(&numbers), max(&numbers));
            (least.unwrap_or(i64::MAX), most.unwrap_or(i64::MIN))
        });
        Ok(Self { rows, range })
    }

    /// Whether it can have one of `keys`, which are sorted.
    fn may_have(&self, keys: Option<&[i64]>) -> bool {
        let (Some((least, most)), Some(keys)) = (self.range, keys) else {
            return true;
        };
        let after = keys.partition_point(|key| *key < least);
        keys.get(after).is_some_and(|key| *key <= most)
    }
}

/// The rows of a join's other input, found by their keys.
#[derive(Debug)]
struct Table {
    rows: RecordBatch,
    keys: Vec<ArrayRef>,
    index: Vec<Shelf>,
    _memory: Arc<MemoryReservation>,
}

impl Table {
    async fn read(
        join: &Join,
        schema: SchemaRef,
        parts: Vec<SendableRecordBatchStream>,
        most: usize,
        memory: Arc<MemoryReservation>,
    ) -> Result<Self> {
        let parts = parts.into_iter().map(|rows| {
            let memory = memory.clone();
            Task::spawn(async move {
                let rows = rows.and_then(|batch| {
                    let grown = memory.try_grow(size(&batch));
                    futures::future::ready(grown.and_then(|()| match memory.size() <= most {
                        true => Ok(batch),
                        false => resources_err!("a table of a recursive query is too large"),
                    }))
                });
                rows.try_collect::<Vec<_>>().await
            })
        });
        let mut batches = vec![];
        for part in parts.collect::<Vec<_>>() {
            batches.extend(part.outcome().await?);
        }
        Self::new(join, schema, batches, memory).await
    }

    /// `memory` already has the size of the rows.
    async fn new(
        join: &Join,
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        memory: Arc<MemoryReservation>,
    ) -> Result<Self> {
        let count: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if count >= u32::MAX as usize {
            return resources_err!("a table of a recursive query has {count} rows");
        }
        let read = memory.size();
        memory.try_grow(read)?;
        let rows = gathered(schema, batches, count).await?;
        memory.shrink(read);
        let keys = evaluate(&join.table_keys, &rows)?;
        let mut index = vec![];
        if !keys.is_empty() {
            // Up to two starts for each entry, which is there twice at first.
            memory.try_grow(24 * count)?;
            index = index_rows(join.nulls(&keys), &keys, count).await?;
            memory.shrink(8 * count);
        }
        Ok(Self {
            rows,
            keys,
            index,
            _memory: memory,
        })
    }

    /// Which of the entries of which shelf can have this hash.
    fn place(&self, hash: u64) -> (u32, Range<u32>) {
        let shelf = match self.index.len() {
            1 => 0,
            _ => (hash >> (64 - SHELF_BITS)) as usize,
        };
        (shelf as u32, self.index[shelf].place(hash))
    }
}

/// The rows of a table with the same first [`SHELF_BITS`] bits of the hash of
/// their keys, or all rows.
#[derive(Debug)]
struct Shelf {
    /// By the next bits, where their entries start. One more tells the end.
    starts: Vec<u32>,
    /// How many of the 32 high bits of the hash tell this place.
    bits: u32,
    /// The 32 high bits of the hash and the row, by the place.
    entries: Vec<u64>,
}

const SHELF_BITS: u32 = 4;
const SHELVES: usize = 1 << SHELF_BITS;

impl Shelf {
    /// `entries` has the parts of the shelf in the order of the rows.
    fn new(entries: &[Vec<u64>]) -> Self {
        let count = entries.iter().map(Vec::len).sum::<usize>();
        // No more than the hash in an entry can tell.
        let places = count.max(1).next_power_of_two();
        let places = places.min(1 << (32 - SHELF_BITS));
        let mut shelf = Self {
            starts: vec![0; places + 1],
            bits: places.trailing_zeros(),
            entries: vec![0; count],
        };
        for entry in entries.iter().flatten() {
            let at = shelf.at(*entry);
            shelf.starts[at] += 1;
        }
        let mut end = 0;
        for start in &mut shelf.starts {
            end += *start;
            *start = end;
        }
        // Each of them is where the entries end, and moves to where they start.
        for entry in entries.iter().rev().flat_map(|part| part.iter().rev()) {
            let at = shelf.at(*entry);
            shelf.starts[at] -= 1;
            shelf.entries[shelf.starts[at] as usize] = *entry;
        }
        shelf
    }

    /// The bits after those that tell the shelf. A shelf for all rows does not
    /// use those.
    fn at(&self, hash: u64) -> usize {
        ((hash << SHELF_BITS >> 32) << self.bits >> 32) as usize
    }

    fn place(&self, hash: u64) -> Range<u32> {
        let at = self.at(hash);
        self.starts[at]..self.starts[at + 1]
    }
}

/// `batches` as one, with a task for each column if they have many rows.
async fn gathered(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    count: usize,
) -> Result<RecordBatch> {
    if count <= PIECE || batches.len() == 1 || schema.fields().len() == 1 {
        return Ok(concat_batches(&schema, &batches)?);
    }
    let batches = Arc::new(batches);
    let columns = (0..schema.fields().len()).map(|column| {
        let batches = batches.clone();
        Task::spawn(async move {
            let parts = batches.iter().map(|b| b.column(column).as_ref());
            Ok(concat(&parts.collect::<Vec<_>>())?)
        })
    });
    let mut gathered = vec![];
    for column in columns.collect::<Vec<_>>() {
        gathered.push(column.outcome().await?);
    }
    assemble(&schema, gathered, count)
}

/// [`Table::index`] of the rows with these keys that can be found.
async fn index_rows(
    nulls: Option<NullBuffer>,
    keys: &[ArrayRef],
    count: usize,
) -> Result<Vec<Shelf>> {
    // The entries of some of the rows for each shelf.
    let sorted = move |start: usize, keys: Vec<ArrayRef>, rows: usize, shelves: usize| {
        let nulls = nulls.as_ref().map(|nulls| nulls.slice(start, rows));
        let expected = rows / shelves * 5 / 4;
        let parts = (0..shelves).map(|_| Vec::with_capacity(expected));
        let mut parts: Vec<_> = parts.collect();
        for (row, hash) in hashes(&keys, rows)?.into_iter().enumerate() {
            if nulls.as_ref().is_none_or(|nulls| nulls.is_valid(row)) {
                let shelf = (hash >> (64 - SHELF_BITS)) as usize & (shelves - 1);
                parts[shelf].push(hash >> 32 << 32 | (start + row) as u64);
            }
        }
        Ok(parts)
    };
    if count <= PIECE {
        let parts = sorted(0, keys.to_vec(), count, 1)?;
        return Ok(vec![Shelf::new(&parts)]);
    }
    let sorted = Arc::new(sorted);
    let pieces = (0..count).step_by(PIECE).map(|start| {
        let rows = PIECE.min(count - start);
        let keys: Vec<_> = keys.iter().map(|key| key.slice(start, rows)).collect();
        let sorted = sorted.clone();
        Task::spawn(async move { sorted(start, keys, rows, SHELVES) })
    });
    let mut shelves = vec![vec![]; SHELVES];
    for piece in pieces.collect::<Vec<_>>() {
        for (shelf, part) in shelves.iter_mut().zip(piece.outcome().await?) {
            shelf.push(part);
        }
    }
    let shelves = shelves.into_iter();
    let shelves = shelves.map(|parts| Task::spawn(async move { Ok(Shelf::new(&parts)) }));
    let mut index = vec![];
    for shelf in shelves.collect::<Vec<_>>() {
        index.push(shelf.outcome().await?);
    }
    Ok(index)
}

/// The bytes of the rows of `batch`, which can be a part of larger arrays.
fn size(batch: &RecordBatch) -> usize {
    let columns = batch.columns().iter().map(|c| {
        let texts = match c.data_type() {
            DataType::Utf8View => c.as_string_view().total_buffer_bytes_used(),
            DataType::BinaryView => c.as_binary_view().total_buffer_bytes_used(),
            _ => 0,
        };
        let size = c.to_data().get_slice_memory_size();
        size.map_or_else(|_| c.get_array_memory_size(), |size| size + texts)
    });
    columns.sum()
}

fn hashes(keys: &[ArrayRef], rows: usize) -> Result<Vec<u64>> {
    let mut hashes = vec![0; rows];
    create_hashes(keys, REPARTITION_RANDOM_STATE.random_state(), &mut hashes)?;
    Ok(hashes)
}

fn evaluate(exprs: &[Arc<dyn PhysicalExpr>], batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
    let arrays = exprs.iter().map(|expr| {
        let value = expr.evaluate(batch)?;
        value.into_array(batch.num_rows())
    });
    arrays.collect()
}

fn assemble(schema: &SchemaRef, columns: Vec<ArrayRef>, rows: usize) -> Result<RecordBatch> {
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    let batch = RecordBatch::try_new_with_options(schema.clone(), columns, &options);
    Ok(batch?)
}

/// Rows of a level that a join is looking up.
struct Cursor {
    rows: RecordBatch,
    /// With keys, their hashes and where the rows with them can be.
    hashes: Vec<u64>,
    places: Vec<(u32, Range<u32>)>,
    equal: Option<JoinKeyComparator>,
    /// The rows of a table without keys to compare with.
    others: Range<u32>,
    row: usize,
    /// What is left to compare with this row, if some was already.
    rest: Option<Range<u32>>,
}

impl Join {
    /// The same with the rows of its table as the rows.
    fn flipped(&self) -> Self {
        Self {
            keys: self.table_keys.clone(),
            table_keys: self.keys.clone(),
            side: match self.side {
                JoinSide::Left => JoinSide::Right,
                _ => JoinSide::Left,
            },
            ..self.clone()
        }
    }

    /// The first of `keys` as numbers in the same order, if it has such values.
    fn numbers(
        &self,
        keys: &[Arc<dyn PhysicalExpr>],
        rows: &RecordBatch,
    ) -> Result<Option<Int64Array>> {
        let Some(key) = keys.first() else {
            return Ok(None);
        };
        let kind = key.data_type(&rows.schema())?;
        if !(kind.is_integer() || kind.is_temporal()) || kind == DataType::UInt64 {
            return Ok(None);
        }
        let key = key.evaluate(rows)?.into_array(rows.num_rows())?;
        // A NULL has no place in the order.
        if self.nulls_equal && key.logical_null_count() > 0 {
            return Ok(None);
        }
        let numbers = match kind {
            DataType::Date32 | DataType::Time32(_) => cast(&key, &DataType::Int32)?,
            _ => key,
        };
        Ok(Some(
            cast(&numbers, &DataType::Int64)?.as_primitive().clone(),
        ))
    }

    /// Where the keys are not NULL, if such a key equals nothing.
    fn nulls(&self, keys: &[ArrayRef]) -> Option<NullBuffer> {
        let nulls = keys.iter().map(|key| key.logical_nulls());
        let nulls = nulls.fold(None, |all, key| {
            NullBuffer::union(all.as_ref(), key.as_ref())
        });
        nulls.filter(|nulls| !self.nulls_equal && nulls.null_count() > 0)
    }

    fn cursor(&self, rows: RecordBatch, table: &Table, (part, parts): Part) -> Result<Cursor> {
        let count = table.rows.num_rows();
        let others = (count * part / parts) as u32..(count * (part + 1) / parts) as u32;
        let mut cursor = Cursor {
            hashes: vec![],
            places: vec![],
            equal: None,
            others,
            row: 0,
            rest: None,
            rows,
        };
        if !self.keys.is_empty() {
            let keys = evaluate(&self.keys, &cursor.rows)?;
            cursor.hashes = hashes(&keys, cursor.rows.num_rows())?;
            let places = cursor.hashes.iter().map(|&hash| table.place(hash));
            cursor.places = places.collect();
            if let Some(nulls) = self.nulls(&keys) {
                for (row, (_, place)) in cursor.places.iter_mut().enumerate() {
                    if nulls.is_null(row) {
                        *place = 0..0;
                    }
                }
            }
            let options = vec![SortOptions::default(); keys.len()];
            let nulls = NullEquality::NullEqualsNull;
            let equal = JoinKeyComparator::new(&keys, &table.keys, &options, nulls)?;
            cursor.equal = Some(equal);
        }
        Ok(cursor)
    }

    /// Pairs of the rows of `cursor` and of `table`, after up to about
    /// [`CHUNK`] comparisons.
    fn pairs(&self, cursor: &mut Cursor, table: &Table) -> (Vec<u32>, Vec<u32>) {
        let (mut own, mut other) = (vec![], vec![]);
        let mut seen = 0;
        let rows = cursor.rows.num_rows();
        while cursor.row < rows && seen < CHUNK {
            let row = cursor.row;
            let (shelf, all) = match cursor.places.get(row) {
                Some((shelf, place)) => (Some(&table.index[*shelf as usize]), place),
                None => (None, &cursor.others),
            };
            let mut rest = cursor.rest.take().unwrap_or_else(|| all.clone());
            let now = rest.start..rest.end.min(rest.start + (CHUNK - seen) as u32);
            seen += now.len() + 1;
            rest.start = now.end;
            match shelf {
                Some(shelf) => {
                    let hash = cursor.hashes[row] >> 32;
                    for entry in &shelf.entries[now.start as usize..now.end as usize] {
                        if entry >> 32 == hash {
                            own.push(row as u32);
                            other.push(*entry as u32);
                        }
                    }
                }
                None => {
                    own.resize(own.len() + now.len(), row as u32);
                    other.extend(now);
                }
            }
            match rest.is_empty() {
                true => cursor.row += 1,
                false => cursor.rest = Some(rest),
            }
        }
        // Few of the same hash have other keys.
        if let Some(equal) = &cursor.equal {
            let mut kept = 0;
            for at in 0..own.len() {
                let pair = (own[at], other[at]);
                (own[kept], other[kept]) = pair;
                kept += usize::from(equal.is_equal(pair.0 as usize, pair.1 as usize));
            }
            own.truncate(kept);
            other.truncate(kept);
        }
        (own, other)
    }

    /// The next rows of the join, if `cursor` has some; maybe none of them.
    fn joined(&self, cursor: &mut Cursor, table: &Table) -> Result<RecordBatch> {
        let (own, other) = self.pairs(cursor, table);
        let (mut own, mut other) = (UInt32Array::from(own), UInt32Array::from(other));
        let column = |side: JoinSide, index: usize, own: &UInt32Array, other: &UInt32Array| {
            Ok(match side == self.side {
                true => take(cursor.rows.column(index), own, None)?,
                false => take(table.rows.column(index), other, None)?,
            })
        };
        if let Some(on) = self.filter.as_ref().filter(|_| !own.is_empty()) {
            let columns = on.column_indices().iter();
            let columns = columns.map(|c| column(c.side, c.index, &own, &other));
            let pairs = assemble(on.schema(), columns.collect::<Result<_>>()?, own.len())?;
            let kept = mask(on.expression(), &pairs)?;
            own = filter(&own, &kept)?.as_primitive().clone();
            other = filter(&other, &kept)?.as_primitive().clone();
        }
        let columns = self.output.iter();
        let columns = columns.map(|&(side, index)| column(side, index, &own, &other));
        assemble(&self.schema, columns.collect::<Result<_>>()?, own.len())
    }
}

fn mask(predicate: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> Result<BooleanArray> {
    let value = predicate.evaluate(batch)?.into_array(batch.num_rows())?;
    let mask = value.as_boolean_opt().cloned();
    mask.ok_or_else(|| exec_datafusion_err!("{predicate} is not a condition"))
}

/// Which of how many equal parts of a table.
type Part = (usize, usize);

/// Some of the steps, which rows go through without a stop.
struct Span {
    steps: Arc<Vec<Step>>,
    range: Range<usize>,
    /// Those that were made, by the number of the join's other input.
    tables: Vec<Option<Arc<Table>>>,
    /// Of a scan: the rows of the level, in which the first step looks up those
    /// that are read.
    level: Option<(Join, Table)>,
    /// The first join without keys, which can be split by the rows of its table.
    split: Option<usize>,
    /// Of the next level, if this ends with the last step.
    schema: Option<SchemaRef>,
    metrics: BaselineMetrics,
}

/// Rows on their way through the steps.
struct Flow {
    rows: Option<RecordBatch>,
    /// What to join them with at [`Span::split`].
    part: Part,
    /// Of each step, if it is a join in the middle of a batch.
    cursors: Vec<Option<Cursor>>,
}

impl Flow {
    /// The next rows after the first `steps` steps, maybe an empty batch;
    /// `None` at the end. Each call only looks at about [`CHUNK`] rows or pairs
    /// in each step.
    fn next(&mut self, span: &Span, steps: usize) -> Result<Option<RecordBatch>> {
        if steps == span.range.start {
            return Ok(self.rows.take());
        }
        let below = steps - 1;
        if let Step::Join(join) = &span.steps[below] {
            let (join, table) = span.join(below, join)?;
            let mut cursor = match self.cursors[below].take() {
                Some(cursor) => cursor,
                None => match self.next(span, below)? {
                    Some(rows) if rows.num_rows() > 0 => {
                        let split = span.split == Some(below);
                        join.cursor(rows, table, if split { self.part } else { (0, 1) })?
                    }
                    Some(_) => return Ok(Some(RecordBatch::new_empty(join.schema.clone()))),
                    None => return Ok(None),
                },
            };
            let rows = join.joined(&mut cursor, table)?;
            if cursor.row < cursor.rows.num_rows() {
                self.cursors[below] = Some(cursor);
            }
            return Ok(Some(rows));
        }
        let Some(rows) = self.next(span, below)? else {
            return Ok(None);
        };
        Ok(Some(match &span.steps[below] {
            Step::Filter { schema, .. } | Step::Project { schema, .. } if rows.num_rows() == 0 => {
                RecordBatch::new_empty(schema.clone())
            }
            Step::Filter {
                predicate,
                projection,
                ..
            } => {
                let kept = mask(predicate, &rows)?;
                let rows = match projection {
                    Some(columns) => rows.project(columns)?,
                    None => rows,
                };
                filter_record_batch(&rows, &kept)?
            }
            Step::Project { exprs, schema } => {
                assemble(schema, evaluate(exprs, &rows)?, rows.num_rows())?
            }
            Step::Join(_) => unreachable!("handled above"),
        }))
    }
}

/// The first join without keys. What comes before it is evaluated for each
/// part, so it must give the same rows.
fn split(steps: &[Step]) -> Option<usize> {
    for (at, step) in steps.iter().enumerate() {
        let exprs = match step {
            Step::Filter { predicate, .. } => std::slice::from_ref(predicate),
            Step::Project { exprs, .. } => exprs,
            Step::Join(join) if join.keys.is_empty() => return Some(at),
            // Its filter, if it has one, could be volatile.
            Step::Join(_) => return None,
        };
        if exprs.iter().any(is_volatile) {
            return None;
        }
    }
    None
}

impl Span {
    /// The join of step `at`, and where it looks its rows up.
    fn join<'a>(&'a self, at: usize, join: &'a Join) -> Result<(&'a Join, &'a Table)> {
        if let Some((flipped, level)) = self.level.as_ref().filter(|_| at == self.range.start) {
            return Ok((flipped, level));
        }
        let table = self.tables[join.table].as_deref();
        let table = table.ok_or_else(|| exec_datafusion_err!("a table was not read"))?;
        Ok((join, table))
    }

    /// The parts to divide the work of `rows` rows in `chunks` batches into.
    fn parts(&self, rows: usize, chunks: usize, threads: usize) -> usize {
        let Some(Step::Join(join)) = self.split.map(|at| &self.steps[at]) else {
            return 1;
        };
        let table = self.tables[join.table].as_ref();
        let pairs = rows.saturating_mul(table.map_or(0, |table| table.rows.num_rows()));
        let tasks = (pairs / TASK_PAIRS).min(threads);
        tasks.div_ceil(chunks.max(1)).max(1)
    }

    /// What `work` leads to.
    async fn through(
        &self,
        work: Vec<(RecordBatch, Part)>,
        memory: &MemoryReservation,
        turn: &mut Turn,
    ) -> Found {
        let (start, mut rows) = (Instant::now(), vec![]);
        let mut outcome = Ok(());
        for (batch, part) in work {
            outcome = self.flow(batch, part, memory, turn, &mut rows).await;
            if outcome.is_err() {
                break;
            }
        }
        Found {
            rows,
            outcome,
            spent: start.elapsed(),
            read: 0,
            zones: vec![],
        }
    }

    /// What a part of a table leads to.
    async fn scan(
        &self,
        mut input: SendableRecordBatchStream,
        keep: Option<Keep>,
        memory: &MemoryReservation,
        turn: &mut Turn,
    ) -> Found {
        let (mut rows, mut read, mut zones) = (vec![], 0, vec![]);
        let outcome = async {
            loop {
                turn.pause();
                let batch = input.try_next().await?;
                turn.resume();
                let Some(batch) = batch else { return Ok(()) };
                read += batch.num_rows();
                let keep = keep.as_ref().filter(|keep| keep.takes(&batch));
                for start in (0..batch.num_rows()).step_by(CHUNK) {
                    let batch = batch.slice(start, CHUNK.min(batch.num_rows() - start));
                    if let Some(keep) = keep {
                        zones.push(Zone::new(&keep.join, batch.clone())?);
                    }
                    self.flow(batch, (0, 1), memory, turn, &mut rows).await?;
                }
            }
        };
        Found {
            outcome: outcome.await,
            rows,
            spent: Duration::ZERO,
            read,
            zones,
        }
    }

    async fn flow(
        &self,
        rows: RecordBatch,
        part: Part,
        memory: &MemoryReservation,
        turn: &mut Turn,
        found: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        let mut flow = Flow {
            rows: Some(rows),
            part,
            cursors: self.steps.iter().map(|_| None).collect(),
        };
        while let Some(rows) = flow.next(self, self.range.end)? {
            if rows.num_rows() > 0 {
                let rows = match &self.schema {
                    Some(schema) => assemble(schema, rows.columns().to_vec(), rows.num_rows())?,
                    None => rows,
                };
                let rows = own(rows)?;
                memory.try_grow(rows.get_array_memory_size())?;
                found.push(rows);
            }
            turn.rest().await;
        }
        Ok(())
    }
}

/// The rows after a [`Span`].
struct Found {
    rows: Vec<RecordBatch>,
    /// An error that came after them.
    outcome: Result<()>,
    /// The time for the rows of a level.
    spent: Duration,
    /// How many rows of a table were read, and those to keep.
    read: usize,
    zones: Vec<Zone>,
}

/// Where the rows that a scan reads are kept.
#[derive(Clone)]
struct Keep {
    join: Arc<Join>,
    memory: Arc<MemoryReservation>,
    full: Arc<AtomicBool>,
}

impl Keep {
    /// Whether `batch` fits as well as all before.
    fn takes(&self, batch: &RecordBatch) -> bool {
        if self.full.load(Ordering::Relaxed) {
            return false;
        }
        let fits = self.memory.try_grow(size(batch)).is_ok() && self.memory.size() <= MOST;
        if !fits {
            self.full.store(true, Ordering::Relaxed);
        }
        fits
    }
}

/// The rows of a table that a level is compared with one by one.
struct Scan {
    table: usize,
    start: Instant,
    /// How many were read from its plan, if they were, and those to keep.
    read: usize,
    zones: Vec<Zone>,
    keep: Option<Keep>,
}

/// `batch` without the texts of other rows.
fn own(batch: RecordBatch) -> Result<RecordBatch> {
    let views = |c: &ArrayRef| matches!(c.data_type(), DataType::Utf8View | DataType::BinaryView);
    if !batch.columns().iter().any(views) {
        return Ok(batch);
    }
    let columns = batch.columns().iter().map(|c| match c.data_type() {
        DataType::Utf8View => Arc::new(c.as_string_view().gc()) as ArrayRef,
        DataType::BinaryView => Arc::new(c.as_binary_view().gc()),
        _ => c.clone(),
    });
    assemble(&batch.schema(), columns.collect(), batch.num_rows())
}

/// `batches` as batches of about `most` rows.
fn chunks(schema: &SchemaRef, batches: Vec<RecordBatch>, most: usize) -> Result<Vec<RecordBatch>> {
    let mut chunks = vec![];
    let (mut small, mut rows) = (vec![], 0);
    let gather = |small: &mut Vec<RecordBatch>, chunks: &mut Vec<_>| {
        match small.len() {
            0 => {}
            1 => chunks.extend(small.pop()),
            _ => chunks.push(concat_batches(schema, &*small)?),
        }
        small.clear();
        Ok::<_, DataFusionError>(())
    };
    for batch in batches {
        if rows + batch.num_rows() > most {
            gather(&mut small, &mut chunks)?;
            rows = 0;
        }
        if batch.num_rows() > most {
            for start in (0..batch.num_rows()).step_by(most) {
                chunks.push(batch.slice(start, most.min(batch.num_rows() - start)));
            }
        } else {
            rows += batch.num_rows();
            small.push(batch);
        }
    }
    gather(&mut small, &mut chunks)?;
    Ok(chunks)
}

/// The rows that no level had before, for `UNION` without `ALL`.
struct Distinct {
    rows: Box<dyn GroupValues>,
    memory: Arc<MemoryReservation>,
    groups: Vec<usize>,
}

impl Distinct {
    fn new(schema: SchemaRef, memory: Arc<MemoryReservation>) -> Result<Self> {
        Ok(Self {
            rows: new_group_values(schema, &GroupClustering::None)?,
            memory,
            groups: vec![],
        })
    }

    fn new_rows(&mut self, batch: &RecordBatch) -> Result<RecordBatch> {
        let mut known = self.rows.len();
        self.groups.clear();
        self.rows.intern(batch.columns(), &mut self.groups)?;
        self.memory.try_resize(self.rows.size())?;
        // The groups get increasing numbers.
        let new = self.groups.iter().map(|&group| {
            let new = group >= known;
            known += usize::from(new);
            Some(new)
        });
        Ok(filter_record_batch(batch, &new.collect::<BooleanArray>())?)
    }
}

/// Gathers the rows of small levels.
struct Out {
    schema: SchemaRef,
    ready: VecDeque<RecordBatch>,
    small: Vec<RecordBatch>,
    rows: usize,
    since: Instant,
}

impl Out {
    fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            ready: VecDeque::new(),
            small: vec![],
            rows: 0,
            since: Instant::now(),
        }
    }

    fn push(&mut self, batch: RecordBatch) -> Result<()> {
        if batch.num_rows() >= LARGE {
            self.flush()?;
            self.ready.push_back(batch);
            return Ok(());
        }
        self.rows += batch.num_rows();
        self.small.push(batch);
        if self.rows >= CHUNK {
            self.flush()
        } else {
            Ok(())
        }
    }

    fn level(&mut self) -> Result<()> {
        match self.since.elapsed() > WAIT {
            true => self.flush(),
            false => Ok(()),
        }
    }

    fn flush(&mut self) -> Result<()> {
        (self.rows, self.since) = (0, Instant::now());
        if !self.small.is_empty() {
            let rows = concat_batches(&self.schema, &self.small)?;
            self.small.clear();
            self.ready.push_back(own(rows)?);
        }
        Ok(())
    }
}

struct Recursion {
    steps: Arc<Vec<Step>>,
    schema: SchemaRef,
    context: Arc<TaskContext>,
    threads: usize,
    /// The rows of the first level, until all are read.
    first: Option<SendableRecordBatchStream>,
    /// The tables of the joins.
    inputs: Vec<Input>,
    /// The steps that rows go through now, by `here` if it is not worth a task,
    /// or else by `tasks`.
    span: Option<Arc<Span>>,
    here: Option<Vec<(RecordBatch, Part)>>,
    tasks: VecDeque<Task<Found>>,
    /// The rows of the level, and the time that they have taken so far.
    rows: usize,
    spent: Duration,
    /// Rows of the level before a join without a [`Table`].
    waiting: Vec<RecordBatch>,
    /// What those are compared with now.
    scan: Option<Scan>,
    /// The rows of the next level.
    next: Vec<RecordBatch>,
    /// Of the level that is read and of the next one, and of the rows that
    /// waited and those that will.
    memory: [Arc<MemoryReservation>; 2],
    held: [Arc<MemoryReservation>; 2],
    distinct: Option<Distinct>,
    out: Out,
    failed: Option<DataFusionError>,
    turn: Turn,
    metrics: BaselineMetrics,
    levels: Count,
    scans: Count,
}

impl Recursion {
    async fn batch(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.out.ready.pop_front() {
                self.metrics.record_output(batch.num_rows());
                return Ok(Some(batch));
            }
            if let Some(error) = self.failed.take() {
                return Err(error);
            }
            match self.advance().await {
                Ok(true) => {}
                Ok(false) => {
                    self.out.flush()?;
                    if self.out.ready.is_empty() {
                        return Ok(None);
                    }
                }
                // A limit may need only the rows before it.
                Err(error) => {
                    self.out.flush()?;
                    self.failed = Some(error);
                }
            }
            self.turn.rest().await;
        }
    }

    /// Read some more rows; `false` if there are none.
    async fn advance(&mut self) -> Result<bool> {
        if let Some(first) = &mut self.first {
            self.turn.pause();
            let batch = first.try_next().await?;
            self.turn.resume();
            match batch {
                Some(batch) => {
                    self.memory[1].try_grow(size(&batch))?;
                    self.add(batch)?;
                }
                None => self.first = None,
            }
        } else if let Some((work, span)) = self.here.take().zip(self.span.clone()) {
            let memory = self.found_memory(&span);
            let found = span.through(work, &memory, &mut self.turn).await;
            self.found(found)?;
        } else if let Some(task) = self.tasks.pop_front() {
            self.turn.pause();
            let found = task.outcome().await?;
            self.turn.resume();
            self.found(found)?;
        } else if !self.waiting.is_empty() {
            let rows = std::mem::take(&mut self.waiting);
            self.join(rows).await?;
            return Ok(true);
        } else {
            return Ok(false);
        }
        if self.first.is_some() || !self.tasks.is_empty() {
            return Ok(true);
        }
        if let Some(scan) = self.scan.take() {
            let input = &mut self.inputs[scan.table];
            match scan.keep {
                None if input.zones.is_some() => input.spent += scan.start.elapsed(),
                None => {}
                Some(keep) if keep.full.load(Ordering::Relaxed) => {
                    input.fits = false;
                    input.memory.free();
                }
                Some(_) => {
                    input.rows = Some(scan.read);
                    input.zones = Some(scan.zones);
                }
            }
        }
        match self.waiting.is_empty() {
            // Before the rows are handed on, which can take until they are read.
            true => self.descend()?,
            // After that: a limit may not need what the table has.
            false => self.out.flush()?,
        }
        Ok(true)
    }

    /// Start with the next level, if there is one.
    fn descend(&mut self) -> Result<()> {
        let next = std::mem::take(&mut self.next);
        if next.is_empty() {
            return Ok(());
        }
        self.levels.add(1);
        self.out.level()?;
        self.memory.swap(0, 1);
        self.memory[1].free();
        self.held.iter().for_each(|held| {
            held.free();
        });
        self.launch(next, 0)
    }

    /// Give `rows` to the steps from `start` to the next join without a
    /// [`Table`].
    fn launch(&mut self, rows: Vec<RecordBatch>, start: usize) -> Result<()> {
        let span = self.span(start, None);
        let count: usize = rows.iter().map(RecordBatch::num_rows).sum();
        // As many tasks as are worth it if a row takes what it did in the last
        // level. Without one, only more than one batch is worth it.
        let most = match self.threads {
            1 => 1,
            threads => 4 * threads,
        };
        let (tasks, batch) = match self.rows {
            before if start == 0 && before > 0 => {
                let expected = self.spent.as_nanos() * count as u128 / before as u128;
                let tasks = ((expected / TASK.as_nanos()) as usize).clamp(1, most);
                (tasks, count.div_ceil(tasks).clamp(1, CHUNK))
            }
            _ => (most, CHUNK),
        };
        if start == 0 {
            (self.rows, self.spent) = (count, Duration::ZERO);
        }
        let rows = chunks(&rows[0].schema(), rows, batch)?;
        let parts = span.parts(count, rows.len(), self.threads);
        let rows = rows.into_iter();
        let work: Vec<_> = rows
            .flat_map(|rows| (0..parts).map(move |part| (rows.clone(), (part, parts))))
            .collect();
        let each = work.len().div_ceil(tasks.max(parts));
        self.divide(span, work, each);
        Ok(())
    }

    /// Do `work` in tasks with up to `each` items, or here if one is enough.
    fn divide(&mut self, span: Arc<Span>, mut work: Vec<(RecordBatch, Part)>, each: usize) {
        if work.len() <= each {
            self.here = Some(work);
            return;
        }
        // All of them: what they find is kept for the next level anyway.
        while !work.is_empty() {
            let rest = work.split_off(each.min(work.len()));
            let work = std::mem::replace(&mut work, rest);
            let (span, memory) = (span.clone(), self.found_memory(&span));
            self.tasks.push_back(Task::spawn(async move {
                let mut turn = Turn::new(span.metrics.elapsed_compute().clone());
                Ok(span.through(work, &memory, &mut turn).await)
            }));
        }
    }

    /// Give `rows` to the join before which they waited.
    async fn join(&mut self, rows: Vec<RecordBatch>) -> Result<()> {
        let at = self.span.as_ref().map_or(0, |span| span.range.end);
        let Step::Join(join) = &self.steps[at] else {
            return Err(exec_datafusion_err!(
                "rows wait before {:?}",
                self.steps[at]
            ));
        };
        let join = join.clone();
        let count = rows.iter().map(RecordBatch::num_rows).sum();
        self.held.swap(0, 1);
        self.held[1].free();
        let input = &mut self.inputs[join.table];
        let mut way = input.way(count);
        if matches!(way, Way::Table) {
            self.turn.pause();
            let made = input.index(&join, &self.context).await;
            self.turn.resume();
            if made? {
                return self.launch(rows, at);
            }
            way = input.way(count);
        }
        // Look up the rows of the table in those of the level.
        let flipped = join.flipped();
        let memory = Arc::new(self.memory[0].new_empty());
        memory.try_grow(rows.iter().map(size).sum())?;
        let level = Table::new(&flipped, rows[0].schema(), rows, memory).await?;
        let scan = Scan {
            table: join.table,
            start: Instant::now(),
            read: 0,
            zones: vec![],
            keep: None,
        };
        if let (Way::Zones, Some(zones)) = (way, &input.zones) {
            let keys = join.numbers(&join.keys, &level.rows)?;
            let keys = keys.map(|keys| {
                let mut keys: Vec<_> = keys.iter().flatten().collect();
                keys.sort_unstable();
                keys
            });
            let zones = zones.iter().filter(|zone| zone.may_have(keys.as_deref()));
            let work: Vec<_> = zones.map(|zone| (zone.rows.clone(), (0, 1))).collect();
            let span = self.span(at, Some((flipped, level)));
            self.scan = Some(scan);
            let each = work.len().div_ceil(4 * self.threads).max(ZONES);
            self.divide(span, work, each);
            return Ok(());
        }
        let keep = input.fits.then(|| Keep {
            join: Arc::new(join),
            memory: input.memory.clone(),
            full: Arc::default(),
        });
        let parts = input.open(&self.context)?;
        self.scans.add(1);
        self.scan = Some(Scan {
            keep: keep.clone(),
            ..scan
        });
        let span = self.span(at, Some((flipped, level)));
        for part in parts {
            let (span, memory) = (span.clone(), self.found_memory(&span));
            let keep = keep.clone();
            self.tasks.push_back(Task::spawn(async move {
                let mut turn = Turn::new(span.metrics.elapsed_compute().clone());
                Ok(span.scan(part, keep, &memory, &mut turn).await)
            }));
        }
        Ok(())
    }

    /// The steps from `start`, whose join looks up the rows of its table in
    /// `level` if that is given, to the next one without a [`Table`].
    fn span(&mut self, start: usize, level: Option<(Join, Table)>) -> Arc<Span> {
        let stops = |at: &usize| match &self.steps[*at] {
            Step::Join(join) => self.inputs[join.table].table.is_none(),
            _ => false,
        };
        let end = (start + usize::from(level.is_some())..self.steps.len()).find(stops);
        let end = end.unwrap_or(self.steps.len());
        let same = |span: &&Arc<Span>| {
            span.range == (start..end) && span.level.is_none() && level.is_none()
        };
        if let Some(span) = self.span.as_ref().filter(same) {
            return span.clone();
        }
        let split = match &level {
            Some(_) => None,
            None => split(&self.steps[start..end]).map(|at| start + at),
        };
        let span = Arc::new(Span {
            steps: self.steps.clone(),
            range: start..end,
            tables: self.inputs.iter().map(|i| i.table.clone()).collect(),
            level,
            split,
            schema: (end == self.steps.len()).then(|| self.schema.clone()),
            metrics: self.metrics.clone(),
        });
        self.span = Some(span.clone());
        span
    }

    /// What the rows after `span` count for.
    fn found_memory(&self, span: &Span) -> Arc<MemoryReservation> {
        match &span.schema {
            Some(_) => self.memory[1].clone(),
            None => self.held[1].clone(),
        }
    }

    fn found(&mut self, found: Found) -> Result<()> {
        self.spent += found.spent;
        if let Some(scan) = &mut self.scan {
            scan.read += found.read;
            scan.zones.extend(found.zones);
        }
        match self.span.as_ref().is_some_and(|span| span.schema.is_some()) {
            true => found.rows.into_iter().try_for_each(|rows| self.add(rows))?,
            false => self.waiting.extend(found.rows),
        }
        found.outcome
    }

    fn add(&mut self, mut batch: RecordBatch) -> Result<()> {
        if let Some(distinct) = &mut self.distinct {
            batch = distinct.new_rows(&batch)?;
        }
        if batch.num_rows() > 0 {
            self.next.push(batch.clone());
            self.out.push(batch)?;
        }
        Ok(())
    }
}

fn exhausted(error: &DataFusionError) -> bool {
    matches!(error.find_root(), DataFusionError::ResourcesExhausted(_))
}

/// Replace every recursive query whose term has only supported steps.
/// `joins`: also those with joins.
pub(super) fn rewrite(plan: Arc<dyn ExecutionPlan>, joins: bool) -> Result<Arc<dyn ExecutionPlan>> {
    let replaced = plan.transform_down(|plan| {
        if !plan.is::<RecursiveQueryExec>() {
            return Ok(Transformed::no(plan));
        }
        let exec = RecursionExec::try_new(&plan).filter(|e| joins || e.children.len() == 1);
        Ok(match exec {
            Some(exec) => Transformed::yes(Arc::new(exec) as Arc<dyn ExecutionPlan>),
            // DataFusion gives a new level to what is in it.
            None => Transformed::new(plan, false, TreeNodeRecursion::Jump),
        })
    })?;
    Ok(replaced.data)
}
