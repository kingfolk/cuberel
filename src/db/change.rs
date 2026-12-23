//! `UPDATE` and `DELETE` as queries.
//!
//! DataFusion hands them to a table as a list of conditions, and leaves out
//! those it does not know: one that is never true, `LIMIT`, and most with
//! subqueries. Its table in memory then changes too many rows, already while
//! the statement is planned, and stays half changed after an error.
//!
//! Here the statement becomes a query for the places of the rows to change,
//! and their new values ([`changes`]). [`ChangeExec`] runs it and hands the
//! result to the table ([`Editable`]), which takes over all of it or nothing.
use ::datafusion::{
    arrow::compute::{filter_record_batch, interleave},
    catalog::{Session, TableProvider},
    common::{
        Column, internal_err, not_impl_err,
        runtime::SpawnedTask,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{provider_as_source, source_as_provider},
    error::{DataFusionError, Result},
    execution::{SendableRecordBatchStream, TaskContext, context::QueryPlanner},
    logical_expr::{
        Cast, DmlStatement, Expr, Filter, Limit, LogicalPlan, LogicalPlanBuilder, SubqueryAlias,
        TableSource, TableType, WriteOp, dml::InsertOp,
    },
    physical_expr::{
        Distribution, EquivalenceProperties, LexOrdering, OrderingRequirements, Partitioning,
        PhysicalExpr, PhysicalSortExpr, expressions::Column as Place,
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        execution_plan::{EmissionType, SchedulingType},
        stream::RecordBatchStreamAdapter,
    },
    physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner},
};
use arrow_array::{
    Array, BooleanArray, RecordBatch, UInt64Array, cast::AsArray, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::{TryStreamExt, stream};
use std::{
    any::Any,
    collections::{HashMap, hash_map::Entry},
    fmt,
    sync::Arc,
};

/// The number of the part of a table that a row is in: a file or a batch.
pub(super) const PART: &str = "cuberel part";
/// The place of a row in its part.
pub(super) const ROW: &str = "cuberel row";

/// `fields` and the place of a row.
pub(super) fn with_place(fields: &SchemaRef) -> SchemaRef {
    let mut fields = fields.fields().to_vec();
    fields.extend(places());
    Arc::new(Schema::new(fields))
}

fn places() -> [Arc<Field>; 2] {
    [PART, ROW].map(|name| Arc::new(Field::new(name, DataType::UInt64, false)))
}

/// A table whose rows can change.
#[async_trait::async_trait]
pub(super) trait Editable: Any + Send + Sync {
    fn name(&self) -> &str;
    fn schema(&self) -> SchemaRef;
    /// The rows of [`with_place`].
    fn rows(&self) -> Arc<dyn TableProvider>;
    /// Fail if the table cannot be written.
    fn writable(&self) -> Result<()>;
    /// Delete the rows whose places `inputs` have, in any order.
    async fn delete(
        self: Arc<Self>,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<u64>;
    /// Give `columns` new values, which follow the places. Each input has all
    /// changes of a part, and has them in order.
    async fn update(
        self: Arc<Self>,
        columns: Vec<usize>,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<u64>;
}

/// `plan` with every `UPDATE` and `DELETE` as a query for the changes whose
/// rows go to a [`Change`]. `target` finds the table of a name behind a
/// provider.
pub(super) fn changes(
    plan: LogicalPlan,
    target: impl Fn(&str, &Arc<dyn TableProvider>) -> Option<Arc<dyn Editable>>,
) -> Result<LogicalPlan> {
    let plan = plan.transform_down(|node| {
            let LogicalPlan::Dml(dml) = node else {
                return Ok(Transformed::no(node));
            };
            let update = match dml.op {
                WriteOp::Delete => false,
                WriteOp::Update => true,
                _ => return Ok(Transformed::no(LogicalPlan::Dml(dml))),
            };
            let provider = source_as_provider(&dml.target)?;
            let Some(target) = target(dml.table_name.table(), &provider) else {
                let what = if update { "UPDATE" } else { "DELETE" };
                return not_impl_err!("{what} of '{}'", dml.table_name);
            };
            target.writable()?;
            let schema = target.schema();
            let rows = provider_as_source(target.rows());
            let input = Arc::unwrap_or_clone(dml.input);
            let (assigned, input) = match input {
                // One expression for each column.
                LogicalPlan::Projection(projection) if update => {
                    let fields = schema.fields().iter();
                    let assigned = projection.expr.into_iter().zip(fields).enumerate();
                    let assigned = assigned.filter(|(_, (expr, field))| {
                        !matches!(expr.clone().unalias(), Expr::Column(c) if c.name == *field.name())
                    });
                    let assigned: Vec<_> =
                        assigned.map(|(column, (expr, _))| (column, expr)).collect();
                    (assigned, Arc::unwrap_or_clone(projection.input))
                }
                _ if update => return internal_err!("unknown plan of an UPDATE"),
                input => (vec![], input),
            };
            let input = with_places(input, &rows)?;
            let place = |name: &str| {
                let (qualifier, field) = input
                    .schema()
                    .iter()
                    .find(|(_, field)| field.name() == name)
                    .expect("the scan has it");
                Expr::Column(Column::new(qualifier.cloned(), field.name()))
            };
            let mut exprs = vec![place(PART), place(ROW)];
            // A parameter's value may have another type than its column.
            let assigned = assigned.into_iter().map(|(column, value)| {
                let field = schema.field(column);
                let value = Cast::new(Box::new(value.unalias()), field.data_type().clone());
                (column, Expr::Cast(value).alias(field.name()))
            });
            let (columns, values): (Vec<_>, Vec<_>) = assigned.unzip();
            exprs.extend(values);
            let change = Change::new(target, update.then_some(columns));
            let input = LogicalPlanBuilder::from(input).project(exprs)?.build()?;
            Ok(Transformed::yes(LogicalPlan::Dml(DmlStatement::new(
                dml.table_name,
                provider_as_source(Arc::new(change)),
                WriteOp::Insert(InsertOp::Append),
                Arc::new(input),
            ))))
        })?;
    Ok(plan.data)
}

/// Plans everything but `UPDATE` and `DELETE` that did not go through
/// [`changes`], which DataFusion would carry out wrongly.
#[derive(Debug)]
pub(super) struct Planner;

#[async_trait::async_trait]
impl QueryPlanner for Planner {
    async fn create_physical_plan(
        &self,
        plan: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let wrong = plan.exists(|node| {
            Ok(matches!(node, LogicalPlan::Dml(dml)
                if matches!(dml.op, WriteOp::Update | WriteOp::Delete)))
        })?;
        if wrong {
            return not_impl_err!("UPDATE and DELETE outside of Connection::sql");
        }
        DefaultPhysicalPlanner::default()
            .create_physical_plan(plan, session)
            .await
    }
}

/// Whether `plan` has the changes of [`changes`].
pub(super) fn has_changes(plan: &LogicalPlan) -> Result<bool> {
    plan.exists(|node| {
        let LogicalPlan::Dml(dml) = node else {
            return Ok(false);
        };
        Ok(source_as_provider(&dml.target)?.is::<Change>())
    })
}

/// The rows that a statement changes, read from `rows` instead of the table.
fn with_places(plan: LogicalPlan, rows: &Arc<dyn TableSource>) -> Result<LogicalPlan> {
    let below = |input: Arc<LogicalPlan>| -> Result<Arc<LogicalPlan>> {
        Ok(Arc::new(with_places(Arc::unwrap_or_clone(input), rows)?))
    };
    match plan {
        LogicalPlan::TableScan(scan) => {
            LogicalPlanBuilder::scan(scan.table_name, rows.clone(), None)?.build()
        }
        LogicalPlan::Filter(filter) => Ok(LogicalPlan::Filter(Filter::try_new(
            filter.predicate,
            below(filter.input)?,
        )?)),
        LogicalPlan::SubqueryAlias(alias) => Ok(LogicalPlan::SubqueryAlias(
            SubqueryAlias::try_new(below(alias.input)?, alias.alias)?,
        )),
        LogicalPlan::Limit(limit) => Ok(LogicalPlan::Limit(Limit {
            skip: limit.skip,
            fetch: limit.fetch,
            input: below(limit.input)?,
        })),
        _ => not_impl_err!("UPDATE or DELETE of anything but one table"),
    }
}

/// Takes the places of the rows to delete, or to update with new values.
#[derive(Clone)]
pub(super) struct Change {
    pub(super) target: Arc<dyn Editable>,
    /// The columns that get new values, or None to delete the rows.
    columns: Option<Vec<usize>>,
    schema: SchemaRef,
}

impl Change {
    pub(super) fn new(target: Arc<dyn Editable>, columns: Option<Vec<usize>>) -> Self {
        let (schema, mut fields) = (target.schema(), places().to_vec());
        for &column in columns.iter().flatten() {
            fields.push(schema.fields()[column].clone());
        }
        Self {
            target,
            columns,
            schema: Arc::new(Schema::new(fields)),
        }
    }

    /// The same for another version of the table.
    pub(super) fn of(&self, target: Arc<dyn Editable>) -> Self {
        Self::new(target, self.columns.clone())
    }
}

impl fmt::Debug for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Change")
            .field("name", &self.target.name())
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

#[async_trait::async_trait]
impl TableProvider for Change {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn table_type(&self) -> TableType {
        TableType::Base
    }
    async fn scan(
        &self,
        _: &dyn Session,
        _: Option<&Vec<usize>>,
        _: &[Expr],
        _: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        internal_err!("changes are only written")
    }
    async fn insert_into(
        &self,
        _: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        _: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.target.writable()?;
        Ok(Arc::new(ChangeExec::new(input, self.clone())))
    }
}

struct ChangeExec {
    input: Arc<dyn ExecutionPlan>,
    change: Change,
    properties: Arc<PlanProperties>,
}

impl ChangeExec {
    fn new(input: Arc<dyn ExecutionPlan>, change: Change) -> Self {
        let count = Field::new("count", DataType::UInt64, false);
        let properties = PlanProperties::new(
            EquivalenceProperties::new(Arc::new(Schema::new(vec![count]))),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            input.boundedness(),
        )
        .with_scheduling_type(SchedulingType::Cooperative);
        Self {
            input,
            change,
            properties: Arc::new(properties),
        }
    }
}

impl fmt::Debug for ChangeExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_as(DisplayFormatType::Default, f)
    }
}

impl DisplayAs for ChangeExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.change.target.name();
        let Some(columns) = &self.change.columns else {
            return write!(f, "ChangeExec: delete from {name}");
        };
        let schema = self.change.target.schema();
        let fields = schema.fields();
        let columns: Vec<_> = columns.iter().map(|&c| fields[c].name().as_str()).collect();
        write!(
            f,
            "ChangeExec: update {name}, columns=[{}]",
            columns.join(", ")
        )
    }
}

/// Column `index` of the input: 0 is the part, 1 the row.
fn place(index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Place::new([PART, ROW][index], index))
}

impl ExecutionPlan for ChangeExec {
    fn name(&self) -> &str {
        "ChangeExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    // Updates of one part come together, in its order.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![match self.change.columns {
            Some(_) => Distribution::KeyPartitioned(vec![place(0)]),
            None => Distribution::UnspecifiedDistribution,
        }]
    }
    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        let order = [0, 1].map(|i| PhysicalSortExpr::new_default(place(i)));
        let order = LexOrdering::new(order).filter(|_| self.change.columns.is_some());
        vec![order.map(OrderingRequirements::from)]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match (children.pop(), children.is_empty()) {
            (Some(input), true) => Ok(Arc::new(Self::new(input, self.change.clone()))),
            _ => internal_err!("ChangeExec needs one child"),
        }
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("ChangeExec has one partition");
        }
        self.change.target.writable()?;
        let inputs = (0..self.input.output_partitioning().partition_count())
            .map(|partition| self.input.execute(partition, context.clone()))
            .collect::<Result<Vec<_>>>()?;
        let (change, schema) = (self.change.clone(), self.schema());
        let count = {
            let schema = schema.clone();
            async move {
                let Change {
                    target, columns, ..
                } = change;
                let rows = match columns {
                    Some(columns) => target.update(columns, inputs, &context).await?,
                    None => target.delete(inputs, &context).await?,
                };
                let rows = Arc::new(UInt64Array::from(vec![rows]));
                Ok(RecordBatch::try_new(schema, vec![rows])?)
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(count),
        )))
    }
}

/// `tasks`' results. All of them stop when this is dropped.
pub(super) async fn joined<T: Send + 'static>(
    tasks: impl IntoIterator<Item = SpawnedTask<Result<T>>>,
) -> Result<Vec<T>> {
    let mut results = Vec::new();
    for task in tasks.into_iter().collect::<Vec<_>>() {
        let result = task.join().await;
        results.push(result.map_err(|e| DataFusionError::External(Box::new(e)))??);
    }
    Ok(results)
}

/// Rows of a part.
pub(super) struct Marks {
    words: Vec<u64>,
    pub(super) count: u64,
}

impl Marks {
    pub(super) fn new(rows: u64) -> Self {
        Self {
            words: vec![0; rows.div_ceil(64) as usize],
            count: 0,
        }
    }
    fn add(&mut self, other: &Self) {
        for (word, more) in self.words.iter_mut().zip(&other.words) {
            *word |= more;
        }
        self.count = self.words.iter().map(|w| u64::from(w.count_ones())).sum();
    }
    fn set(&mut self, row: u64) {
        let (word, bit) = (&mut self.words[row as usize / 64], 1 << (row % 64));
        self.count += u64::from(*word & bit == 0);
        *word |= bit;
    }
    pub(super) fn has(&self, row: u64) -> bool {
        self.words[row as usize / 64] & (1 << (row % 64)) != 0
    }
}

/// Updates by part and row.
pub(super) struct Updates {
    input: SendableRecordBatchStream,
    /// What of the last batch is left; not empty.
    ready: Option<RecordBatch>,
    /// How many were handed out.
    pub(super) count: u64,
}

impl Updates {
    pub(super) fn new(input: SendableRecordBatchStream) -> Self {
        Self {
            input,
            ready: None,
            count: 0,
        }
    }

    /// The part of the next update.
    pub(super) async fn part(&mut self) -> Result<Option<u64>> {
        while self.ready.is_none() {
            let Some(batch) = self.input.try_next().await? else {
                return Ok(None);
            };
            self.ready = Some(batch).filter(|b| b.num_rows() > 0);
        }
        let ready = self.ready.as_ref().unwrap();
        Ok(Some(ready.column(0).as_primitive::<UInt64Type>().value(0)))
    }

    /// The next updates of rows of part `number` before `end`.
    pub(super) async fn before(&mut self, number: u64, end: u64) -> Result<Vec<RecordBatch>> {
        let mut found = Vec::new();
        while self.part().await? == Some(number) {
            let ready = self.ready.take().unwrap();
            let column = |c: usize| ready.column(c).as_primitive::<UInt64Type>().values();
            let same = column(0).partition_point(|&part| part <= number);
            let count = column(1)[..same].partition_point(|&row| row < end);
            if count > 0 {
                found.push(ready.slice(0, count));
                self.count += count as u64;
            }
            if count < ready.num_rows() {
                self.ready = Some(ready.slice(count, ready.num_rows() - count));
                break;
            }
        }
        Ok(found)
    }
}

/// The rows that `input` has places of, by part. `rows` tells how many a part
/// has.
pub(super) async fn marked(
    inputs: Vec<SendableRecordBatchStream>,
    rows: impl Fn(u64) -> Result<u64> + Clone + Send + 'static,
) -> Result<HashMap<u64, Marks>> {
    let found = joined(inputs.into_iter().map(|mut input| {
        let rows = rows.clone();
        SpawnedTask::spawn(async move {
            let mut found: HashMap<u64, Marks> = HashMap::new();
            while let Some(batch) = input.try_next().await? {
                let column = |c: usize| batch.column(c).as_primitive::<UInt64Type>().values();
                let (parts, places) = (column(0), column(1));
                let mut at = 0;
                while at < parts.len() {
                    let part = parts[at];
                    let end = at + parts[at..].iter().take_while(|p| **p == part).count();
                    let marks = match found.entry(part) {
                        Entry::Occupied(marks) => marks.into_mut(),
                        Entry::Vacant(place) => place.insert(Marks::new(rows(part)?)),
                    };
                    places[at..end].iter().for_each(|&row| marks.set(row));
                    at = end;
                }
            }
            Ok(found)
        })
    }))
    .await?;
    let mut all: HashMap<u64, Marks> = HashMap::new();
    for (part, marks) in found.into_iter().flatten() {
        match all.get_mut(&part) {
            Some(before) => before.add(&marks),
            None => drop(all.insert(part, marks)),
        }
    }
    Ok(all)
}

/// `batch`, whose first row has the place `first`, without the rows of `marks`.
pub(super) fn without(batch: &RecordBatch, first: u64, marks: &Marks) -> Result<RecordBatch> {
    let kept: BooleanArray = (first..first + batch.num_rows() as u64)
        .map(|row| Some(!marks.has(row)))
        .collect();
    Ok(filter_record_batch(batch, &kept)?)
}

/// `batch`, whose first row has the place `first`, with the new values that
/// `updates` have for `columns`.
pub(super) fn updated(
    batch: RecordBatch,
    first: u64,
    columns: &[usize],
    updates: &[RecordBatch],
) -> Result<RecordBatch> {
    if updates.is_empty() {
        return Ok(batch);
    }
    // Where each value comes from: the batch, or an update.
    let mut from: Vec<(usize, usize)> = (0..batch.num_rows()).map(|row| (0, row)).collect();
    for (part, update) in updates.iter().enumerate() {
        let places = update.column(1).as_primitive::<UInt64Type>().values();
        for (at, place) in places.iter().enumerate() {
            from[(place - first) as usize] = (part + 1, at);
        }
    }
    let mut arrays = batch.columns().to_vec();
    for (value, &column) in columns.iter().enumerate() {
        let mut values: Vec<&dyn Array> = vec![batch.column(column).as_ref()];
        values.extend(updates.iter().map(|u| u.column(value + 2).as_ref()));
        arrays[column] = interleave(&values, &from)?;
    }
    Ok(RecordBatch::try_new(batch.schema(), arrays)?)
}
