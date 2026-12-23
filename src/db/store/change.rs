//! `UPDATE` and `DELETE`: write the files anew that have rows to change.
//!
//! The statement first becomes a query for the places of these rows, and
//! their new values ([`Store::changes`]). [`ChangeExec`] runs it, copies each
//! file that has such rows with them changed, and commits the copies in place
//! of the files. Other files are not touched.
use super::{
    DataFile, FileId, Layout, Store, Stored, Table,
    read::{FILE, ROW, Rows, changed},
    write::write_file,
};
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
    execution::{SendableRecordBatchStream, TaskContext},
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
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, RecordBatch, UInt64Array, cast::AsArray, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt, stream};
use std::{
    collections::{HashMap, hash_map::Entry},
    fmt,
    sync::{Arc, Mutex},
};
use tokio::sync::mpsc;

impl Store {
    /// `plan` with every `UPDATE` and `DELETE` of a table of the database as a
    /// query for the changes whose rows go to a [`Change`].
    pub(super) fn changes(self: &Arc<Self>, plan: LogicalPlan) -> Result<LogicalPlan> {
        let plan = plan.transform_down(|node| {
            let LogicalPlan::Dml(dml) = node else {
                return Ok(Transformed::no(node));
            };
            let provider = source_as_provider(&dml.target)?;
            let Some(stored) = provider.downcast_ref::<Stored>() else {
                return Ok(Transformed::no(LogicalPlan::Dml(dml)));
            };
            let update = match dml.op {
                WriteOp::Delete => false,
                WriteOp::Update => true,
                _ => return Ok(Transformed::no(LogicalPlan::Dml(dml))),
            };
            self.writable()?;
            let (name, table) = (stored.name.clone(), stored.table.clone());
            let rows = provider_as_source(Arc::new(Rows::new(name.clone(), table.clone())));
            let input = Arc::unwrap_or_clone(dml.input);
            let (assigned, input) = match input {
                // One expression for each column.
                LogicalPlan::Projection(projection) if update => {
                    let fields = table.layout.schema.fields().iter();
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
            let mut exprs = vec![place(FILE), place(ROW)];
            // A parameter's value may have another type than its column.
            let assigned = assigned.into_iter().map(|(column, value)| {
                let field = table.layout.schema.field(column);
                let value = Cast::new(Box::new(value.unalias()), field.data_type().clone());
                (column, Expr::Cast(value).alias(field.name()))
            });
            let (columns, values): (Vec<_>, Vec<_>) = assigned.unzip();
            exprs.extend(values);
            let change = Change::new(name, table, update.then_some(columns), self.clone());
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
}

/// Whether `plan` changes rows of a table of the database.
pub(in crate::db) fn has_changes(plan: &LogicalPlan) -> Result<bool> {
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
    pub(super) name: String,
    pub(super) table: Arc<Table>,
    /// The columns that get new values, or None to delete the rows.
    pub(super) columns: Option<Vec<usize>>,
    store: Arc<Store>,
    schema: SchemaRef,
}

impl Change {
    fn new(
        name: String,
        table: Arc<Table>,
        columns: Option<Vec<usize>>,
        store: Arc<Store>,
    ) -> Self {
        let mut fields = vec![
            Arc::new(Field::new(FILE, DataType::UInt64, false)),
            Arc::new(Field::new(ROW, DataType::UInt64, false)),
        ];
        for &column in columns.iter().flatten() {
            fields.push(table.layout.schema.fields()[column].clone());
        }
        Self {
            name,
            table,
            columns,
            store,
            schema: Arc::new(Schema::new(fields)),
        }
    }

    /// The same for another version of the table.
    pub(super) fn of(&self, table: Arc<Table>) -> Self {
        Self {
            table,
            ..self.clone()
        }
    }
}

impl fmt::Debug for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Change")
            .field("name", &self.name)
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
        self.store.writable()?;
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
        let Change { name, columns, .. } = &self.change;
        let Some(columns) = columns else {
            return write!(f, "ChangeExec: delete from {name}");
        };
        let fields = self.change.table.layout.schema.fields();
        let columns: Vec<_> = columns.iter().map(|&c| fields[c].name().as_str()).collect();
        write!(
            f,
            "ChangeExec: update {name}, columns=[{}]",
            columns.join(", ")
        )
    }
}

/// Column `index` of the input: 0 is the file, 1 the row.
fn place(index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Place::new([FILE, ROW][index], index))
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
    // Updates of one file come together, in its order.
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
        self.change.store.writable()?;
        let inputs = (0..self.input.output_partitioning().partition_count())
            .map(|partition| self.input.execute(partition, context.clone()))
            .collect::<Result<Vec<_>>>()?;
        let (change, schema) = (self.change.clone(), self.schema());
        let count = {
            let schema = schema.clone();
            async move {
                let rows = change.run(inputs, &context).await?;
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

/// What takes the place of a file; None if no row is left.
type Copy = (FileId, Option<Arc<DataFile>>);

/// `tasks`' results. All of them stop when this is dropped.
async fn joined<T: Send + 'static>(
    tasks: impl IntoIterator<Item = SpawnedTask<Result<T>>>,
) -> Result<Vec<T>> {
    let mut results = Vec::new();
    for task in tasks.into_iter().collect::<Vec<_>>() {
        let result = task.join().await;
        results.push(result.map_err(|e| DataFusionError::External(Box::new(e)))??);
    }
    Ok(results)
}

impl Change {
    async fn run(
        self,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let (count, copies) = match &self.columns {
            Some(_) => self.update(inputs, context).await?,
            None => self.delete(inputs, context).await?,
        };
        if copies.is_empty() {
            return Ok(0);
        }
        self.store
            .replace(&self.name, self.table.id, copies)
            .await?;
        Ok(count)
    }

    fn file(&self, number: u64) -> Result<&Arc<DataFile>> {
        let files = &self.table.files;
        match files.binary_search_by_key(&number, |f| f.id.number) {
            Ok(at) => Ok(&files[at]),
            Err(_) => internal_err!("a row of file {number}, which the table does not have"),
        }
    }

    async fn delete(
        &self,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<(u64, Vec<Copy>)> {
        // The rows to delete in each file, as bits.
        let marks: Arc<Mutex<HashMap<u64, Marks>>> = Arc::default();
        joined(inputs.into_iter().map(|mut input| {
            let (change, marks) = (self.clone(), marks.clone());
            SpawnedTask::spawn(async move {
                while let Some(batch) = input.try_next().await? {
                    let column = |c: usize| batch.column(c).as_primitive::<UInt64Type>().values();
                    let (files, rows) = (column(0), column(1));
                    let mut marks = marks.lock().unwrap();
                    let mut at = 0;
                    while at < files.len() {
                        let number = files[at];
                        let end = at + files[at..].iter().take_while(|f| **f == number).count();
                        let marks = match marks.entry(number) {
                            Entry::Occupied(marks) => marks.into_mut(),
                            Entry::Vacant(place) => {
                                let words = change.file(number)?.rows.div_ceil(64);
                                let words = vec![0; words as usize];
                                place.insert(Marks { words, count: 0 })
                            }
                        };
                        rows[at..end].iter().for_each(|&row| marks.set(row));
                        at = end;
                    }
                }
                Ok(())
            })
        }))
        .await?;
        let marks = std::mem::take(&mut *marks.lock().unwrap());
        let count = marks.values().map(|m| m.count).sum();
        let first = self.store.numbers(marks.len() as u64);
        let copies = marks
            .into_iter()
            .zip(first..)
            .map(|((number, marks), revision)| {
                let (change, context) = (self.clone(), context.clone());
                async move {
                    let file = change.file(number)?.clone();
                    let id = file.id;
                    if marks.count == file.rows {
                        return Ok((id, None));
                    }
                    let layout = change.table.layout.clone();
                    let schema = layout.stored_schema();
                    let rows = changed(file, layout.clone(), schema, move |first, batch| {
                        let kept: BooleanArray = (first..first + batch.num_rows() as u64)
                            .map(|row| Some(!marks.has(row)))
                            .collect();
                        Ok(filter_record_batch(&batch, &kept)?)
                    });
                    let copy = change.store.file(FileId { number, revision });
                    let task = SpawnedTask::spawn(async move {
                        write_file(copy, &layout, rows, false, &context).await
                    });
                    let copy = joined([task]).await?.pop().flatten();
                    Ok::<Copy, DataFusionError>((id, copy))
                }
            });
        let threads = context.session_config().target_partitions();
        let copies = stream::iter(copies).buffer_unordered(threads);
        Ok((count, copies.try_collect().await?))
    }

    async fn update(
        &self,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<(u64, Vec<Copy>)> {
        let parts = joined(inputs.into_iter().map(|input| {
            let (change, context) = (self.clone(), context.clone());
            SpawnedTask::spawn(async move {
                let mut updates = Updates {
                    input,
                    ready: None,
                    count: 0,
                };
                let mut copies = Vec::new();
                while let Some(number) = updates.file().await? {
                    let file = change.file(number)?.clone();
                    let revision = change.store.numbers(1);
                    let copy = change.store.file(FileId { number, revision });
                    let layout = change.table.layout.clone();
                    let (send, receive) = mpsc::channel(2);
                    let rows = stream::unfold(receive, |mut receive| async {
                        Some((receive.recv().await?, receive))
                    });
                    let schema = layout.stored_schema();
                    let rows = Box::pin(RecordBatchStreamAdapter::new(schema, rows));
                    let write = write_file(copy, &layout, rows, false, &context);
                    let id = file.id;
                    let read = change.updated(file, &mut updates, send);
                    let ((), copy) = futures::try_join!(read, write)?;
                    copies.push((id, copy));
                }
                Ok((updates.count, copies))
            })
        }))
        .await?;
        let count = parts.iter().map(|(count, _)| count).sum();
        Ok((
            count,
            parts.into_iter().flat_map(|(_, copies)| copies).collect(),
        ))
    }

    /// Send the rows of `file` with the updates that `updates` has for it.
    async fn updated(
        &self,
        file: Arc<DataFile>,
        updates: &mut Updates,
        send: mpsc::Sender<Result<RecordBatch>>,
    ) -> Result<()> {
        let columns = self.columns.as_deref().unwrap_or_default();
        let number = file.id.number;
        let layout: Arc<Layout> = self.table.layout.clone();
        let schema = layout.stored_schema();
        let mut rows = changed(file, layout, schema, |_, batch| Ok(batch));
        let mut first = 0;
        while let Some(batch) = rows.try_next().await? {
            let end = first + batch.num_rows() as u64;
            let found = updates.before(number, end).await?;
            let batch = match found.is_empty() {
                true => batch,
                false => {
                    // Where each value comes from: the file, or an update.
                    let mut from: Vec<(usize, usize)> =
                        (0..batch.num_rows()).map(|row| (0, row)).collect();
                    for (part, update) in found.iter().enumerate() {
                        let places = update.column(1).as_primitive::<UInt64Type>().values();
                        for (at, place) in places.iter().enumerate() {
                            from[(place - first) as usize] = (part + 1, at);
                        }
                    }
                    let mut arrays = batch.columns().to_vec();
                    for (value, &column) in columns.iter().enumerate() {
                        let mut values: Vec<&dyn Array> = vec![batch.column(column).as_ref()];
                        values.extend(found.iter().map(|u| u.column(value + 2).as_ref()));
                        let merged: ArrayRef = interleave(&values, &from)?;
                        arrays[column] = merged;
                    }
                    RecordBatch::try_new(batch.schema(), arrays)?
                }
            };
            first = end;
            if send.send(Ok(batch)).await.is_err() {
                // The writer failed and says why.
                break;
            }
        }
        Ok(())
    }
}

/// Rows of a file.
struct Marks {
    words: Vec<u64>,
    count: u64,
}

impl Marks {
    fn set(&mut self, row: u64) {
        let (word, bit) = (&mut self.words[row as usize / 64], 1 << (row % 64));
        self.count += u64::from(*word & bit == 0);
        *word |= bit;
    }
    fn has(&self, row: u64) -> bool {
        self.words[row as usize / 64] & (1 << (row % 64)) != 0
    }
}

/// Updates by file and row.
struct Updates {
    input: SendableRecordBatchStream,
    /// What of the last batch is left; not empty.
    ready: Option<RecordBatch>,
    /// How many were handed out.
    count: u64,
}

impl Updates {
    /// The file of the next update.
    async fn file(&mut self) -> Result<Option<u64>> {
        while self.ready.is_none() {
            let Some(batch) = self.input.try_next().await? else {
                return Ok(None);
            };
            self.ready = Some(batch).filter(|b| b.num_rows() > 0);
        }
        let ready = self.ready.as_ref().unwrap();
        Ok(Some(ready.column(0).as_primitive::<UInt64Type>().value(0)))
    }

    /// The next updates of rows of file `number` before `end`.
    async fn before(&mut self, number: u64, end: u64) -> Result<Vec<RecordBatch>> {
        let mut found = Vec::new();
        while self.file().await? == Some(number) {
            let ready = self.ready.take().unwrap();
            let column = |c: usize| ready.column(c).as_primitive::<UInt64Type>().values();
            let same = column(0).partition_point(|&file| file <= number);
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

/// The rows to change of a statement that was planned for an older version.
pub(super) fn current(
    node: LogicalPlan,
    table: impl Fn(&str, u64) -> Result<Arc<Table>>,
) -> Result<Transformed<LogicalPlan>> {
    match node {
        LogicalPlan::TableScan(mut scan) => {
            let provider = source_as_provider(&scan.source)?;
            let Some(rows) = provider.downcast_ref::<Rows>() else {
                return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
            };
            let now = table(&rows.name, rows.table.id)?;
            scan.source = provider_as_source(Arc::new(Rows::new(rows.name.clone(), now)));
            Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
        }
        LogicalPlan::Dml(mut dml) => {
            let provider = source_as_provider(&dml.target)?;
            let Some(change) = provider.downcast_ref::<Change>() else {
                return Ok(Transformed::no(LogicalPlan::Dml(dml)));
            };
            let now = table(&change.name, change.table.id)?;
            dml.target = provider_as_source(Arc::new(change.of(now)));
            Ok(Transformed::yes(LogicalPlan::Dml(dml)))
        }
        node => Ok(Transformed::no(node)),
    }
}
