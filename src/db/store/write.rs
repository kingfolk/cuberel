//! The plan node that writes rows to files and commits them.
use super::{DataFile, FileId, Layout, Store, Table, Target, Version, merge_files, step, url};
use ::datafusion::{
    common::{
        config::TableParquetOptions, exec_err, internal_err, runtime::SpawnedTask,
        tree_node::TreeNodeRecursion,
    },
    datasource::{
        file_format::parquet::ParquetSink,
        physical_plan::{FileGroup, FileOutputMode, FileSinkConfig},
        sink::DataSink,
    },
    error::{DataFusionError, Result},
    execution::{SendableRecordBatchStream, TaskContext},
    logical_expr::dml::InsertOp,
    physical_expr::{
        Distribution, EquivalenceProperties, LexRequirement, OrderingRequirements, Partitioning,
        PhysicalExpr,
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        execute_input_stream,
        execution_plan::{EmissionType, SchedulingType},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, stream};
use std::{fmt, sync::Arc};

/// Rows of a row group: enough to compress well, few enough that reading a
/// table keeps all threads busy.
pub(super) const GROUP_ROWS: usize = 256 * 1024;

/// What happens to the rows.
#[derive(Clone)]
pub(super) struct Insertion {
    pub(super) store: Arc<Store>,
    pub(super) name: String,
    /// Its files get the names of the columns from here.
    pub(super) layout: Arc<Layout>,
    pub(super) id: u64,
    pub(super) target: Target,
    /// They replace those that the table has.
    pub(super) overwrite: bool,
}

/// Writes each partition of its input to a file of its own, at the same time,
/// then commits all of them. The rows of the table keep the order of the
/// partitions, as far as the input has one.
pub(super) struct WriteExec {
    input: Arc<dyn ExecutionPlan>,
    insertion: Insertion,
    /// The order that the statement asks for.
    order: Option<LexRequirement>,
    properties: Arc<PlanProperties>,
}

impl WriteExec {
    pub(super) fn new(input: Arc<dyn ExecutionPlan>, insertion: Insertion) -> Self {
        let order = input.output_ordering().cloned().map(LexRequirement::from);
        Self::ordered(input, insertion, order)
    }

    fn ordered(
        input: Arc<dyn ExecutionPlan>,
        insertion: Insertion,
        order: Option<LexRequirement>,
    ) -> Self {
        let count = Field::new("count", DataType::UInt64, false);
        let count = Arc::new(Schema::new(vec![count]));
        let properties = PlanProperties::new(
            EquivalenceProperties::new(count),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            input.boundedness(),
        )
        .with_scheduling_type(SchedulingType::Cooperative);
        Self {
            input,
            insertion,
            order,
            properties: Arc::new(properties),
        }
    }
}

impl fmt::Debug for WriteExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_as(DisplayFormatType::Default, f)
    }
}

impl DisplayAs for WriteExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WriteExec: table={}", self.insertion.name)
    }
}

impl ExecutionPlan for WriteExec {
    fn name(&self) -> &str {
        "WriteExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![match self.order {
            Some(_) => Distribution::SinglePartition,
            None => Distribution::UnspecifiedDistribution,
        }]
    }
    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![self.order.clone().map(OrderingRequirements::from)]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // Rows that are handed out in turns lose their order.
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
            (Some(input), true) => Ok(Arc::new(Self::ordered(
                input,
                self.insertion.clone(),
                self.order.clone(),
            ))),
            _ => internal_err!("WriteExec needs one child"),
        }
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("WriteExec has one partition");
        }
        self.insertion.store.writable()?;
        let partitions = self.input.output_partitioning().partition_count();
        let inputs = (0..partitions)
            .map(|partition| {
                let schema = self.insertion.layout.schema.clone();
                execute_input_stream(self.input.clone(), schema, partition, context.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        let (insertion, schema) = (self.insertion.clone(), self.schema());
        let count = {
            let schema = schema.clone();
            async move {
                let rows = insertion.run(inputs, &context).await?;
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

impl Insertion {
    async fn run(
        self,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let alone = inputs.len() == 1;
        // One for each partition, and one after it for a merged file that
        // starts with its rows.
        let first = self.store.numbers(2 * inputs.len() as u64);
        let tasks: Vec<_> = inputs
            .into_iter()
            .zip((first..).step_by(2))
            .map(|(rows, number)| {
                let file = self.store.file(FileId::new(number));
                let (insertion, context) = (self.clone(), context.clone());
                // Dropped with the statement, which stops all of them.
                SpawnedTask::spawn(async move {
                    write_file(file, &insertion.layout, rows, alone, &context).await
                })
            })
            .collect();
        let mut files = Vec::new();
        for task in tasks {
            let file = task
                .join()
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))??;
            files.extend(file);
        }
        let files = self.tidy(files).await?;
        let count = files.iter().map(|f| f.rows).sum();
        let adds = matches!(self.target, Target::Existing) && !self.overwrite;
        if adds && files.is_empty() {
            return Ok(0);
        }
        let store = &self.store;
        store
            .commit(|version| self.change(version, files).map(|()| true))
            .await?;
        if let Target::Create { replace: true, .. } = self.target {
            store.session.lock().unwrap().remove(&self.name);
        }
        if adds {
            // The rows are safe; a merge that fails is tried again later.
            let _ = store.merge(&self.name, self.id).await;
        }
        Ok(count)
    }

    /// `files` without small ones next to each other: a few rows in many
    /// partitions are not worth as many files.
    async fn tidy(&self, files: Vec<Arc<DataFile>>) -> Result<Vec<Arc<DataFile>>> {
        let mut tidy = Vec::new();
        let mut files = files.into_iter().peekable();
        while let Some(file) = files.next() {
            let mut rows = file.rows;
            let mut run = vec![file];
            while let Some(next) = files.next_if(|f| rows + f.rows <= GROUP_ROWS as u64) {
                rows += next.rows;
                run.push(next);
            }
            tidy.push(match run.len() {
                1 => run.pop().unwrap(),
                _ => {
                    let into = self.store.file(FileId::new(run[0].id.number + 1));
                    merge_files(into, run, self.layout.clone()).await?
                }
            });
        }
        Ok(tidy)
    }

    fn change(&self, version: &mut Version, new: Vec<Arc<DataFile>>) -> Result<()> {
        let columns = &self.store.columns;
        let name = &self.name;
        let (files, before) = match self.target {
            Target::Existing => {
                let now = version.tables.get(name).filter(|t| t.id == self.id);
                let Some(now) = now.cloned() else {
                    return exec_err!("table '{name}' was dropped, replaced or altered meanwhile");
                };
                let mut files = match self.overwrite {
                    true => Vec::new(),
                    false => now.files.clone(),
                };
                files.extend(new);
                (files, Some(now))
            }
            Target::Create { replace, keep } => {
                if version.views.contains_key(name) {
                    return exec_err!("there is a view named '{name}'");
                }
                if self.store.session.lock().unwrap().contains_key(name)
                    || version.tables.contains_key(name)
                {
                    if keep {
                        return Ok(());
                    }
                    if !replace {
                        return exec_err!("Table '{name}' already exists");
                    }
                }
                (new, None)
            }
        };
        let layout = self.layout.clone();
        let table = Table::new(self.id, layout, files, columns, before.as_deref())?;
        version.tables.insert(name.clone(), table);
        Ok(())
    }
}

/// Write `rows` to `file`, unless there are none.
pub(super) async fn write_file(
    file: DataFile,
    layout: &Layout,
    rows: SendableRecordBatchStream,
    alone: bool,
    context: &Arc<TaskContext>,
) -> Result<Option<Arc<DataFile>>> {
    step();
    let schema = layout.stored_schema();
    let rows: SendableRecordBatchStream = match rows.schema() == schema {
        true => rows,
        // Only the names differ.
        false => {
            let to = schema.clone();
            let named = move |batch: RecordBatch| {
                Ok(RecordBatch::try_new(to.clone(), batch.columns().to_vec())?)
            };
            let rows = rows.map(move |batch| batch.and_then(&named));
            Box::pin(RecordBatchStreamAdapter::new(schema.clone(), rows))
        }
    };
    let url = url(&file.path)?;
    let config = FileSinkConfig {
        original_url: String::new(),
        object_store_url: url.object_store(),
        file_group: FileGroup::default(),
        table_paths: vec![url],
        output_schema: schema,
        table_partition_cols: Vec::new(),
        insert_op: InsertOp::Append,
        keep_partition_by_columns: false,
        file_extension: "parquet".into(),
        file_output_mode: FileOutputMode::SingleFile,
    };
    let mut options = TableParquetOptions::new();
    options.global = context.session_config().options().execution.parquet.clone();
    options.global.max_row_group_size = GROUP_ROWS;
    // Otherwise the partitions already keep the threads busy.
    options.global.allow_single_file_parallelism &= alone;
    match ParquetSink::new(config, options)
        .write_all(rows, context)
        .await?
    {
        0 => Ok(None),
        rows => Ok(Some(file.finish(rows).await?)),
    }
}
