//! Reads the rows of files in their order, with their place in the table.
use super::{DataFile, Layout, Table, blocking};
use ::datafusion::{
    catalog::{Session, TableProvider},
    common::{internal_err, tree_node::TreeNodeRecursion},
    error::Result,
    execution::{SendableRecordBatchStream, TaskContext},
    logical_expr::{Expr, TableType},
    parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder},
    physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        empty::EmptyExec,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchReceiverStream,
    },
};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions, UInt64Array, new_null_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use std::{fmt, fs, io, sync::Arc};

/// The number of the file that a row is in.
pub(super) const FILE: &str = "cuberel file";
/// The place of a row in its file.
pub(super) const ROW: &str = "cuberel row";

/// Columns `columns` of `file`, in batches: all of it, or the given row groups.
pub(super) fn batches(
    file: &DataFile,
    layout: &Layout,
    columns: &[usize],
    groups: Option<Vec<usize>>,
) -> Result<impl Iterator<Item = Result<RecordBatch>> + use<>> {
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&file.path)?)?;
    if let Some(groups) = groups {
        reader = reader.with_row_groups(groups);
    }
    let schema = Arc::new(layout.stored_schema().project(columns)?);
    let found: Vec<Option<usize>> = (schema.fields().iter())
        .map(|field| reader.schema().index_of(field.name()).ok())
        .collect();
    let mask = ProjectionMask::roots(reader.parquet_schema(), found.iter().flatten().copied());
    let reader = reader.with_projection(mask).build()?;
    Ok(reader.map(move |batch| {
        let batch = batch?;
        let rows = batch.num_rows();
        let arrays = schema.fields().iter().map(|field| {
            let column = batch.column_by_name(field.name());
            column.map_or_else(|| new_null_array(field.data_type(), rows), ArrayRef::clone)
        });
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let arrays = arrays.collect();
        Ok(RecordBatch::try_new_with_options(
            schema.clone(),
            arrays,
            &options,
        )?)
    }))
}

/// All rows of `file` after `change`, which gets the place of their first one,
/// read on a thread that may wait for the disk. `change` gets them with the
/// names that files of `layout` have, and makes rows of `schema`.
pub(super) fn changed(
    file: Arc<DataFile>,
    layout: Arc<Layout>,
    schema: SchemaRef,
    change: impl Fn(u64, RecordBatch) -> Result<RecordBatch> + Send + 'static,
) -> SendableRecordBatchStream {
    let mut stream = RecordBatchReceiverStream::builder(schema, 2);
    let send = stream.tx();
    stream.spawn_blocking(move || {
        let columns: Vec<usize> = (0..layout.stored.len()).collect();
        let mut first = 0;
        for batch in batches(&file, &layout, &columns, None)? {
            let batch = batch?;
            let rows = batch.num_rows() as u64;
            if send.blocking_send(change(first, batch)).is_err() {
                break;
            }
            first += rows;
        }
        Ok(())
    });
    stream.build()
}

/// A table with the place of each row as two more columns.
pub(super) struct Rows {
    pub(super) name: String,
    pub(super) table: Arc<Table>,
    schema: SchemaRef,
}

impl Rows {
    pub(super) fn new(name: String, table: Arc<Table>) -> Self {
        let mut fields = table.layout.schema.fields().to_vec();
        fields.extend([FILE, ROW].map(|name| Arc::new(Field::new(name, DataType::UInt64, false))));
        let schema = Arc::new(Schema::new(fields));
        Self {
            name,
            table,
            schema,
        }
    }
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rows")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

#[async_trait::async_trait]
impl TableProvider for Rows {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _: &[Expr],
        _: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let columns = match projection {
            Some(projection) => projection.clone(),
            None => (0..self.schema.fields().len()).collect(),
        };
        let schema = Arc::new(self.schema.project(&columns)?);
        let files = self.table.files.clone();
        let groups = blocking(move || {
            let mut groups = Vec::new();
            for file in files {
                let reader = fs::File::open(&file.path)?;
                let reader =
                    ParquetRecordBatchReaderBuilder::try_new(reader).map_err(io::Error::other)?;
                let mut first = 0;
                for (group, metadata) in reader.metadata().row_groups().iter().enumerate() {
                    let rows = metadata.num_rows() as u64;
                    groups.push(Group {
                        file: file.clone(),
                        group,
                        first,
                        rows,
                    });
                    first += rows;
                }
            }
            Ok(groups)
        })
        .await?;
        let total: u64 = groups.iter().map(|g| g.rows).sum();
        if total == 0 {
            return Ok(Arc::new(EmptyExec::new(schema)));
        }
        // Neighbors stay together.
        let share = total.div_ceil(state.config().target_partitions() as u64);
        let mut partitions = vec![Vec::new()];
        let mut held = 0;
        for group in groups {
            if held >= share {
                partitions.push(Vec::new());
                held = 0;
            }
            held += group.rows;
            partitions.last_mut().unwrap().push(group);
        }
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::UnknownPartitioning(partitions.len()),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Ok(Arc::new(RowsExec {
            layout: self.table.layout.clone(),
            name: self.name.clone(),
            columns,
            schema,
            partitions,
            properties: Arc::new(properties),
        }))
    }
}

/// One row group.
#[derive(Clone)]
struct Group {
    file: Arc<DataFile>,
    group: usize,
    /// The place of its first row in the file.
    first: u64,
    rows: u64,
}

/// Reads a [`Rows`].
struct RowsExec {
    name: String,
    layout: Arc<Layout>,
    /// Of the schema of [`Rows`].
    columns: Vec<usize>,
    schema: SchemaRef,
    partitions: Vec<Vec<Group>>,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for RowsExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_as(DisplayFormatType::Default, f)
    }
}

impl DisplayAs for RowsExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RowsExec: table={}", self.name)
    }
}

impl ExecutionPlan for RowsExec {
    fn name(&self) -> &str {
        "RowsExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match children.is_empty() {
            true => Ok(self),
            false => internal_err!("RowsExec has no children"),
        }
    }
    fn execute(&self, partition: usize, _: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let groups = self.partitions[partition].clone();
        let (layout, schema) = (self.layout.clone(), self.schema.clone());
        let columns = self.columns.clone();
        let mut stream = RecordBatchReceiverStream::builder(schema.clone(), 2);
        let send = stream.tx();
        stream.spawn_blocking(move || {
            let width = layout.schema.fields().len();
            let stored: Vec<usize> = columns.iter().copied().filter(|c| *c < width).collect();
            for group in groups {
                let mut first = group.first;
                for batch in batches(&group.file, &layout, &stored, Some(vec![group.group]))? {
                    let batch = batch?;
                    let rows = batch.num_rows();
                    let mut found = batch.columns().iter();
                    let arrays = columns.iter().map(|&column| -> ArrayRef {
                        if column < width {
                            found.next().unwrap().clone()
                        } else if column == width {
                            Arc::new(UInt64Array::from_value(group.file.id.number, rows))
                        } else {
                            Arc::new(UInt64Array::from_iter_values(first..first + rows as u64))
                        }
                    });
                    let options = RecordBatchOptions::new().with_row_count(Some(rows));
                    let arrays = arrays.collect();
                    let batch =
                        RecordBatch::try_new_with_options(schema.clone(), arrays, &options)?;
                    if send.blocking_send(Ok(batch)).is_err() {
                        return Ok(());
                    }
                    first += rows as u64;
                }
            }
            Ok(())
        });
        Ok(stream.build())
    }
}
