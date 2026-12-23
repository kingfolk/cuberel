//! Changes rows of a stored table: copies each file that has such rows with
//! them changed, and commits the copies in place of the files. Other files are
//! not touched.
use super::{
    DataFile, FileId, Store, Table,
    read::{Rows, changed},
    write::write_file,
};
use crate::db::change::{Change, Editable, Updates, joined, marked, updated, without};
use ::datafusion::{
    catalog::TableProvider,
    common::{internal_err, runtime::SpawnedTask, tree_node::Transformed},
    datasource::{provider_as_source, source_as_provider},
    error::{DataFusionError, Result},
    execution::{SendableRecordBatchStream, TaskContext},
    logical_expr::LogicalPlan,
    physical_plan::stream::RecordBatchStreamAdapter,
};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use futures::{StreamExt, TryStreamExt, stream};
use std::{any::Any, sync::Arc};
use tokio::sync::mpsc;

/// One version of a table.
#[derive(Clone)]
pub(super) struct Files {
    pub(super) store: Arc<Store>,
    pub(super) name: String,
    pub(super) table: Arc<Table>,
}

/// What takes the place of a file; None if no row is left.
type Copy = (FileId, Option<Arc<DataFile>>);

#[async_trait::async_trait]
impl Editable for Files {
    fn name(&self) -> &str {
        &self.name
    }
    fn schema(&self) -> SchemaRef {
        self.table.layout.schema.clone()
    }
    fn rows(&self) -> Arc<dyn TableProvider> {
        Arc::new(Rows::new(self.name.clone(), self.table.clone()))
    }
    fn writable(&self) -> Result<()> {
        self.store.writable()
    }

    async fn delete(
        self: Arc<Self>,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let files = self.clone();
        let marks = marked(inputs, move |number| Ok(files.file(number)?.rows)).await?;
        let count = marks.values().map(|m| m.count).sum();
        let first = self.store.numbers(marks.len() as u64);
        let copies = marks
            .into_iter()
            .zip(first..)
            .map(|((number, marks), revision)| {
                let (files, context) = (self.clone(), context.clone());
                async move {
                    let file = files.file(number)?.clone();
                    let id = file.id;
                    if marks.count == file.rows {
                        return Ok((id, None));
                    }
                    let layout = files.table.layout.clone();
                    let schema = layout.stored_schema();
                    let rows = changed(file, layout.clone(), schema, move |first, batch| {
                        without(&batch, first, &marks)
                    });
                    let copy = files.store.file(FileId { number, revision });
                    let task = SpawnedTask::spawn(async move {
                        write_file(copy, &layout, rows, false, &context).await
                    });
                    let copy = joined([task]).await?.pop().flatten();
                    Ok::<Copy, DataFusionError>((id, copy))
                }
            });
        let threads = context.session_config().target_partitions();
        let copies = stream::iter(copies).buffer_unordered(threads);
        self.commit(copies.try_collect().await?).await?;
        Ok(count)
    }

    async fn update(
        self: Arc<Self>,
        columns: Vec<usize>,
        inputs: Vec<SendableRecordBatchStream>,
        context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let columns = Arc::new(columns);
        let parts = joined(inputs.into_iter().map(|input| {
            let (files, context) = (self.clone(), context.clone());
            let columns = columns.clone();
            SpawnedTask::spawn(async move {
                let mut updates = Updates::new(input);
                let mut copies = Vec::new();
                while let Some(number) = updates.part().await? {
                    let file = files.file(number)?.clone();
                    let revision = files.store.numbers(1);
                    let copy = files.store.file(FileId { number, revision });
                    let layout = files.table.layout.clone();
                    let (send, receive) = mpsc::channel(2);
                    let rows = stream::unfold(receive, |mut receive| async {
                        Some((receive.recv().await?, receive))
                    });
                    let schema = layout.stored_schema();
                    let rows = Box::pin(RecordBatchStreamAdapter::new(schema, rows));
                    let write = write_file(copy, &layout, rows, false, &context);
                    let id = file.id;
                    let read = files.send(file, &columns, &mut updates, send);
                    let ((), copy) = futures::try_join!(read, write)?;
                    copies.push((id, copy));
                }
                Ok((updates.count, copies))
            })
        }))
        .await?;
        let count = parts.iter().map(|(count, _)| count).sum();
        self.commit(parts.into_iter().flat_map(|(_, copies)| copies).collect())
            .await?;
        Ok(count)
    }
}

impl Files {
    fn file(&self, number: u64) -> Result<&Arc<DataFile>> {
        let files = &self.table.files;
        match files.binary_search_by_key(&number, |f| f.id.number) {
            Ok(at) => Ok(&files[at]),
            Err(_) => internal_err!("a row of file {number}, which the table does not have"),
        }
    }

    async fn commit(&self, copies: Vec<Copy>) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        self.store.replace(&self.name, self.table.id, copies).await
    }

    /// Send the rows of `file` with the updates that `updates` has for it.
    async fn send(
        &self,
        file: Arc<DataFile>,
        columns: &[usize],
        updates: &mut Updates,
        send: mpsc::Sender<Result<RecordBatch>>,
    ) -> Result<()> {
        let number = file.id.number;
        let layout = self.table.layout.clone();
        let schema = layout.stored_schema();
        let mut rows = changed(file, layout, schema, |_, batch| Ok(batch));
        let mut first = 0;
        while let Some(batch) = rows.try_next().await? {
            let end = first + batch.num_rows() as u64;
            let found = updates.before(number, end).await?;
            let batch = updated(batch, first, columns, &found)?;
            first = end;
            if send.send(Ok(batch)).await.is_err() {
                // The writer failed and says why.
                break;
            }
        }
        Ok(())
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
            let target: &dyn Any = change.target.as_ref();
            let Some(files) = target.downcast_ref::<Files>() else {
                return Ok(Transformed::no(LogicalPlan::Dml(dml)));
            };
            let table = table(&files.name, files.table.id)?;
            let files = Arc::new(Files {
                table,
                ..files.clone()
            });
            dml.target = provider_as_source(Arc::new(change.of(files)));
            Ok(Transformed::yes(LogicalPlan::Dml(dml)))
        }
        node => Ok(Transformed::no(node)),
    }
}
