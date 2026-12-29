//! `UPDATE` and `DELETE` of tables in memory.
use super::change::{Editable, Updates, joined, marked, updated, with_place, without};
use ::datafusion::{
    catalog::{Session, TableProvider},
    common::{exec_datafusion_err, exec_err, runtime::SpawnedTask},
    datasource::{MemTable, memory::MemorySourceConfig},
    error::Result,
    execution::{SendableRecordBatchStream, TaskContext},
    logical_expr::{Expr, TableType},
    physical_plan::ExecutionPlan,
};
use arrow_array::{ArrayRef, RecordBatch, UInt64Array};
use arrow_schema::SchemaRef;
use std::{
    fmt,
    sync::{Arc, Mutex},
};

/// The batches of each partition.
type Batches = Vec<Vec<RecordBatch>>;

/// A [`MemTable`]. A part is a batch, counted over all partitions.
#[derive(Clone)]
pub(super) struct Memory {
    name: String,
    /// A [`MemTable`].
    table: Arc<dyn TableProvider>,
    /// What the statement that runs now has read. A connection runs one of
    /// them at a time.
    seen: Arc<Mutex<Batches>>,
}

impl Memory {
    /// None if `provider` is another kind of table.
    pub(super) fn new(name: &str, provider: &Arc<dyn TableProvider>) -> Option<Self> {
        provider.is::<MemTable>().then(|| Self {
            name: name.to_owned(),
            table: provider.clone(),
            seen: Arc::default(),
        })
    }

    fn table(&self) -> &MemTable {
        self.table.downcast_ref().expect("checked when it was made")
    }

    fn seen(&self) -> Vec<RecordBatch> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect()
    }

    /// Put `changed` in place of the batches of these numbers.
    async fn replace(&self, changed: Vec<(u64, RecordBatch)>) -> Result<()> {
        if changed.is_empty() {
            return Ok(());
        }
        let table = self.table();
        let mut partitions = Vec::new();
        for partition in &table.batches {
            partitions.push(partition.write().await);
        }
        // Nothing below waits or fails after the first change.
        let mut seen = std::mem::take(&mut *self.seen.lock().unwrap());
        let same = |a: &RecordBatch, b: &RecordBatch| {
            let columns = a.columns().iter().zip(b.columns());
            a.num_rows() == b.num_rows() && columns.into_iter().all(|(a, b)| Arc::ptr_eq(a, b))
        };
        // Inserts may have added batches behind them.
        let unchanged = partitions.iter().zip(&seen).all(|(now, seen)| {
            now.len() >= seen.len() && now.iter().zip(seen).all(|(a, b)| same(a, b))
        });
        if !unchanged || partitions.len() != seen.len() {
            return exec_err!(
                "the rows of table '{}' were overwritten meanwhile",
                self.name
            );
        }
        let mut places = Vec::new();
        for (partition, batches) in seen.iter().enumerate() {
            places.extend((0..batches.len()).map(|batch| (partition, batch)));
        }
        for (number, batch) in changed {
            let (partition, at) = places[number as usize];
            seen[partition][at] = batch;
        }
        for (now, seen) in partitions.iter_mut().zip(seen) {
            let added = now.split_off(seen.len());
            **now = seen.into_iter().filter(|b| b.num_rows() > 0).collect();
            now.extend(added);
        }
        table.sort_order.lock().clear();
        Ok(())
    }
}

#[async_trait::async_trait]
impl Editable for Memory {
    fn name(&self) -> &str {
        &self.name
    }
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }
    fn rows(&self) -> Arc<dyn TableProvider> {
        Arc::new(Rows {
            schema: with_place(&self.table.schema()),
            memory: self.clone(),
        })
    }
    fn writable(&self) -> Result<()> {
        Ok(())
    }

    async fn delete(
        self: Arc<Self>,
        inputs: Vec<SendableRecordBatchStream>,
        _: &Arc<TaskContext>,
    ) -> Result<u64> {
        let seen = self.seen();
        let rows: Arc<[u64]> = seen.iter().map(|b| b.num_rows() as u64).collect();
        let marks = marked(inputs, move |batch| Ok(rows[batch as usize])).await?;
        let count = marks.values().map(|m| m.count).sum();
        let changed = marks
            .iter()
            .map(|(&number, marks)| Ok((number, without(&seen[number as usize], 0, marks)?)));
        self.replace(changed.collect::<Result<_>>()?).await?;
        Ok(count)
    }

    async fn update(
        self: Arc<Self>,
        columns: Vec<usize>,
        inputs: Vec<SendableRecordBatchStream>,
        _: &Arc<TaskContext>,
    ) -> Result<u64> {
        let (seen, columns) = (Arc::new(self.seen()), Arc::new(columns));
        let parts = joined(inputs.into_iter().map(|input| {
            let (seen, columns) = (seen.clone(), columns.clone());
            SpawnedTask::spawn(async move {
                let mut updates = Updates::new(input);
                let mut changed = Vec::new();
                while let Some(number) = updates.part().await? {
                    let batch = seen[number as usize].clone();
                    let found = updates.before(number, batch.num_rows() as u64).await?;
                    changed.push((number, updated(batch, 0, &columns, &found)?));
                }
                Ok((updates.count, changed))
            })
        }))
        .await?;
        let count = parts.iter().map(|(count, _)| count).sum();
        let changed = parts.into_iter().flat_map(|(_, changed)| changed);
        self.replace(changed.collect()).await?;
        Ok(count)
    }
}

/// The table with the place of each row.
struct Rows {
    memory: Memory,
    schema: SchemaRef,
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rows")
            .field("name", &self.memory.name)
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
        _: &dyn Session,
        projection: Option<&[usize]>,
        _: &[Expr],
        _: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut seen = Batches::new();
        for partition in &self.memory.table().batches {
            seen.push(partition.read().await.clone());
        }
        let mut number = 0;
        let mut partitions = Batches::new();
        for batches in &seen {
            let mut placed = Vec::new();
            for batch in batches {
                let rows = batch.num_rows();
                let mut arrays: Vec<ArrayRef> = batch.columns().to_vec();
                arrays.push(Arc::new(UInt64Array::from_value(number, rows)));
                arrays.push(Arc::new(UInt64Array::from_iter_values(0..rows as u64)));
                placed.push(RecordBatch::try_new(self.schema.clone(), arrays)?);
                number += 1;
            }
            partitions.push(placed);
        }
        *self.memory.seen.lock().unwrap() = seen;
        let scan = MemorySourceConfig::try_new_exec(
            &partitions,
            self.schema.clone(),
            projection.map(<[usize]>::to_vec),
        );
        Ok(scan.map_err(|e| exec_datafusion_err!("{}: {e}", self.memory.name))?)
    }
}
