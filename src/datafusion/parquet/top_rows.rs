//! The first rows by some order, found by few columns and read whole after.
//!
//! `SELECT * FROM hits WHERE "URL" LIKE '%google%' ORDER BY "EventTime"
//! LIMIT 10` needs two columns to find its rows, and shows 105. All of them
//! rarely fit the [`ColumnCache`](super::ColumnCache), so every run decoded
//! the files, for ten rows.
//!
//! The rule [`TopRows`] tells the scan below such a sort which rows the query
//! keeps ([`Top`]). The scan then keeps only the columns that tell, finds the
//! places of the rows and reads the other columns there:
//!
//! ```text
//! TopRowsExec                          every column, of few rows
//!   SortPreservingMergeExec, SortExec  the first places
//!     FilterExec
//!       DataSourceExec                 few columns in memory, with the places
//! ```
//!
//! The plan above the scan stays as it was, and filters and sorts these rows
//! again. The scan may therefore return more rows than the query keeps, in any
//! order, but none of those it keeps may be missing.
use super::{
    Column, File, Key, Listed, Mark, Marked, ParquetTable, Reader, aligned, chunks_of,
    decoded_bytes, in_memory, reads_parquet, typed, unchanged,
};
use crate::datafusion::{checked, task::Task};
use ::datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, AsArray, DictionaryArray, Int32Array, RecordBatch, new_empty_array,
            new_null_array,
        },
        compute::{cast, concat, interleave},
        datatypes::{DataType, Field, Int32Type, Schema, SchemaRef},
    },
    catalog::Session,
    common::{
        Column as ColumnRef, DFSchema, DFSchemaRef, DataFusionError, Result, Statistics,
        internal_err,
        stats::Precision,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    datasource::source_as_provider,
    execution::{SendableRecordBatchStream, TaskContext},
    logical_expr::{
        Expr, LogicalPlan, Sort, SortExpr,
        physical_planning_context::PhysicalPlanningContext,
        utils::{conjunction, split_conjunction_owned},
    },
    object_store::ObjectStore,
    optimizer::{OptimizerConfig, OptimizerRule},
    parquet::arrow::{
        ParquetRecordBatchStreamBuilder, ProjectionMask,
        arrow_reader::{ArrowReaderBuilder, RowSelection},
    },
    physical_expr::{
        EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, create_physical_expr,
        create_physical_sort_exprs, utils::collect_columns,
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, PlanProperties, StatisticsArgs,
        execution_plan::{Boundedness, EmissionType},
        filter::FilterExecBuilder,
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, RecordOutput},
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, TryStreamExt, stream};
use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    sync::Arc,
};

/// Bytes that a page of a column has if its writer had no reason for less.
const PAGE: u64 = 1 << 20;
/// How the store of all files of this computer calls itself.
#[cfg(not(target_arch = "wasm32"))]
const EVERY_FILE: &str = "LocalFileSystem(file:///)";
/// The columns with the place of a row: a batch in memory, and a row of it.
const PLACE: [&str; 2] = ["__cuberel_batch", "__cuberel_row"];

/// The rows of a scan that a query keeps: the first `rows` in `order` of those
/// for which all of `filters` are true.
#[derive(Clone, Debug)]
pub(super) struct Top {
    filters: Vec<Expr>,
    order: Vec<SortExpr>,
    rows: usize,
}

/// Marks scans of which a sort keeps few rows.
#[derive(Debug)]
pub(super) struct TopRows;

impl OptimizerRule for TopRows {
    fn name(&self) -> &str {
        "cuberel_top_rows"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        fn mark(plan: LogicalPlan, top: &Top) -> Result<Transformed<LogicalPlan>> {
            let LogicalPlan::TableScan(mut scan) = plan else {
                return plan.map_children(|input| mark(input, top));
            };
            let table = source_as_provider(&scan.source)?;
            scan.source = Marked::source(table, Mark::Top(top.clone()));
            Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
        }
        plan.transform_down_with_subqueries(|node| {
            let top = match &node {
                LogicalPlan::Sort(sort) => top(sort)?,
                _ => None,
            };
            match top {
                Some(top) => node.map_children(|input| mark(input, &top)),
                None => Ok(Transformed::no(node)),
            }
        })
    }
}

/// What `sort` keeps of the one Parquet table below it, if there are only
/// filters and projections between them.
fn top(sort: &Sort) -> Result<Option<Top>> {
    let Some(rows) = sort.fetch.filter(|&rows| rows > 0) else {
        return Ok(None);
    };
    let mut order = sort.expr.clone();
    let mut filters = Vec::new();
    let mut node = sort.input.as_ref();
    let scan = loop {
        node = match node {
            LogicalPlan::Filter(filter) => {
                filters.push(filter.predicate.clone());
                &filter.input
            }
            LogicalPlan::Projection(projection) => {
                let source = |i: usize| projection.expr[i].clone().unalias();
                if through(&mut order, &mut filters, &projection.schema, source).is_err() {
                    return Ok(None);
                }
                &projection.input
            }
            LogicalPlan::SubqueryAlias(alias) => {
                let schema = alias.input.schema();
                let source = |i| Expr::Column(ColumnRef::from(schema.qualified_field(i)));
                if through(&mut order, &mut filters, &alias.schema, source).is_err() {
                    return Ok(None);
                }
                &alias.input
            }
            LogicalPlan::TableScan(scan) if scan.fetch.is_none() => break scan,
            _ => return Ok(None),
        };
    };
    if !source_as_provider(&scan.source).is_ok_and(|table| reads_parquet(table.as_ref())) {
        return Ok(None);
    }
    // Those of the scan are filters of the plan, too, or hold for all its rows.
    let mut all = scan.filters.clone();
    for part in filters.into_iter().rev().flat_map(split_conjunction_owned) {
        if !all.contains(&part) {
            all.push(part);
        }
    }
    for expr in all.iter().chain(order.iter().map(|by| &by.expr)) {
        // Arithmetic is checked where the plan has it, but not here.
        if !repeatable(expr)? || checked::has_arithmetic(expr, &scan.projected_schema)? {
            return Ok(None);
        }
    }
    let named = |expr: Expr| {
        expr.transform_up(|expr| {
            Ok(match expr {
                Expr::Column(column) => {
                    Transformed::yes(Expr::Column(ColumnRef::new_unqualified(column.name)))
                }
                other => Transformed::no(other),
            })
        })
        .data()
    };
    let order = order.into_iter().map(|by| {
        let expr = named(by.expr)?;
        Ok(SortExpr { expr, ..by })
    });
    Ok(Some(Top {
        filters: all.into_iter().map(named).collect::<Result<_>>()?,
        order: order.collect::<Result<_>>()?,
        rows,
    }))
}

/// `order` and `filters`, which read the output of a node, as expressions of
/// its input: `source` tells what makes a column of `schema`.
fn through(
    order: &mut [SortExpr],
    filters: &mut [Expr],
    schema: &DFSchemaRef,
    source: impl Fn(usize) -> Expr,
) -> Result<()> {
    for expr in filters
        .iter_mut()
        .chain(order.iter_mut().map(|by| &mut by.expr))
    {
        let replaced = std::mem::take(expr).transform_up(|expr| {
            Ok(match &expr {
                Expr::Column(column) => Transformed::yes(source(schema.index_of_column(column)?)),
                _ => Transformed::no(expr),
            })
        });
        *expr = replaced.data()?;
    }
    Ok(())
}

/// Whether `expr` has the same value for a row whenever it is computed, and
/// needs nothing but the row.
fn repeatable(expr: &Expr) -> Result<bool> {
    let other = expr.exists(|expr| {
        Ok(matches!(
            expr,
            Expr::OuterReferenceColumn(..)
                | Expr::Placeholder(_)
                | Expr::ScalarSubquery(_)
                | Expr::Exists(_)
                | Expr::InSubquery(_)
                | Expr::SetComparison(_)
        ))
    })?;
    Ok(!other && !expr.is_volatile())
}

/// Of the column chunks `chunks`, the bytes that a read of `rows` rows
/// anywhere in them decodes, and those of all of them.
fn bytes_decoded(chunks: &[i64], rows: usize) -> (u64, u64) {
    let (mut bytes, mut pages) = (0, 0);
    for &size in chunks {
        let size = size.max(0) as u64;
        bytes += size;
        pages += size.div_ceil(PAGE).max(1);
    }
    let read = bytes as u128 * pages.min(rows as u64) as u128;
    ((read / pages.max(1) as u128) as u64, bytes)
}

impl ParquetTable {
    /// A scan of `projection` that returns the rows `top`, or `None` if they
    /// are not worth it or the columns to find them by cannot be kept.
    pub(super) async fn top_rows(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        top: &Top,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(listed) = self.listed(state, projection).await? else {
            return Ok(None);
        };
        let (files, schema) = (&listed.files, &listed.schema);
        let mut names = HashSet::new();
        for expr in top
            .filters
            .iter()
            .chain(top.order.iter().map(|by| &by.expr))
        {
            names.extend(expr.column_refs().into_iter().map(|c| c.name.as_str()));
        }
        let (finding, shown): (Vec<usize>, Vec<usize>) = (0..schema.fields().len())
            .partition(|&c| names.contains(schema.field(c).name().as_str()));
        if finding.is_empty()
            || finding.len() != names.len()
            || PLACE.iter().any(|name| schema.index_of(name).is_ok())
        {
            return Ok(None);
        }
        let kept = |file: &File, column: usize| {
            self.cache.peek(&Key::of(file, schema.field(column), false))
        };
        let mut columns: Vec<Vec<Option<Arc<Column>>>> = files
            .iter()
            .map(|file| (0..schema.fields().len()).map(|c| kept(file, c)).collect())
            .collect();
        // Few bytes are kept for the next query, too.
        let (mut size, mut read, mut all) = (0, 0, 0);
        for &column in &shown {
            let field = schema.field(column);
            let missing = files.iter().zip(&columns);
            let missing = missing.filter(|(_, kept)| kept[column].is_none());
            let mut chunks = Vec::new();
            for (file, _) in missing {
                size += decoded_bytes(file, field);
                let stored = chunks_of(file, field.name()).flatten();
                chunks.extend(stored.map(|chunk| chunk.uncompressed_size()));
            }
            let (some, every) = bytes_decoded(&chunks, top.rows);
            read += some;
            all += every;
        }
        // A read of single rows takes about as long as its share of the bytes.
        if size < self.cache.first_scan || 4 * read > 3 * all {
            return Ok(None);
        }
        // These are kept by the first query already: it takes less time than
        // to read the other columns.
        let found_by = Arc::new(schema.project(&finding)?);
        let wide = vec![false; found_by.fields().len()];
        let Some(found) = self.columns(&listed, &found_by, None, &wide, false).await? else {
            return Ok(None);
        };
        let Some(input) = find(state, &listed, &found_by, &found, top)? else {
            return Ok(None);
        };
        let mut batches = Vec::new();
        for (f, found) in found.into_iter().enumerate() {
            let mut first = 0;
            for (nth, array) in found[0].arrays.iter().enumerate() {
                batches.push(Batch {
                    file: f,
                    nth,
                    first,
                });
                first += array.len();
            }
            // Read, should they not be in the same batches.
            for column in &mut columns[f] {
                column.take_if(|kept| kept.arrays.len() != found[0].arrays.len());
            }
            for (&column, found) in finding.iter().zip(found) {
                columns[f][column] = Some(found);
            }
        }
        let rows = Rows {
            store: listed.store,
            files: listed.files,
            schema: listed.schema,
            columns,
            batches: batches.into(),
            concurrency: listed.partitions,
            held: None,
        };
        Ok(Some(Arc::new(TopRowsExec::new(input, Arc::new(rows)))))
    }
}

/// The places of the rows `top`, in one partition. `None` if DataFusion does
/// not plan its expressions on their own.
fn find(
    state: &dyn Session,
    listed: &Listed,
    schema: &SchemaRef,
    columns: &[Vec<Arc<Column>>],
    top: &Top,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let mut chunks = Vec::new();
    for (file, columns) in listed.files.iter().zip(columns) {
        chunks.extend(aligned(file, columns)?);
    }
    // No batch has arrays of its own for the places of its rows.
    let longest = chunks.iter().map(|chunk| chunk.rows).max().unwrap_or(0);
    let Ok(rows) = i32::try_from(longest) else {
        return Ok(None);
    };
    let row: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows));
    let first = DictionaryArray::<Int32Type>::new(
        Int32Array::from_value(0, longest),
        Arc::new(Int32Array::from_value(0, 1)),
    );
    for (batch, chunk) in (0_i32..).zip(&mut chunks) {
        let this = first.with_values(Arc::new(Int32Array::from_value(batch, 1)));
        chunk.columns.push(Arc::new(this.slice(0, chunk.rows)));
        chunk.columns.push(row.slice(0, chunk.rows));
    }
    let fields = schema.fields().iter().map(|field| field.as_ref().clone());
    let place = [
        Field::new(PLACE[0], first.data_type().clone(), false),
        Field::new(PLACE[1], DataType::Int32, false),
    ];
    let schema: SchemaRef = Arc::new(Schema::new(fields.chain(place).collect::<Vec<_>>()));
    let mut plan = in_memory(chunks, listed.partitions, schema.clone())?;

    let props = state.execution_props();
    let context = PhysicalPlanningContext::default();
    let order = |schema: &SchemaRef| -> Result<Option<LexOrdering>> {
        let schema = DFSchema::try_from(schema.clone())?;
        let order = create_physical_sort_exprs(&top.order, &schema, props, &context)?;
        Ok(LexOrdering::new(order))
    };
    let Ok(Some(by)) = order(&schema) else {
        return Ok(None);
    };
    if let Some(filter) = conjunction(top.filters.iter().cloned()) {
        let columns = DFSchema::try_from(schema.clone())?;
        let Ok(filter) = create_physical_expr(&filter, &columns, props, &context) else {
            return Ok(None);
        };
        // The sort does not need the others.
        let mut output: BTreeSet<usize> = by
            .iter()
            .flat_map(|by| collect_columns(&by.expr))
            .map(|column| column.index())
            .collect();
        output.extend(schema.fields().len() - PLACE.len()..schema.fields().len());
        let filter = FilterExecBuilder::new(filter, plan)
            .with_batch_size(state.config().batch_size())
            .apply_projection(Some(output.into_iter().collect()))?;
        plan = Arc::new(filter.build()?);
    }
    let Some(by) = order(&plan.schema())? else {
        return Ok(None);
    };
    let sort = SortExec::new(by.clone(), plan)
        .with_fetch(Some(top.rows))
        .with_preserve_partitioning(true);
    let merge = SortPreservingMergeExec::new(by, Arc::new(sort)).with_fetch(Some(top.rows));
    Ok(Some(Arc::new(merge)))
}

/// Where the rows of a batch in memory are.
struct Batch {
    file: usize,
    /// Which array of each column kept of the file it is.
    nth: usize,
    /// The place of its first row in the file.
    first: usize,
}

/// Every row of a table, to read some of them.
#[derive(Clone)]
struct Rows {
    store: Arc<dyn ObjectStore>,
    files: Vec<File>,
    schema: SchemaRef,
    /// Of every file those that are in memory.
    columns: Vec<Vec<Option<Arc<Column>>>>,
    batches: Arc<[Batch]>,
    concurrency: usize,
    /// What keeps the files from being deleted.
    #[allow(dead_code)]
    held: Option<Arc<dyn Any + Send + Sync>>,
}

/// One place of a row in the arrays it is copied from.
type At = (usize, usize);

/// The rows `rows`, which ascend, of a column in a row group.
struct Part {
    /// The file, the row group and the column.
    at: (usize, usize, usize),
    rows: Arc<Vec<usize>>,
}

impl Rows {
    /// The values of each of `parts`, by its place.
    async fn decode(&self, parts: Vec<Part>) -> Result<HashMap<(usize, usize, usize), ArrayRef>> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.store.to_string() == EVERY_FILE {
            return local::decode(self, parts).await;
        }
        let tasks = parts.into_iter().map(|Part { at, rows }| {
            let (store, schema) = (self.store.clone(), self.schema.clone());
            let (file, group, column) = at;
            let read = self.files[file].clone();
            async move {
                let task =
                    async move { read_rows(store, read, schema.field(column), group, rows).await };
                Ok::<_, DataFusionError>((at, Task::spawn(task).outcome().await?))
            }
        });
        stream::iter(tasks)
            .buffer_unordered(self.concurrency)
            .try_collect()
            .await
    }

    /// The rows at `places`: each a batch and a row of it.
    async fn read(&self, places: Vec<At>) -> Result<RecordBatch> {
        // By file and row group, ascending as the decoder needs them.
        let mut wanted: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let mut found = Vec::with_capacity(places.len());
        for &(batch, row) in &places {
            let Batch { file, first, .. } = self.batches[batch];
            let mut row = first + row;
            let mut group = 0;
            for metadata in self.files[file].metadata.metadata().row_groups() {
                let rows = metadata.num_rows() as usize;
                if row < rows {
                    break;
                }
                row -= rows;
                group += 1;
            }
            wanted.entry((file, group)).or_default().push(row);
            found.push(((file, group), row));
        }
        for rows in wanted.values_mut() {
            rows.sort_unstable();
            rows.dedup();
        }
        let wanted: BTreeMap<_, Arc<Vec<usize>>> = wanted
            .into_iter()
            .map(|(at, rows)| (at, Arc::new(rows)))
            .collect();

        let mut parts = Vec::new();
        for (&(file, group), rows) in &wanted {
            for column in 0..self.schema.fields().len() {
                if self.columns[file][column].is_none() {
                    let name = self.schema.field(column).name();
                    let chunk = chunks_of(&self.files[file], name).nth(group).flatten();
                    let size = chunk.map_or(0, |chunk| chunk.uncompressed_size());
                    let at = (file, group, column);
                    parts.push((
                        size,
                        Part {
                            at,
                            rows: rows.clone(),
                        },
                    ));
                }
            }
        }
        // The largest first, so that no thread is left with one at the end.
        parts.sort_by_key(|(size, _)| std::cmp::Reverse(*size));
        let parts: Vec<Part> = parts.into_iter().map(|(_, part)| part).collect();
        let decoded: HashMap<(usize, usize, usize), ArrayRef> = self.decode(parts).await?;
        let read: BTreeSet<usize> = decoded.keys().map(|&(file, ..)| file).collect();
        for file in read {
            unchanged(&self.store, &self.files[file]).await?;
        }

        let columns = (0..self.schema.fields().len()).map(|column| {
            let mut arrays: Vec<&dyn Array> = Vec::new();
            let mut known: HashMap<*const (), usize> = HashMap::new();
            let mut from = Vec::with_capacity(places.len());
            for (&(batch, at), &((file, group), row)) in places.iter().zip(&found) {
                let (array, at) = match &self.columns[file][column] {
                    Some(kept) => (&kept.arrays[self.batches[batch].nth], at),
                    None => {
                        let rows = &wanted[&(file, group)];
                        let at = rows.binary_search(&row).expect("it was read for this row");
                        (&decoded[&(file, group, column)], at)
                    }
                };
                let index = *known.entry(Arc::as_ptr(array).cast()).or_insert_with(|| {
                    arrays.push(array.as_ref());
                    arrays.len() - 1
                });
                from.push((index, at));
            }
            if arrays.is_empty() {
                return Ok(new_empty_array(self.schema.field(column).data_type()));
            }
            // Text would keep the pages it was in.
            let array = interleave(&arrays, &from)?;
            Ok(match array.data_type() {
                DataType::Utf8View => Arc::new(array.as_string_view().gc()),
                DataType::BinaryView => Arc::new(array.as_binary_view().gc()),
                _ => array,
            })
        });
        let columns = columns.collect::<Result<Vec<ArrayRef>>>()?;
        Ok(RecordBatch::try_new(self.schema.clone(), columns)?)
    }
}

/// The rows `wanted`, which ascend, of column `field` in one row group.
async fn read_rows(
    store: Arc<dyn ObjectStore>,
    file: File,
    field: &Field,
    group: usize,
    wanted: Arc<Vec<usize>>,
) -> Result<ArrayRef> {
    let Ok(root) = file.metadata.schema().index_of(field.name()) else {
        return Ok(new_null_array(field.data_type(), wanted.len()));
    };
    let reader = Reader {
        store,
        path: file.version.path.clone(),
        size: file.version.size,
    };
    let builder = ParquetRecordBatchStreamBuilder::new_with_metadata(reader, file.metadata.clone());
    let batches = only(builder, root, group, &wanted).build()?;
    in_one(&batches.try_collect::<Vec<_>>().await?, field)
}

/// Reads rows of files of this computer. Without an index of its pages, a
/// column chunk is fetched from a store as a whole. A file at hand can be read
/// from the head of one page to that of the next instead.
#[cfg(not(target_arch = "wasm32"))]
mod local {
    use super::*;
    use crate::datafusion::exec::execution;
    use ::datafusion::{
        common::runtime::SpawnedTask,
        object_store::local::LocalFileSystem,
        parquet::{
            arrow::arrow_reader::ParquetRecordBatchReaderBuilder,
            errors::{ParquetError, Result as ParquetResult},
            file::reader::{ChunkReader, Length},
        },
    };
    use bytes::Bytes;
    use std::{
        io::{BufReader, Read},
        sync::{
            OnceLock,
            atomic::{AtomicUsize, Ordering},
        },
    };

    /// Bytes to read at once for the head of a page. Most have less than 100,
    /// those with the least and greatest string of the page some more.
    const HEAD: usize = 512;

    /// The values of each of `parts`. Every thread takes the next one when it
    /// is done with its last: most take less time than to wake a thread.
    pub(super) async fn decode(
        rows: &Rows,
        parts: Vec<Part>,
    ) -> Result<HashMap<(usize, usize, usize), ArrayRef>> {
        let threads = rows.concurrency.min(parts.len());
        let next = Arc::new(AtomicUsize::new(0));
        let parts: Arc<[Part]> = parts.into();
        let files: Arc<[(File, OnceLock<Shared>)]> = (rows.files.iter())
            .map(|file| (file.clone(), OnceLock::new()))
            .collect();
        // A thread that decodes cannot be stopped from outside.
        let wanted = Arc::new(());
        let threads: Vec<_> = (0..threads)
            .map(|_| {
                let (next, parts, files) = (next.clone(), parts.clone(), files.clone());
                let (schema, wanted) = (rows.schema.clone(), Arc::downgrade(&wanted));
                SpawnedTask::spawn_blocking(move || {
                    let mut decoded = Vec::new();
                    while wanted.strong_count() > 0
                        && let Some(part) = parts.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let (file, open) = &files[part.at.0];
                        let array = values(file, open, schema.field(part.at.2), part)?;
                        decoded.push((part.at, array));
                    }
                    Ok::<_, DataFusionError>(decoded)
                })
            })
            .collect();
        let mut decoded = HashMap::with_capacity(parts.len());
        for thread in threads {
            decoded.extend(thread.await.map_err(execution)??);
        }
        drop(wanted);
        Ok(decoded)
    }

    fn values(
        file: &File,
        open: &OnceLock<Shared>,
        field: &Field,
        part: &Part,
    ) -> Result<ArrayRef> {
        let Ok(root) = file.metadata.schema().index_of(field.name()) else {
            return Ok(new_null_array(field.data_type(), part.rows.len()));
        };
        let reader = match open.get() {
            Some(open) => open.clone(),
            None => {
                let path = LocalFileSystem::new().path_to_filesystem(&file.version.path)?;
                let new = Shared::open(&path, file.version.size)?;
                open.get_or_init(|| new).clone()
            }
        };
        let builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(reader, file.metadata.clone());
        let batches = only(builder, root, part.at.1, &part.rows).build()?;
        in_one(&batches.collect::<Result<Vec<_>, _>>()?, field)
    }

    /// A file that several threads read, each at its own places, and its size.
    #[derive(Clone)]
    pub(super) struct Shared(Arc<std::fs::File>, u64);

    impl Shared {
        pub(super) fn open(path: &std::path::Path, size: u64) -> std::io::Result<Self> {
            Ok(Self(Arc::new(std::fs::File::open(path)?), size))
        }

        fn read_at(&self, bytes: &mut [u8], at: u64) -> std::io::Result<usize> {
            #[cfg(unix)]
            return std::os::unix::fs::FileExt::read_at(&*self.0, bytes, at);
            #[cfg(windows)]
            return std::os::windows::fs::FileExt::seek_read(&*self.0, bytes, at);
        }
    }

    impl Length for Shared {
        fn len(&self) -> u64 {
            self.1
        }
    }

    impl ChunkReader for Shared {
        type T = BufReader<Rest>;

        fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
            let rest = Rest(self.clone(), start);
            Ok(BufReader::with_capacity(HEAD, rest))
        }

        fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
            // What a damaged file asks for may be more than it has.
            let mut bytes = Vec::with_capacity(length.min(self.1 as usize));
            let mut rest = Rest(self.clone(), start).take(length as u64);
            match rest.read_to_end(&mut bytes)? {
                read if read == length => Ok(bytes.into()),
                read => Err(ParquetError::EOF(format!(
                    "expected {length} bytes at {start}, but there are {read}"
                ))),
            }
        }
    }

    /// What a file has from some place on.
    pub(super) struct Rest(Shared, u64);

    impl Read for Rest {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            let read = self.0.read_at(bytes, self.1)?;
            self.1 += read as u64;
            Ok(read)
        }
    }
}

/// `builder` for the rows `wanted` of one column in one row group. It skips
/// the pages that have none of them without decompressing them.
fn only<T>(
    builder: ArrowReaderBuilder<T>,
    root: usize,
    group: usize,
    wanted: &[usize],
) -> ArrowReaderBuilder<T> {
    let rows = builder.metadata().row_group(group).num_rows() as usize;
    let ranges = wanted.iter().map(|&row| row..row + 1);
    let mask = ProjectionMask::roots(builder.parquet_schema(), [root]);
    builder
        .with_projection(mask)
        .with_row_groups(vec![group])
        .with_row_selection(RowSelection::from_consecutive_ranges(ranges, rows))
        .with_batch_size(wanted.len())
}

/// The only column of `batches`, with the type of `field`.
fn in_one(batches: &[RecordBatch], field: &Field) -> Result<ArrayRef> {
    let arrays = batches.iter().map(|batch| typed(batch.column(0), field));
    let arrays = arrays.collect::<Result<Vec<_>>>()?;
    let arrays: Vec<&dyn Array> = arrays.iter().map(|array| array.as_ref()).collect();
    Ok(concat(&arrays)?)
}

/// `plan`, and if it is to read rows of files, with `held` until it is gone.
#[cfg(feature = "database")]
pub(crate) fn holding(
    plan: Arc<dyn ExecutionPlan>,
    held: Arc<dyn Any + Send + Sync>,
) -> Arc<dyn ExecutionPlan> {
    let Some(top) = plan.downcast_ref::<TopRowsExec>() else {
        return plan;
    };
    let rows = Rows {
        held: Some(held),
        ..top.rows.as_ref().clone()
    };
    Arc::new(TopRowsExec::new(top.input.clone(), Arc::new(rows)))
}

/// Reads the rows of a table whose places its input tells.
struct TopRowsExec {
    input: Arc<dyn ExecutionPlan>,
    rows: Arc<Rows>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl TopRowsExec {
    fn new(input: Arc<dyn ExecutionPlan>, rows: Arc<Rows>) -> Self {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(rows.schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        );
        Self {
            input,
            rows,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl fmt::Debug for TopRowsExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_as(DisplayFormatType::Default, f)
    }
}

impl DisplayAs for TopRowsExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let columns = &self.rows.columns;
        let width = self.rows.schema.fields().len();
        let kept = (0..width).filter(|&c| columns.iter().all(|file| file[c].is_some()));
        let read = width - kept.count();
        write!(f, "TopRowsExec: columns={width}, read from files={read}")
    }
}

impl ExecutionPlan for TopRowsExec {
    fn name(&self) -> &str {
        "TopRowsExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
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
            (Some(input), true) => Ok(Arc::new(Self::new(input, self.rows.clone()))),
            _ => internal_err!("TopRowsExec needs one child"),
        }
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn statistics_from_inputs(
        &self,
        inputs: &[Arc<Statistics>],
        _: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(Arc::new(Statistics {
            num_rows: inputs[0].num_rows,
            total_byte_size: Precision::Absent,
            ..Statistics::new_unknown(&self.schema())
        }))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let mut input = self.input.execute(partition, context)?;
        let rows = self.rows.clone();
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let read = async move {
            let mut places = Vec::new();
            while let Some(batch) = input.try_next().await? {
                let column = |name| -> Result<ArrayRef> {
                    let column = batch.column(batch.schema().index_of(name)?);
                    Ok(cast(column, &DataType::Int32)?)
                };
                let (batches, at) = (column(PLACE[0])?, column(PLACE[1])?);
                let batches = batches.as_primitive::<Int32Type>().values().iter();
                let at = at.as_primitive::<Int32Type>().values().iter();
                places.extend(batches.zip(at).map(|(&b, &row)| (b as usize, row as usize)));
            }
            drop(input);
            let _timer = metrics.elapsed_compute().timer();
            Ok(rows.read(places).await?.record_output(&metrics))
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream::once(read).boxed(),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ColumnCache, enable_parquet, register_parquet};
    use super::*;
    use ::datafusion::{
        arrow::{
            array::{BinaryArray, Date32Array, Decimal128Array, Float64Array, StringArray},
            util::pretty::pretty_format_batches,
        },
        datasource::listing::ListingTableUrl,
        object_store::{ObjectStoreExt, memory::InMemory, path::Path},
        parquet::{arrow::ArrowWriter, file::properties::WriterProperties},
        physical_plan::{collect, displayable, execution_plan::reset_plan_states},
        prelude::{ParquetReadOptions, SessionConfig, SessionContext},
    };

    const ROWS: i64 = 6000;

    /// Rows `rows` of the table, in row groups of 100. Every value depends on
    /// `id`, which is unique and in no order; the second file has no `late`.
    fn file(rows: std::ops::Range<i64>) -> Vec<u8> {
        let ids: Vec<i64> = rows.clone().map(|i| i * 7919 % ROWS).collect();
        let text =
            |i: &i64| (i % 11 != 0).then(|| format!("{} is what row {i} has", i * 37 % 1000));
        let bytes = ids.iter().map(|i| Some(format!("bytes {i}").into_bytes()));
        let decimals = ids.iter().map(|i| Some(i128::from(*i) * 5 - 9000));
        let mut columns: Vec<(&str, ArrayRef)> = vec![
            (
                "k",
                Arc::new(
                    ids.iter()
                        .map(|i| (i % 7 != 0).then_some((i % 50) as i32))
                        .collect::<Int32Array>(),
                ),
            ),
            ("s", Arc::new(ids.iter().map(text).collect::<StringArray>())),
            (
                "id",
                Arc::new(::datafusion::arrow::array::Int64Array::from(ids.clone())),
            ),
            ("b", Arc::new(bytes.collect::<BinaryArray>())),
            (
                "d",
                Arc::new(
                    decimals
                        .collect::<Decimal128Array>()
                        .with_precision_and_scale(15, 2)
                        .unwrap(),
                ),
            ),
            (
                "day",
                Arc::new(
                    ids.iter()
                        .map(|i| Some(*i as i32 % 400))
                        .collect::<Date32Array>(),
                ),
            ),
            (
                "f",
                Arc::new(
                    ids.iter()
                        .map(|i| Some(*i as f64 / 8.0))
                        .collect::<Float64Array>(),
                ),
            ),
        ];
        if rows.start == 0 {
            columns.push((
                "late",
                Arc::new(ids.iter().map(text).collect::<StringArray>()),
            ));
        }
        let batch = RecordBatch::try_from_iter_with_nullable(
            columns
                .into_iter()
                .map(|(name, column)| (name, column, true)),
        )
        .unwrap();
        let properties = WriterProperties::builder().set_max_row_group_row_count(Some(100));
        let mut writer =
            ArrowWriter::try_new(Vec::new(), batch.schema(), Some(properties.build())).unwrap();
        writer.write(&batch).unwrap();
        writer.into_inner().unwrap()
    }

    struct Directory(std::path::PathBuf);

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    impl Directory {
        fn new(name: &str) -> Self {
            let name = format!("cuberel-top-{name}-{}", std::process::id());
            let path = std::env::temp_dir().join(name);
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("a.parquet"), file(0..2500)).unwrap();
            std::fs::write(path.join("b.parquet"), file(2500..ROWS)).unwrap();
            Self(path)
        }
    }

    fn config() -> SessionConfig {
        let mut config = SessionConfig::new().with_target_partitions(3);
        config.options_mut().execution.parquet.binary_as_string = true;
        config
    }

    /// DataFusion alone, and with tables whose scans find rows first.
    async fn sessions(url: &str, store: Option<Arc<InMemory>>) -> (SessionContext, SessionContext) {
        let mut cache = ColumnCache::new(1 << 30);
        cache.first_scan = 1;
        let plain = SessionContext::new_with_config(config());
        let ctx = enable_parquet(SessionContext::new_with_config(config()), &cache);
        if let Some(store) = store {
            for ctx in [&plain, &ctx] {
                let at = ListingTableUrl::parse(url).unwrap().object_store();
                ctx.register_object_store(at.as_ref(), store.clone());
            }
        }
        let options = ParquetReadOptions::default();
        plain.register_parquet("t", url, options).await.unwrap();
        register_parquet(&ctx, "t", url, &cache).await.unwrap();
        (plain, ctx)
    }

    async fn plan(ctx: &SessionContext, sql: &str) -> (Arc<dyn ExecutionPlan>, bool) {
        let plan = ctx.sql(sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
        let plan = plan.create_physical_plan().await.unwrap();
        let shown = displayable(plan.as_ref()).indent(false).to_string();
        (plan, shown.contains("TopRowsExec"))
    }

    async fn rows(ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>) -> String {
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        pretty_format_batches(&batches).unwrap().to_string()
    }

    async fn same(plain: &SessionContext, ctx: &SessionContext, sql: &str, found_first: bool) {
        let expected = rows(plain, plan(plain, sql).await.0).await;
        let (plan, found) = plan(ctx, sql).await;
        assert_eq!(found, found_first, "{sql}");
        // One plan may run again.
        for _ in 0..2 {
            let plan = reset_plan_states(plan.clone()).unwrap();
            assert_eq!(rows(ctx, plan).await, expected, "{sql}");
        }
    }

    const FOUND: &[&str] = &[
        "SELECT * FROM t ORDER BY id LIMIT 5",
        "SELECT * FROM t WHERE s LIKE '%7%' AND id > 100 ORDER BY id DESC LIMIT 7 OFFSET 3",
        "SELECT s, late, b FROM t WHERE k IS NULL ORDER BY id LIMIT 5",
        "SELECT * FROM t ORDER BY k NULLS FIRST, id LIMIT 9",
        "SELECT * FROM t ORDER BY k DESC NULLS LAST, id DESC LIMIT 9",
        "SELECT * FROM t ORDER BY length(s) DESC, id LIMIT 5",
        "SELECT * FROM t WHERE b = 'bytes 77' ORDER BY id LIMIT 3",
        // Fewer rows than wanted, and none.
        "SELECT * FROM t WHERE id < 3 ORDER BY id LIMIT 10",
        "SELECT * FROM t WHERE id < 0 ORDER BY id LIMIT 10",
        // Names and expressions between the table and the sort.
        "SELECT * FROM (SELECT id AS k, k AS id, upper(s) AS u, d + 1 AS e, day FROM t) x \
         WHERE x.id = 5 AND u LIKE '%HAS' ORDER BY x.k LIMIT 6",
        "SELECT * FROM (SELECT * FROM (SELECT * FROM t WHERE id > 50) a WHERE k > 3) b \
         WHERE f > 20 ORDER BY id LIMIT 4",
        // Only some of its columns go on.
        "SELECT max(s), sum(d) FROM (SELECT * FROM t ORDER BY id LIMIT 12)",
        "SELECT count(*) FROM t WHERE id IN (SELECT length(late) + length(b) FROM t ORDER BY id LIMIT 4)",
    ];

    const NOT_FOUND: &[&str] = &[
        "SELECT * FROM t WHERE id < 40 ORDER BY id",
        // The columns that tell are all there are.
        "SELECT id, k FROM t WHERE k > 3 ORDER BY id LIMIT 5",
        // Nearly every page has one.
        "SELECT * FROM t ORDER BY id LIMIT 1000",
        // Arithmetic that is checked elsewhere.
        "SELECT * FROM t ORDER BY id + 1 LIMIT 5",
        "SELECT * FROM t WHERE id % 1000 = 5 ORDER BY id LIMIT 5",
        "SELECT * FROM t WHERE id = (SELECT max(id) FROM t) ORDER BY id LIMIT 5",
        "SELECT a.* FROM t a JOIN t b ON a.id = b.id ORDER BY a.id LIMIT 5",
        "SELECT * FROM (SELECT * FROM t WHERE id < 9 UNION ALL SELECT * FROM t WHERE id > 5990) \
         ORDER BY id LIMIT 12",
    ];

    #[tokio::test]
    async fn the_same_rows_as_datafusion() {
        let directory = Directory::new("rows");
        let (plain, ctx) = sessions(directory.0.to_str().unwrap(), None).await;
        for sql in FOUND {
            same(&plain, &ctx, sql, true).await;
        }
        for sql in NOT_FOUND {
            same(&plain, &ctx, sql, false).await;
        }
    }

    #[tokio::test]
    async fn rows_of_a_store_that_is_not_a_disk() {
        let store = Arc::new(InMemory::new());
        for (name, rows) in [("a", 0..2500), ("b", 2500..ROWS)] {
            let path = Path::from(format!("d/{name}.parquet"));
            store.put(&path, file(rows).into()).await.unwrap();
        }
        let (plain, ctx) = sessions("mem://t/d/", Some(store)).await;
        for sql in FOUND {
            same(&plain, &ctx, sql, true).await;
        }
    }

    #[tokio::test]
    async fn columns_in_memory_are_not_read_again() {
        let directory = Directory::new("kept");
        let (plain, ctx) = sessions(directory.0.to_str().unwrap(), None).await;
        let shown = async |sql| {
            let plan = plan(&ctx, sql).await.0;
            displayable(plan.as_ref()).indent(false).to_string()
        };
        let sql = "SELECT * FROM t ORDER BY id LIMIT 5";
        assert!(shown(sql).await.contains("columns=8, read from files=7"));
        // The second query of a column keeps it.
        for _ in 0..2 {
            let max = ctx.sql("SELECT max(s), max(f) FROM t").await.unwrap();
            max.collect().await.unwrap();
        }
        assert!(shown(sql).await.contains("columns=8, read from files=5"));
        same(&plain, &ctx, sql, true).await;
    }

    #[tokio::test]
    async fn a_file_that_was_replaced_fails_the_query() {
        let directory = Directory::new("replaced");
        let (_, ctx) = sessions(directory.0.to_str().unwrap(), None).await;
        let sql = "SELECT * FROM t ORDER BY id LIMIT 5";
        let (before, _) = plan(&ctx, sql).await;
        std::fs::write(directory.0.join("a.parquet"), file(0..2400)).unwrap();
        let error = collect(before, ctx.task_ctx()).await.unwrap_err();
        assert!(error.to_string().contains("changed while"), "{error}");
    }

    #[tokio::test]
    async fn a_file_that_was_cut_fails_the_query() {
        let directory = Directory::new("cut");
        let (_, ctx) = sessions(directory.0.to_str().unwrap(), None).await;
        let sql = "SELECT * FROM t ORDER BY id LIMIT 5";
        let (before, _) = plan(&ctx, sql).await;
        std::fs::write(directory.0.join("a.parquet"), &file(0..2500)[..9]).unwrap();
        collect(before, ctx.task_ctx()).await.unwrap_err();
    }

    #[test]
    fn threads_read_a_file_at_places_of_their_own() {
        use ::datafusion::parquet::file::reader::ChunkReader;
        use std::io::Read;
        let directory = Directory::new("places");
        let path = directory.0.join("a.parquet");
        let bytes = std::fs::read(&path).unwrap();
        let file = local::Shared::open(&path, bytes.len() as u64).unwrap();
        std::thread::scope(|threads| {
            for start in 0..4 {
                let (file, bytes) = (&file, &bytes);
                threads.spawn(move || {
                    for start in (start..bytes.len() - 2000).step_by(997) {
                        let got = file.get_bytes(start as u64, 2000).unwrap();
                        assert_eq!(got, bytes[start..start + 2000]);
                        // More than it takes from the file at once.
                        let mut rest = file.get_read(start as u64).unwrap().take(1500);
                        let mut got = Vec::new();
                        rest.read_to_end(&mut got).unwrap();
                        assert_eq!(got, bytes[start..start + 1500]);
                    }
                });
            }
        });
        let end = bytes.len() as u64;
        assert_eq!(
            file.get_bytes(end - 5, 5).unwrap(),
            bytes[bytes.len() - 5..]
        );
        assert!(file.get_bytes(end - 5, 6).is_err());
        assert!(file.get_bytes(0, usize::MAX).is_err());
    }

    #[test]
    fn few_rows_need_few_pages() {
        // Three pages, and one that is small.
        let chunks = [3 << 20, 100];
        assert_eq!(
            bytes_decoded(&chunks, 1),
            (((3 << 20) + 100) / 4, (3 << 20) + 100)
        );
        assert_eq!(
            bytes_decoded(&chunks, 9),
            ((3 << 20) + 100, (3 << 20) + 100)
        );
        assert_eq!(bytes_decoded(&[], 1), (0, 0));
    }
}
