//! Parquet files as tables, with their decoded columns kept in memory.
//!
//! The adapter's proofs (value ranges, unique keys), row estimates,
//! dictionaries and caches all read immutable Arrow arrays that outlive a
//! query. A plain file scan decodes fresh arrays every time, so none of them
//! would apply. [`ParquetTable`] decodes the columns a query reads once, keeps
//! them in a bounded [`ColumnCache`], and plans the query over them like any
//! other memory table. A query whose columns do not fit the cache scans the
//! files directly instead, with DataFusion's own pruning.
//!
//! # Which bytes a column is
//!
//! Every scan lists the files again. A cached column belongs to one version of
//! one file: its location, size, modification time and entity tag. A file that
//! was replaced has another version, so its old columns can no longer be found
//! and are dropped when the new ones arrive. A file replaced while it is being
//! decoded fails the query: the version is checked again after the last read.
//! Plans keep the arrays they were built with, whatever happens to the cache
//! or the files afterwards.
//!
//! # Row alignment
//!
//! Columns of one file are decoded independently, possibly by different
//! queries. Each is decoded one row group at a time in batches of
//! [`DECODE_ROWS`], so equal positions always hold the same rows.
use super::{
    QueryPool,
    pool::{Charge, Evict, Rank},
    resources::wrap_data,
};
use ::datafusion::{
    arrow::{
        array::{Array, ArrayRef, RecordBatch, RecordBatchOptions, make_array, new_null_array},
        compute::{CastOptions, cast_with_options},
        datatypes::{DataType, Field, Schema, SchemaRef},
    },
    catalog::{DynamicFileCatalog, Session, TableProvider, TableProviderFactory, UrlTableFactory},
    common::{
        Constraints, DataFusionError, Result, exec_datafusion_err, exec_err,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{
        dynamic_file::DynamicListTableFactory,
        file_format::parquet::ParquetFormat,
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
        listing_table_factory::ListingTableFactory,
        memory::MemorySourceConfig,
        provider_as_source, source_as_provider,
    },
    execution::memory_pool::MemoryPool,
    logical_expr::{
        CreateExternalTable, Expr, LogicalPlan, TableProviderFilterPushDown, TableType,
        dml::InsertOp,
    },
    object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, path::Path},
    optimizer::{OptimizerConfig, OptimizerRule},
    parquet::{
        arrow::{
            ParquetRecordBatchStreamBuilder, ProjectionMask,
            arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions},
            async_reader::AsyncFileReader,
        },
        basic::Type,
        errors::ParquetError,
        file::metadata::{ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData},
    },
    physical_plan::ExecutionPlan,
    prelude::SessionContext,
};
use bytes::Bytes;
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

/// Rows of one decoded batch: large enough that a big table is thousands of
/// arrays rather than hundreds of thousands. Scans split them again.
const DECODE_ROWS: usize = 64 * 1024;

/// One version of one file.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Version {
    store: String,
    path: Path,
    size: u64,
    modified: i64,
    tag: Option<String>,
}

impl Version {
    fn of(store: &str, meta: &ObjectMeta) -> Self {
        Self {
            store: store.into(),
            path: meta.location.clone(),
            size: meta.size,
            modified: meta.last_modified.timestamp_nanos_opt().unwrap_or_default(),
            tag: meta.e_tag.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    file: Version,
    column: String,
    /// The table's type: two tables may read one file with different schemas.
    data_type: DataType,
}

/// One column of one file: its arrays, in row order.
#[derive(Debug)]
struct Column {
    arrays: Vec<ArrayRef>,
    bytes: u64,
}

struct Entry {
    column: Arc<Column>,
    used: u64,
}

impl Entry {
    /// Whether a plan still reads the column, so that dropping it frees nothing.
    fn in_use(&self) -> bool {
        Arc::strong_count(&self.column) > 1
            || self.column.arrays.iter().any(|a| Arc::strong_count(a) > 1)
    }
}

/// What the buffers of one column owe a [`QueryPool`], until the last is freed.
struct Held {
    live: Arc<AtomicU64>,
    bytes: u64,
    _charge: Mutex<Charge>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct State {
    entries: HashMap<Key, Entry>,
    clock: u64,
    stats: ColumnCacheStats,
}

/// Cumulative counters and current occupancy of a [`ColumnCache`]. Columns
/// are counted per file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnCacheStats {
    pub capacity_bytes: u64,
    pub entries: u64,
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    /// Columns removed to make room, or because their file was replaced.
    pub evictions: u64,
    /// Scans that read the files directly because their columns do not fit.
    pub direct_scans: u64,
}

/// Decoded columns of [`ParquetTable`]s, least recently used first out.
/// Clones share one cache.
///
/// The capacity bounds what the cache itself keeps. Plans and the adapter's
/// other caches may hold on to columns after they were evicted. In a session
/// with a [`QueryPool`](super::QueryPool), columns take at most half of its
/// limit, those held elsewhere included, and leave when queries need memory.
#[derive(Clone)]
pub struct ColumnCache {
    capacity: u64,
    pool: Arc<OnceLock<QueryPool>>,
    /// Bytes of columns charged to the pool, cached or held elsewhere.
    live: Arc<AtomicU64>,
    state: Arc<Mutex<State>>,
    /// One query decodes at a time, in parallel itself: the next one finds
    /// its columns cached.
    decoding: Arc<tokio::sync::Mutex<()>>,
}

impl fmt::Debug for ColumnCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stats().fmt(f)
    }
}

impl ColumnCache {
    /// A cache of at most `capacity_bytes` of decoded columns. Zero keeps
    /// nothing: every scan reads the files directly.
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity: capacity_bytes,
            pool: Arc::default(),
            live: Arc::default(),
            state: Arc::default(),
            decoding: Arc::default(),
        }
    }

    pub fn stats(&self) -> ColumnCacheStats {
        let state = self.state.lock().unwrap();
        ColumnCacheStats {
            capacity_bytes: self.capacity,
            entries: state.entries.len() as u64,
            ..state.stats
        }
    }

    /// Drop every column. Plans keep the ones they hold.
    pub fn clear(&self) {
        let mut state = self.state.lock().unwrap();
        state.entries.clear();
        state.stats.bytes = 0;
    }

    fn get(&self, key: &Key) -> Option<Arc<Column>> {
        let mut state = self.state.lock().unwrap();
        state.clock += 1;
        let clock = state.clock;
        let found = state.entries.get_mut(key).map(|entry| {
            entry.used = clock;
            entry.column.clone()
        });
        match found {
            Some(_) => state.stats.hits += 1,
            None => state.stats.misses += 1,
        }
        found
    }

    /// Keep `column`, unless another query did first: then that one is used,
    /// so that plans over one table share their arrays.
    fn insert(&self, key: Key, column: Arc<Column>) -> Arc<Column> {
        let mut state = self.state.lock().unwrap();
        state.clock += 1;
        let clock = state.clock;
        if let Some(entry) = state.entries.get_mut(&key) {
            entry.used = clock;
            return entry.column.clone();
        }
        let replaced: Vec<Key> = state
            .entries
            .keys()
            .filter(|k| {
                k.file.store == key.file.store && k.file.path == key.file.path && k.file != key.file
            })
            .cloned()
            .collect();
        for old in replaced {
            state.remove(&old);
        }
        // With a pool, `make_room` did this before the column was decoded.
        while self.pool.get().is_none() && state.stats.bytes + column.bytes > self.capacity {
            let oldest = state.entries.iter().min_by_key(|(_, entry)| entry.used);
            let Some(oldest) = oldest.map(|(key, _)| key.clone()) else {
                // Larger than the estimate admitted: used once, not kept.
                return column;
            };
            state.remove(&oldest);
        }
        state.stats.bytes += column.bytes;
        state.entries.insert(
            key,
            Entry {
                column: column.clone(),
                used: clock,
            },
        );
        column
    }

    /// Count columns against the limit of `pool`; the first one attached stays.
    fn attach(&self, pool: &Arc<dyn MemoryPool>) {
        if let Some(pool) = QueryPool::of(pool)
            && self.pool.set(pool.clone()).is_ok()
        {
            let cache: Weak<dyn Evict> = Arc::downgrade(&self.state) as _;
            pool.watch(Rank::Column, cache);
        }
    }

    /// Bytes of decoded columns one scan may use.
    fn limit(&self) -> u64 {
        match self.pool.get() {
            Some(pool) => self.capacity.min(pool.limit() / 2),
            None => self.capacity,
        }
    }

    /// Room for `bytes` more columns: `None` if there is none. Nothing is
    /// charged without a pool.
    fn make_room(&self, bytes: u64) -> Option<Option<Charge>> {
        let Some(pool) = self.pool.get() else {
            return Some(None);
        };
        let missing = || (self.live.load(Ordering::Relaxed) + bytes).saturating_sub(self.limit());
        if missing() > 0 {
            self.state.evict(missing());
        }
        if missing() > 0 {
            return None;
        }
        pool.cache_evicting(bytes).map(Some)
    }

    /// Keep `charge` as long as any buffer of `column` lives.
    fn charged(&self, column: Column, charge: &mut Option<Charge>) -> Result<Column> {
        let Some(charge) = charge else {
            return Ok(column);
        };
        self.live.fetch_add(column.bytes, Ordering::Relaxed);
        let held = Arc::new(Held {
            live: self.live.clone(),
            bytes: column.bytes,
            _charge: Mutex::new(charge.split(column.bytes)),
        });
        let arrays = column.arrays.iter();
        Ok(Column {
            arrays: arrays
                .map(|a| wrap_data(a.to_data(), &held).map(make_array))
                .collect::<Result<_>>()?,
            bytes: column.bytes,
        })
    }

    fn direct(&self) {
        self.state.lock().unwrap().stats.direct_scans += 1;
    }
}

impl Evict for Mutex<State> {
    fn evict(&self, bytes: u64) {
        let mut freed = 0;
        let mut dropped = Vec::new();
        let mut state = self.lock().unwrap();
        while freed < bytes {
            let unused = state.entries.iter().filter(|(_, entry)| !entry.in_use());
            let oldest = unused.min_by_key(|(_, entry)| entry.used);
            let Some(oldest) = oldest.map(|(key, _)| key.clone()) else {
                break;
            };
            dropped.push(state.entries[&oldest].column.clone());
            freed += state.entries[&oldest].column.bytes;
            state.remove(&oldest);
        }
        drop(state);
        drop(dropped);
    }
}

impl State {
    fn remove(&mut self, key: &Key) {
        if let Some(entry) = self.entries.remove(key) {
            self.stats.bytes -= entry.column.bytes;
            self.stats.evictions += 1;
        }
    }
}

/// One file of a scan, with its decoded footer.
#[derive(Clone)]
struct File {
    version: Version,
    metadata: ArrowReaderMetadata,
}

/// Parquet files under one URL, read through a [`ColumnCache`].
pub struct ParquetTable {
    files: ListingTable,
    cache: ColumnCache,
    /// Footers of the files of the last scan.
    footers: Mutex<HashMap<Version, ArrowReaderMetadata>>,
}

impl fmt::Debug for ParquetTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetTable")
            .field("paths", self.files.table_paths())
            .field("cache", &self.cache)
            .finish_non_exhaustive()
    }
}

impl ParquetTable {
    /// The files at `url`: a path or URL of one file or of a directory. The
    /// schema is read from the files.
    pub async fn try_new(
        state: &dyn Session,
        url: impl AsRef<str>,
        cache: ColumnCache,
    ) -> Result<Self> {
        let config = ListingTableConfig::new(ListingTableUrl::parse(url)?)
            .with_listing_options(options(state))
            .infer_partitions_from_path(state)
            .await?
            .infer_schema(state)
            .await?;
        Self::from_listing(ListingTable::try_new(config)?, cache)
    }

    /// The files at `urls`, in that order, whose columns are `schema`. What
    /// `before` knows about files that are also its own is not read again.
    #[cfg(feature = "database")]
    pub(crate) fn of_files(
        urls: Vec<ListingTableUrl>,
        schema: SchemaRef,
        cache: ColumnCache,
        before: Option<&Self>,
    ) -> Result<Self> {
        let options = ListingOptions::new(Arc::new(ParquetFormat::new()));
        let config = ListingTableConfig::new_with_multi_paths(urls)
            .with_listing_options(options)
            .with_schema(schema);
        let table = Self::from_listing(ListingTable::try_new(config)?, cache)?;
        if let Some(before) = before {
            *table.footers.lock().unwrap() = before.footers.lock().unwrap().clone();
        }
        Ok(table)
    }

    /// Read an existing listing of Parquet files through `cache`.
    pub fn from_listing(files: ListingTable, cache: ColumnCache) -> Result<Self> {
        if files.options().format.get_ext() != "parquet" {
            return exec_err!("Cuberel ParquetTable needs a listing of Parquet files");
        }
        Ok(Self {
            files,
            cache,
            footers: Mutex::default(),
        })
    }

    /// The current files, by path, so that every scan sees the same rows in
    /// the same order. DataFusion's own listing may come from a cache that
    /// misses new files.
    async fn list(&self, store: &dyn ObjectStore, state: &dyn Session) -> Result<Vec<ObjectMeta>> {
        let ignore = state
            .config_options()
            .execution
            .listing_table_ignore_subdirectory;
        let extension = &self.files.options().file_extension;
        let mut found = Vec::new();
        for url in self.files.table_paths() {
            match if url.is_collection() {
                None
            } else {
                match store.head(url.prefix()).await {
                    Ok(meta) => Some(meta),
                    Err(::datafusion::object_store::Error::NotFound { .. }) => None,
                    Err(e) => return Err(e.into()),
                }
            } {
                Some(meta) => found.push(meta),
                None => {
                    let listed: Vec<ObjectMeta> =
                        store.list(Some(url.prefix())).try_collect().await?;
                    found.extend(listed.into_iter().filter(|meta| {
                        meta.location.as_ref().ends_with(extension.as_str())
                            && url.contains(&meta.location, ignore)
                    }));
                }
            }
        }
        // Paths may overlap, and empty files are markers, as in ListingTable.
        found.retain(|meta| meta.size > 0);
        found.sort_by(|a, b| a.location.cmp(&b.location));
        found.dedup_by(|a, b| a.location == b.location);
        Ok(found)
    }

    async fn footers(
        &self,
        store: &Arc<dyn ObjectStore>,
        name: &str,
        files: &[ObjectMeta],
        concurrency: usize,
    ) -> Result<Vec<File>> {
        let known = std::mem::take(&mut *self.footers.lock().unwrap());
        let schema = self.files.schema();
        let mut reads = Vec::with_capacity(files.len());
        for meta in files {
            let version = Version::of(name, meta);
            let known = known.get(&version).cloned();
            let (store, schema) = (store.clone(), schema.clone());
            reads.push(async move {
                let metadata = match known {
                    Some(metadata) => metadata,
                    None => footer(store, meta, &schema).await?,
                };
                Ok::<_, DataFusionError>(File { version, metadata })
            });
        }
        let read = stream::iter(reads)
            .buffered(concurrency)
            .try_collect::<Vec<_>>()
            .await?;
        *self.footers.lock().unwrap() = read
            .iter()
            .map(|f| (f.version.clone(), f.metadata.clone()))
            .collect();
        Ok(read)
    }

    /// A memory scan of `projection`, or `None` when it has to read the files.
    async fn cached(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        limit: Option<usize>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let schema = self.files.schema();
        let projected: SchemaRef = match projection {
            Some(p) => Arc::new(schema.project(p)?),
            None => schema.clone(),
        };
        let names: HashSet<&String> = projected.fields().iter().map(|f| f.name()).collect();
        if self.cache.capacity == 0
            || names.is_empty()
            || names.len() != projected.fields().len()
            || projected.fields().iter().any(|f| f.data_type().is_nested())
            || !self.files.options().table_partition_cols.is_empty()
            // A declared order plans merges the memory scan would not offer.
            || !self.files.options().file_sort_order.is_empty()
        {
            return Ok(None);
        }
        let Some(url) = self.files.table_paths().first() else {
            return Ok(None);
        };
        let store = state.runtime_env().object_store(url)?;
        let name = url.object_store().to_string();
        let partitions = state.config().target_partitions().max(1);
        let listed = self.list(store.as_ref(), state).await?;
        let files = self.footers(&store, &name, &listed, partitions * 4).await?;

        let key = |file: &File, column: usize| Key {
            file: file.version.clone(),
            column: projected.field(column).name().clone(),
            data_type: projected.field(column).data_type().clone(),
        };
        let width = projected.fields().len();
        let lookup = |cache: &ColumnCache| -> Vec<Vec<Option<Arc<Column>>>> {
            files
                .iter()
                .map(|file| (0..width).map(|c| cache.get(&key(file, c))).collect())
                .collect()
        };
        let complete =
            |columns: &[Vec<Option<Arc<Column>>>]| columns.iter().flatten().all(Option::is_some);
        let mut columns = lookup(&self.cache);
        if !complete(&columns) {
            // A few rows are cheaper to read than whole columns.
            let estimate = |wanted: &dyn Fn(usize, usize) -> bool| -> u64 {
                let all = (0..files.len()).flat_map(|f| (0..width).map(move |c| (f, c)));
                all.filter(|&(f, c)| wanted(f, c))
                    .map(|(f, c)| decoded_bytes(&files[f], projected.field(c)))
                    .sum()
            };
            if limit.is_some() || estimate(&|_, _| true) > self.cache.limit() {
                return Ok(None);
            }
            let _decoding = self.cache.decoding.lock().await;
            columns = lookup(&self.cache);
            if !complete(&columns) {
                let missing: Vec<(usize, usize)> = (0..files.len())
                    .flat_map(|f| (0..width).map(move |c| (f, c)))
                    .filter(|&(f, c)| columns[f][c].is_none())
                    .collect();
                let Some(mut charge) = self
                    .cache
                    .make_room(estimate(&|f, c| columns[f][c].is_none()))
                else {
                    return Ok(None);
                };
                let decoded = self
                    .decode(&store, &files, &projected, &missing, partitions)
                    .await?;
                for ((f, c), column) in missing.into_iter().zip(decoded) {
                    let column = self.cache.charged(column, &mut charge)?;
                    columns[f][c] = Some(self.cache.insert(key(&files[f], c), Arc::new(column)));
                }
            }
        }
        let mut batches = Vec::new();
        for (file, columns) in files.iter().zip(columns) {
            let columns: Vec<Arc<Column>> = columns.into_iter().flatten().collect();
            let count = columns[0].arrays.len();
            if columns.iter().any(|c| c.arrays.len() != count) {
                return exec_err!("columns of {} do not align", file.version.path);
            }
            for i in 0..count {
                let arrays: Vec<ArrayRef> = columns.iter().map(|c| c.arrays[i].clone()).collect();
                batches.push(RecordBatch::try_new_with_options(
                    projected.clone(),
                    arrays,
                    &RecordBatchOptions::new(),
                )?);
            }
        }
        let plan = MemorySourceConfig::try_new_exec(&split(batches, partitions), projected, None)?;
        Ok(Some(plan))
    }

    /// Decode `missing` (file, column) pairs, row groups in parallel.
    async fn decode(
        &self,
        store: &Arc<dyn ObjectStore>,
        files: &[File],
        schema: &SchemaRef,
        missing: &[(usize, usize)],
        concurrency: usize,
    ) -> Result<Vec<Column>> {
        let groups: Vec<(usize, usize)> = missing
            .iter()
            .enumerate()
            .flat_map(|(m, (f, _))| {
                (0..files[*f].metadata.metadata().num_row_groups()).map(move |g| (m, g))
            })
            .collect();
        let mut tasks = Vec::with_capacity(groups.len());
        for &(m, group) in &groups {
            let (f, column) = missing[m];
            let (store, file, schema) = (store.clone(), files[f].clone(), schema.clone());
            let task = async move { decode_group(store, file, &schema, column, group).await };
            // A task of its own: decoding is CPU work, and `buffered` alone
            // would run all of it on the planning thread.
            tasks.push(async move {
                ::datafusion::common::runtime::SpawnedTask::spawn(task)
                    .await
                    .map_err(|e| exec_datafusion_err!("Parquet decode task failed: {e}"))?
            });
        }
        let parts: Vec<Vec<ArrayRef>> = stream::iter(tasks)
            .buffered(concurrency)
            .try_collect()
            .await?;
        let mut columns: Vec<Vec<ArrayRef>> = vec![Vec::new(); missing.len()];
        for ((m, _), part) in groups.into_iter().zip(parts) {
            columns[m].extend(part);
        }
        // The reads above are separate requests: none may have seen another
        // version of its file.
        let read: HashSet<usize> = missing.iter().map(|(f, _)| *f).collect();
        for file in read.into_iter().map(|f| &files[f].version) {
            let now = store.head(&file.path).await?;
            if Version::of(&file.store, &now) != *file {
                return exec_err!("{} changed while it was being read", file.path);
            }
        }
        Ok(columns
            .into_iter()
            .map(|arrays| Column {
                bytes: buffer_bytes(&arrays),
                arrays,
            })
            .collect())
    }
}

/// The listing options of a table of Parquet files in this session.
fn options(state: &dyn Session) -> ListingOptions {
    let format = ParquetFormat::new().with_options(state.table_options().parquet.clone());
    ListingOptions::new(Arc::new(format)).with_file_extension(".parquet")
}

/// One file of an object store.
struct Reader {
    store: Arc<dyn ObjectStore>,
    path: Path,
    size: u64,
}

impl AsyncFileReader for Reader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ParquetError>> {
        async move { Ok(self.store.get_range(&self.path, range).await?) }.boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ParquetError>> {
        async move { Ok(self.store.get_ranges(&self.path, &ranges).await?) }.boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>, ParquetError>> {
        async move {
            let size = self.size;
            let reader = ParquetMetaDataReader::new()
                .with_metadata_options(options.map(|o| o.metadata_options().clone()))
                // Most footers fit, which saves a second request.
                .with_prefetch_hint(Some(64 * 1024));
            Ok(Arc::new(reader.load_and_finish(self, size).await?))
        }
        .boxed()
    }
}

async fn footer(
    store: Arc<dyn ObjectStore>,
    meta: &ObjectMeta,
    table: &Schema,
) -> Result<ArrowReaderMetadata> {
    let mut reader = Reader {
        store,
        path: meta.location.clone(),
        size: meta.size,
    };
    let metadata = ArrowReaderMetadata::load_async(&mut reader, ArrowReaderOptions::new()).await?;
    // Decode strings straight into the table's view types, and INT96 into its
    // unit: in nanoseconds, years after 2262 wrap around.
    let int96 = |name: &str| {
        let columns = metadata.parquet_schema().columns().iter();
        columns
            .filter(|c| c.path().parts() == [name])
            .any(|c| c.physical_type() == Type::INT96)
    };
    let mut changed = false;
    let fields: Vec<Field> = metadata
        .schema()
        .fields()
        .iter()
        .map(|field| {
            let wanted = table.field_with_name(field.name()).map(Field::data_type);
            let decoded = match (field.data_type(), wanted) {
                (DataType::Utf8 | DataType::LargeUtf8, Ok(DataType::Utf8View)) => {
                    DataType::Utf8View
                }
                (DataType::Binary | DataType::LargeBinary, Ok(DataType::BinaryView)) => {
                    DataType::BinaryView
                }
                (DataType::Timestamp(..), Ok(wanted @ DataType::Timestamp(..)))
                    if int96(field.name()) =>
                {
                    wanted.clone()
                }
                _ => return field.as_ref().clone(),
            };
            changed = true;
            field.as_ref().clone().with_data_type(decoded)
        })
        .collect();
    if !changed {
        return Ok(metadata);
    }
    let schema = Schema::new_with_metadata(fields, metadata.schema().metadata().clone());
    Ok(ArrowReaderMetadata::try_new(
        metadata.metadata().clone(),
        ArrowReaderOptions::new().with_schema(Arc::new(schema)),
    )?)
}

/// Column `column` of `schema` in one row group; NULLs where the file does
/// not have it.
async fn decode_group(
    store: Arc<dyn ObjectStore>,
    file: File,
    schema: &Schema,
    column: usize,
    group: usize,
) -> Result<Vec<ArrayRef>> {
    let field = schema.field(column);
    let metadata = &file.metadata;
    let Ok(root) = metadata.schema().index_of(field.name()) else {
        let rows = metadata.metadata().row_group(group).num_rows() as usize;
        return Ok((0..rows)
            .step_by(DECODE_ROWS)
            .map(|start| new_null_array(field.data_type(), DECODE_ROWS.min(rows - start)))
            .collect());
    };
    let reader = Reader {
        store,
        path: file.version.path.clone(),
        size: file.version.size,
    };
    let mask = ProjectionMask::roots(metadata.parquet_schema(), [root]);
    // The decoder allocates whole batches, however few rows the group has.
    let rows = metadata.metadata().row_group(group).num_rows() as usize;
    let batches = ParquetRecordBatchStreamBuilder::new_with_metadata(reader, metadata.clone())
        .with_projection(mask)
        .with_row_groups(vec![group])
        .with_batch_size(DECODE_ROWS.min(rows).max(1))
        .build()?
        .try_collect::<Vec<_>>()
        .await?;
    batches
        .iter()
        .map(|batch| {
            let array = batch.column(0);
            if array.data_type() == field.data_type() {
                Ok(array.clone())
            } else {
                // Not a NULL where the table's type cannot hold the value.
                let options = CastOptions {
                    safe: false,
                    ..Default::default()
                };
                Ok(cast_with_options(array, field.data_type(), &options)?)
            }
        })
        .collect()
}

/// Estimated bytes of one decoded column. Views take 16 bytes a row and keep
/// the text of their pages; other types have a fixed width.
fn decoded_bytes(file: &File, field: &Field) -> u64 {
    let metadata = file.metadata.metadata();
    let rows: i64 = metadata.row_groups().iter().map(|g| g.num_rows()).sum();
    let rows = rows.max(0) as u64;
    if let Some(width) = field.data_type().primitive_width() {
        return rows * width as u64;
    }
    let encoded = |group: &RowGroupMetaData| -> u64 {
        group
            .columns()
            .iter()
            .filter(|c| c.column_path().parts().first() == Some(field.name()))
            .map(|c| c.uncompressed_size().max(0) as u64)
            .sum()
    };
    rows * 16 + metadata.row_groups().iter().map(encoded).sum::<u64>()
}

/// Bytes of the distinct buffers behind `arrays`: views of one page share it.
fn buffer_bytes(arrays: &[ArrayRef]) -> u64 {
    let mut seen = HashSet::new();
    let mut bytes = 0;
    for array in arrays {
        let data = array.to_data();
        for buffer in data
            .buffers()
            .iter()
            .chain(data.nulls().map(|n| n.buffer()))
        {
            if seen.insert(buffer.data_ptr()) {
                bytes += buffer.capacity() as u64;
            }
        }
    }
    bytes
}

/// `batches` in `partitions` runs of about equal rows, in order.
fn split(batches: Vec<RecordBatch>, partitions: usize) -> Vec<Vec<RecordBatch>> {
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut parts = vec![Vec::new(); partitions];
    let mut before = 0;
    for batch in batches {
        let rows = batch.num_rows();
        // By the middle row, so that one large batch does not leave a gap.
        let at = (before + rows / 2) * partitions / total.max(1);
        parts[at.min(partitions - 1)].push(batch);
        before += rows;
    }
    parts
}

#[async_trait::async_trait]
impl TableProvider for ParquetTable {
    fn schema(&self) -> SchemaRef {
        self.files.schema()
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.files.constraints()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn get_table_definition(&self) -> Option<&str> {
        self.files.get_table_definition()
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.files.get_column_default(column)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if let Some(plan) = self.cached(state, projection, limit).await? {
            return Ok(plan);
        }
        self.cache.direct();
        // A listing from before files were added or replaced would read the
        // wrong ones.
        if let Some(cache) = state.runtime_env().cache_manager.get_list_files_cache() {
            cache.clear();
        }
        self.files.scan(state, projection, filters, limit).await
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        self.files.supports_filters_pushdown(filters)
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.files.insert_into(state, input, op).await
    }
}

/// Register the Parquet files at `url` as table `name`, read through `cache`.
pub async fn register_parquet(
    ctx: &SessionContext,
    name: &str,
    url: &str,
    cache: &ColumnCache,
) -> Result<()> {
    cache.attach(&ctx.runtime_env().memory_pool);
    let table = ParquetTable::try_new(&ctx.state(), url, cache.clone()).await?;
    ctx.register_table(name, Arc::new(table))?;
    Ok(())
}

/// Tables of Parquet files read through `cache`; other providers unchanged.
fn through(table: Arc<dyn TableProvider>, cache: &ColumnCache) -> Result<Arc<dyn TableProvider>> {
    match table.downcast_ref::<ListingTable>() {
        Some(listing) if listing.options().format.get_ext() == "parquet" => Ok(Arc::new(
            ParquetTable::from_listing(listing.clone(), cache.clone())?,
        )),
        _ => Ok(table),
    }
}

/// `CREATE EXTERNAL TABLE ... STORED AS PARQUET` through a column cache.
#[derive(Debug)]
struct ExternalTables {
    inner: Arc<dyn TableProviderFactory>,
    cache: ColumnCache,
}

#[async_trait::async_trait]
impl TableProviderFactory for ExternalTables {
    async fn create(
        &self,
        state: &dyn Session,
        command: &CreateExternalTable,
    ) -> Result<Arc<dyn TableProvider>> {
        through(self.inner.create(state, command).await?, &self.cache)
    }
}

/// `SELECT ... FROM 'file.parquet'` through a column cache.
#[derive(Debug)]
struct UrlTables {
    inner: DynamicListTableFactory,
    cache: ColumnCache,
}

#[async_trait::async_trait]
impl UrlTableFactory for UrlTables {
    async fn try_new(&self, url: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        self.inner
            .try_new(url)
            .await?
            .map(|table| through(table, &self.cache))
            .transpose()
    }
}

/// Scan the files directly in a query that asks where its rows come from.
#[derive(Debug)]
struct SourceFunctions;

impl OptimizerRule for SourceFunctions {
    fn name(&self) -> &str {
        "cuberel_source_functions"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let asks = |expr: &Expr| {
            matches!(expr, Expr::ScalarFunction(f)
                if matches!(f.name(), "file_row_index" | "input_file_name"))
        };
        let mut found = false;
        plan.apply_with_subqueries(|node| {
            node.apply_expressions(|expr| {
                found |= expr.exists(|e| Ok(asks(e)))?;
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        if !found {
            return Ok(Transformed::no(plan));
        }
        plan.transform_up_with_subqueries(|node| {
            let LogicalPlan::TableScan(mut scan) = node else {
                return Ok(Transformed::no(node));
            };
            let provider = source_as_provider(&scan.source)?;
            let table = provider.downcast_ref::<ParquetTable>();
            let Some(table) = table.filter(|table| table.cache.capacity > 0) else {
                return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
            };
            let direct = ParquetTable::from_listing(table.files.clone(), ColumnCache::new(0))?;
            scan.source = provider_as_source(Arc::new(direct));
            Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
        })
    }
}

/// Read every Parquet file of `ctx` through `cache`: tables made by
/// `CREATE EXTERNAL TABLE ... STORED AS PARQUET`, and paths or URLs used as
/// table names, as in `SELECT * FROM 'data/*.parquet'`. Paths to other file
/// formats this build reads work as table names too.
pub fn enable_parquet(ctx: SessionContext, cache: &ColumnCache) -> SessionContext {
    let urls = Arc::new(UrlTables {
        inner: DynamicListTableFactory::default(),
        cache: cache.clone(),
    });
    cache.attach(&ctx.runtime_env().memory_pool);
    // `file_row_index()` and `input_file_name()` exist only in file scans.
    ctx.add_optimizer_rule(Arc::new(SourceFunctions));
    let state = ctx.state();
    let catalogs = Arc::new(DynamicFileCatalog::new(
        state.catalog_list().clone(),
        urls.clone(),
    ));
    let mut builder = ctx.into_state_builder().with_catalog_list(catalogs);
    let factories = builder.table_factories().get_or_insert_default();
    let inner = factories
        .get("PARQUET")
        .cloned()
        .unwrap_or_else(|| Arc::new(ListingTableFactory::new()));
    factories.insert(
        "PARQUET".into(),
        Arc::new(ExternalTables {
            inner,
            cache: cache.clone(),
        }),
    );
    let ctx = SessionContext::from(builder.build());
    urls.inner.session_store().with_state(ctx.state_weak_ref());
    ctx
}
