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
//!
//! # Narrow columns
//!
//! The columns of a scan that only feeds an aggregate with few groups are
//! kept in fewer bytes ([`super::narrow`]), as [`FusedScans`] finds before the
//! table is scanned, and so are the decimals that joins only take along
//! ([`CarriedColumns`]). Other scans of the same column need its SQL type and
//! get an entry of their own, which is made from the narrow one without
//! reading the file again, and the other way around.
//!
//! # Few rows of many columns
//!
//! A query that keeps few rows by some order reads the columns that tell which
//! ones first, and the others only at these rows ([`top_rows`]).
use super::{
    QueryPool,
    narrow::{self, Chunk, NarrowSource},
    pool::{Charge, Evict, Rank},
    resources::wrap_data,
    text::{self, AsText},
};
use ::datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, AsArray, RecordBatch, RecordBatchOptions, make_array, new_null_array,
        },
        compute::{CastOptions, cast_with_options, concat},
        datatypes::{DataType, Field, Schema, SchemaRef},
    },
    catalog::{DynamicFileCatalog, Session, TableProvider, TableProviderFactory, UrlTableFactory},
    common::{
        Constraints, DataFusionError, JoinType, Result, exec_err,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{
        dynamic_file::DynamicListTableFactory,
        file_format::parquet::ParquetFormat,
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
        listing_table_factory::ListingTableFactory,
        memory::MemorySourceConfig,
        physical_plan::FileScanConfig,
        provider_as_source,
        source::DataSourceExec,
        source_as_provider,
    },
    execution::{memory_pool::MemoryPool, session_state::SessionStateBuilder},
    logical_expr::{
        Aggregate, CreateExternalTable, Expr, ExprSchemable, LogicalPlan, Operator,
        TableProviderFilterPushDown, TableScan, TableSource, TableType, dml::InsertOp,
    },
    object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, path::Path},
    optimizer::{OptimizerConfig, OptimizerRule},
    parquet::{
        arrow::{
            ParquetRecordBatchStreamBuilder, ProjectionMask,
            arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions},
            async_reader::AsyncFileReader,
        },
        basic::{ConvertedType, Type},
        errors::ParquetError,
        file::{
            metadata::{
                ColumnChunkMetaData, ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData,
            },
            statistics::Statistics,
        },
    },
    physical_expr::{
        PhysicalExpr,
        expressions::{CastExpr, Column as ColumnExpr},
    },
    physical_plan::{ExecutionPlan, projection::ProjectionExec},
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

mod top_rows;
#[cfg(feature = "database")]
pub(crate) use top_rows::holding;
use top_rows::{Top, TopRows};

/// Rows of one decoded batch: large enough that a big table is thousands of
/// arrays rather than hundreds of thousands. Scans split them again.
const DECODE_ROWS: usize = 64 * 1024;
/// Values an integer key may take for its groups to be few.
const FEW_KEYS: i128 = 4096;
/// Estimated bytes of columns from which the first query that needs them, and
/// scans nothing else, reads the files instead of keeping them.
const FIRST_SCAN: u64 = 16 << 20;
/// Columns to remember that a query needed.
const ASKED: usize = 64 * 1024;
/// Arrays of a cached column that one task converts to its other form.
const CONVERTED_ARRAYS: usize = 16;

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
    /// Whether the arrays may have narrower types.
    narrow: bool,
}

impl Key {
    fn of(file: &File, field: &Field, narrow: bool) -> Self {
        Self {
            file: file.version.clone(),
            column: field.name().clone(),
            data_type: field.data_type().clone(),
            narrow,
        }
    }
}

/// The aggregate a scan is read for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Summary {
    /// The columns it groups by.
    keys: Vec<String>,
    /// Rows from which it is fused.
    min_rows: u64,
}

/// Columns whose values a query only takes along to the rows that its joins
/// and filters keep.
#[derive(Clone, Debug)]
struct Carried {
    /// With the aggregates of the same query that read the column from a scan
    /// of their own.
    columns: Arc<HashMap<String, Vec<Summary>>>,
    /// Rows from which they are kept narrow.
    min_rows: u64,
}

impl Carried {
    /// Those of the table of `files` to keep narrow. A column that an aggregate
    /// needs in its own type is not: it would be there twice.
    fn narrow(&self, files: &[File], schema: &Schema) -> HashSet<&str> {
        let rows = |f: &File| f.metadata.metadata().file_metadata().num_rows().max(0) as u64;
        if files.iter().map(rows).sum::<u64>() < self.min_rows {
            return HashSet::new();
        }
        let narrow = |summaries: &[Summary]| summaries.iter().all(|s| s.fits(files, schema));
        let columns = self.columns.iter().filter(|(_, s)| narrow(s));
        columns.map(|(name, _)| name.as_str()).collect()
    }
}

tokio::task_local! {
    /// Of the scan being planned, however many providers wrap the table.
    static SUMMARY: Summary;
    /// Of the scan being planned: the columns joins only carry.
    static CARRIED: Carried;
    /// Set if the scan being planned is the only one of its query.
    static ALONE: ();
    /// The rows of the scan being planned that its query keeps.
    static TOP: Top;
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
    /// Columns that a query needed and did not keep.
    asked: HashSet<Key>,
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
    /// [`FIRST_SCAN`], less in tests.
    first_scan: u64,
    /// Arrays are joined up to this many rows.
    array_rows: usize,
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
            first_scan: FIRST_SCAN,
            array_rows: 0,
        }
    }

    /// Join the arrays of a decoded column while they have at most `rows` rows
    /// together. Scans return batches of up to that size, if the session's
    /// batch size allows it, and so make fewer device requests. By default
    /// arrays have 65,536 rows, or those of a smaller row group.
    pub fn with_array_rows(mut self, rows: usize) -> Self {
        self.array_rows = rows;
        self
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
        state.asked.clear();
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

    /// Column `key` without counting a hit or a miss.
    fn peek(&self, key: &Key) -> Option<Arc<Column>> {
        let state = self.state.lock().unwrap();
        state.entries.get(key).map(|entry| entry.column.clone())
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
        while missing() > 0 {
            self.state.evict(missing());
            // Uploads, join tables and dictionaries keep the columns they were
            // made from.
            if missing() > 0 && !pool.evict_users() {
                return None;
            }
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

    /// Whether earlier queries needed all of `keys`.
    fn asked_before(&self, keys: Vec<Key>) -> bool {
        let mut state = self.state.lock().unwrap();
        if state.asked.len() + keys.len() > ASKED {
            state.asked.clear();
        }
        let before = state.asked.len();
        state.asked.extend(keys);
        state.asked.len() == before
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

/// What a scan reads.
struct Listed {
    store: Arc<dyn ObjectStore>,
    files: Vec<File>,
    /// The columns it returns.
    schema: SchemaRef,
    partitions: usize,
}

/// Parquet files under one URL, read through a [`ColumnCache`].
pub struct ParquetTable {
    files: ListingTable,
    cache: ColumnCache,
    /// Footers of the files of the last scan.
    footers: Mutex<HashMap<Version, ArrowReaderMetadata>>,
}

/// Where a column that is not cached comes from.
enum Missing {
    File,
    /// The same column in its other form.
    Cached(Arc<Column>),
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

    /// The current files for a scan of `projection`, or `None` if its columns
    /// cannot be kept.
    async fn listed(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
    ) -> Result<Option<Listed>> {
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
        Ok(Some(Listed {
            store,
            files,
            schema: projected,
            partitions,
        }))
    }

    /// Every column of `schema` of each file, decoded now if it is not kept
    /// yet, or `None` when the query has to read the files. `alone`: it scans
    /// nothing else. `narrows` tells for every column whether its arrays may
    /// have narrower types.
    async fn columns(
        &self,
        listed: &Listed,
        projected: &SchemaRef,
        limit: Option<usize>,
        narrows: &[bool],
        alone: bool,
    ) -> Result<Option<Vec<Vec<Arc<Column>>>>> {
        let Listed {
            store,
            files,
            partitions,
            ..
        } = listed;
        let key =
            |file: &File, column: usize| Key::of(file, projected.field(column), narrows[column]);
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
                    .map(|(f, c)| match narrows[c] {
                        true => narrow_bytes(&files[f], projected.field(c)),
                        false => decoded_bytes(&files[f], projected.field(c)),
                    })
                    .sum()
            };
            if limit.is_some() || estimate(&|_, _| true) > self.cache.limit() {
                return Ok(None);
            }
            // Keeping a column takes much longer than reading it once: all of
            // its memory is new, and nothing is pruned. The second query that
            // needs it makes up for that, but the first may be the last. Narrow
            // columns are cheap to keep, and joins gain from what is known
            // about kept ones.
            let alone = alone && !narrows.contains(&true);
            let missing = |f: usize, c: usize| {
                let key = key(&files[f], c);
                columns[f][c].is_none()
                    && self
                        .cache
                        .peek(&Key {
                            narrow: true,
                            ..key
                        })
                        .is_none()
            };
            if alone && estimate(&missing) >= self.cache.first_scan {
                let all = (0..files.len()).flat_map(|f| (0..width).map(move |c| (f, c)));
                let keys = all.filter(|&(f, c)| missing(f, c));
                let keys = keys.map(|(f, c)| key(&files[f], c)).collect();
                if !self.cache.asked_before(keys) {
                    return Ok(None);
                }
            }
            let _decoding = self.cache.decoding.lock().await;
            columns = lookup(&self.cache);
            if !complete(&columns) {
                let missing: Vec<(usize, usize, Missing)> = (0..files.len())
                    .flat_map(|f| (0..width).map(move |c| (f, c)))
                    .filter(|&(f, c)| columns[f][c].is_none())
                    .map(|(f, c)| {
                        let key = key(&files[f], c);
                        let other = self.cache.peek(&Key {
                            narrow: !key.narrow,
                            ..key
                        });
                        (f, c, other.map_or(Missing::File, Missing::Cached))
                    })
                    .collect();
                let Some(mut charge) = self
                    .cache
                    .make_room(estimate(&|f, c| columns[f][c].is_none()))
                else {
                    return Ok(None);
                };
                let decoded = self
                    .decode(store, files, projected, &missing, narrows, *partitions)
                    .await?;
                for ((f, c, _), column) in missing.into_iter().zip(decoded) {
                    let column = self.cache.charged(column, &mut charge)?;
                    columns[f][c] = Some(self.cache.insert(key(&files[f], c), Arc::new(column)));
                }
            }
        }
        let columns = columns
            .into_iter()
            .map(|c| c.into_iter().flatten().collect());
        Ok(Some(columns.collect()))
    }

    /// A memory scan of `projection`, or `None` when it has to read the files.
    async fn cached(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        limit: Option<usize>,
        summary: Option<Summary>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(listed) = self.listed(state, projection).await? else {
            return Ok(None);
        };
        let (files, partitions) = (&listed.files, listed.partitions);
        let projected = listed.schema.clone();
        let summary = summary.filter(|s| partitions > 1 && s.fits(files, &projected));
        let alone = ALONE.try_with(|()| ()).is_ok();
        let carried = CARRIED.try_with(Clone::clone).ok();
        let carried = carried.as_ref().filter(|_| partitions > 1);
        let carried = carried.map(|c| c.narrow(files, &self.schema()));
        let carried = carried.unwrap_or_default();
        let narrows: Vec<bool> = (projected.fields().iter())
            .map(|field| {
                (summary.is_some() || carried.contains(field.name().as_str()))
                    && narrow::supported(field.data_type())
            })
            .collect();
        let columns = self
            .columns(&listed, &projected, limit, &narrows, alone)
            .await?;
        let Some(columns) = columns else {
            return Ok(None);
        };
        let mut chunks = Vec::new();
        for (file, columns) in files.iter().zip(&columns) {
            chunks.extend(aligned(file, columns)?);
        }
        if narrows.contains(&true) {
            let wide = |c: usize, chunk: &Chunk| {
                !narrow::is_narrow(&chunk.columns[c], projected.field(c).data_type())
            };
            // Strings that take no codes make many groups.
            let many = |c: usize| {
                let field = projected.field(c);
                *field.data_type() == DataType::Utf8View
                    && summary
                        .as_ref()
                        .is_some_and(|s| s.keys.contains(field.name()))
                    && chunks.iter().any(|chunk| wide(c, chunk))
            };
            let mut columns = 0..projected.fields().len();
            if columns.clone().any(many) {
                return Box::pin(self.cached(state, projection, limit, None)).await;
            }
            if columns.any(|c| chunks.iter().any(|chunk| !wide(c, chunk))) {
                let source = NarrowSource::new(split(chunks, partitions), projected);
                return Ok(Some(DataSourceExec::from_data_source(source)));
            }
        }
        Ok(Some(in_memory(chunks, partitions, projected)?))
    }

    /// The strings of `projection` that some file stores as bytes and does not
    /// call text. DataFusion's scan takes them for UTF-8 without a check.
    async fn unchecked(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
    ) -> Result<HashSet<String>> {
        let schema = self.files.schema();
        let fields = schema.fields().iter().enumerate();
        let mut strings = fields
            .filter(|(i, _)| projection.is_none_or(|p| p.contains(i)))
            .map(|(_, field)| field)
            .filter(|field| field.data_type().is_string())
            .map(|field| field.name().clone())
            .collect::<HashSet<_>>();
        let Some(url) = self.files.table_paths().first() else {
            return Ok(HashSet::new());
        };
        if strings.is_empty() {
            return Ok(strings);
        }
        let store = state.runtime_env().object_store(url)?;
        let name = url.object_store().to_string();
        let listed = self.list(store.as_ref(), state).await?;
        let concurrency = state.config().target_partitions().max(1) * 4;
        let files = self.footers(&store, &name, &listed, concurrency).await?;
        strings.retain(|name| {
            files.iter().any(|file| {
                let columns = file.metadata.parquet_schema().columns().iter();
                columns
                    .filter(|c| c.path().parts() == [name.as_str()])
                    .any(|c| {
                        c.physical_type() == Type::BYTE_ARRAY
                            && c.converted_type() != ConvertedType::UTF8
                    })
            })
        });
        Ok(strings)
    }

    /// The same files, with the columns `names` as bytes.
    fn as_bytes(&self, state: &dyn Session, names: &HashSet<String>) -> Result<ListingTable> {
        let options = self.files.options();
        let schema = self.files.schema();
        // Partition columns come last, and not from the files.
        let stored = schema.fields().len() - options.table_partition_cols.len();
        let fields = schema.fields().iter().take(stored).map(|field| {
            let field = field.as_ref().clone();
            match names.contains(field.name()) {
                true => field.with_data_type(DataType::BinaryView),
                false => field,
            }
        });
        let fields: Vec<Field> = fields.collect();
        let schema = Schema::new_with_metadata(fields, schema.metadata().clone());
        let config = ListingTableConfig::new_with_multi_paths(self.files.table_paths().clone())
            .with_listing_options(options.clone())
            .with_schema(Arc::new(schema));
        let statistics = state.runtime_env().cache_manager.get_file_statistic_cache();
        Ok(ListingTable::try_new(config)?.with_cache(statistics))
    }

    /// Decode `missing` (file, column) pairs, row groups in parallel, or make
    /// them from their other form. `narrows` tells for every column which one
    /// is wanted.
    async fn decode(
        &self,
        store: &Arc<dyn ObjectStore>,
        files: &[File],
        schema: &SchemaRef,
        missing: &[(usize, usize, Missing)],
        narrows: &[bool],
        concurrency: usize,
    ) -> Result<Vec<Column>> {
        /// One task's part of a column.
        enum Part {
            Group(usize),
            Arrays(Vec<ArrayRef>),
        }
        let mut work = Vec::new();
        for (m, (f, _, from)) in missing.iter().enumerate() {
            match from {
                Missing::File => {
                    let groups = files[*f].metadata.metadata().num_row_groups();
                    work.extend((0..groups).map(|group| (m, Part::Group(group))));
                }
                Missing::Cached(column) => {
                    let parts = column.arrays.chunks(CONVERTED_ARRAYS);
                    work.extend(parts.map(|part| (m, Part::Arrays(part.to_vec()))));
                }
            }
        }
        // The largest first, so that no thread is left with one at the end.
        let size = |(m, part): &(usize, Part)| match part {
            Part::Group(group) => {
                let (f, column, _) = missing[*m];
                let name = schema.field(column).name();
                let chunk = chunks_of(&files[f], name).nth(*group).flatten();
                chunk.map_or(0, ColumnChunkMetaData::uncompressed_size)
            }
            Part::Arrays(arrays) => arrays.iter().map(|a| a.len() as i64).sum(),
        };
        let mut order: Vec<usize> = (0..work.len()).collect();
        order.sort_by_cached_key(|&at| std::cmp::Reverse(size(&work[at])));
        let owners: Vec<usize> = work.iter().map(|(m, _)| *m).collect();
        let mut work: Vec<Option<(usize, Part)>> = work.into_iter().map(Some).collect();
        let mut tasks = Vec::with_capacity(work.len());
        for at in order {
            let (m, part) = work[at].take().expect("each part has one place");
            let (f, column, _) = missing[m];
            let narrows = narrows[column];
            let (store, file, schema) = (store.clone(), files[f].clone(), schema.clone());
            let task = async move {
                let arrays = match part {
                    Part::Group(group) => {
                        return decode_group(store, file, &schema, column, group, narrows).await;
                    }
                    Part::Arrays(arrays) => arrays,
                };
                let data_type = schema.field(column).data_type();
                let convert = |array: &ArrayRef| match narrows {
                    true => Ok(narrow::narrow(array)),
                    false => narrow::widen(array, data_type),
                };
                arrays.iter().map(convert).collect()
            };
            // A task of its own: decoding is CPU work, and `buffered` alone
            // would run all of it on the planning thread.
            // A browser has only that one, and no runtime.
            #[cfg(target_arch = "wasm32")]
            tasks.push(async move { Ok::<_, DataFusionError>((at, task.await?)) });
            #[cfg(not(target_arch = "wasm32"))]
            tasks.push(async move {
                let arrays: Result<Vec<ArrayRef>> =
                    ::datafusion::common::runtime::SpawnedTask::spawn(task)
                        .await
                        .map_err(|e| {
                            DataFusionError::Execution(format!("Parquet decode task failed: {e}"))
                        })?;
                Ok::<_, DataFusionError>((at, arrays?))
            });
        }
        let mut parts: Vec<(usize, Vec<ArrayRef>)> = stream::iter(tasks)
            .buffer_unordered(concurrency)
            .try_collect()
            .await?;
        parts.sort_unstable_by_key(|(at, _)| *at);
        let mut columns: Vec<Vec<ArrayRef>> = vec![Vec::new(); missing.len()];
        for (m, (_, part)) in owners.into_iter().zip(parts) {
            columns[m].extend(part);
        }
        // The reads above are separate requests: none may have seen another
        // version of its file.
        let read: HashSet<usize> = missing
            .iter()
            .filter(|(_, _, from)| matches!(from, Missing::File))
            .map(|(f, _, _)| *f)
            .collect();
        for file in read {
            unchanged(store, &files[file]).await?;
        }
        columns
            .into_iter()
            .map(|arrays| {
                let arrays = joined(arrays, self.cache.array_rows)?;
                let bytes = buffer_bytes(&arrays);
                Ok(Column { arrays, bytes })
            })
            .collect()
    }
}

/// The rows of one file from its `columns`, as they are stored.
fn aligned<'a>(
    file: &File,
    columns: &'a [Arc<Column>],
) -> Result<impl Iterator<Item = Chunk> + use<'a>> {
    let count = columns[0].arrays.len();
    if columns.iter().any(|c| c.arrays.len() != count) {
        return exec_err!("columns of {} do not align", file.version.path);
    }
    Ok((0..count).map(|i| {
        let columns: Vec<ArrayRef> = columns.iter().map(|c| c.arrays[i].clone()).collect();
        let rows = columns[0].len();
        Chunk { rows, columns }
    }))
}

/// A scan of `chunks`, whose columns have the types of `schema`.
fn in_memory(
    chunks: Vec<Chunk>,
    partitions: usize,
    schema: SchemaRef,
) -> Result<Arc<dyn ExecutionPlan>> {
    let batch = |chunk: Chunk| {
        let options = RecordBatchOptions::new();
        RecordBatch::try_new_with_options(schema.clone(), chunk.columns, &options)
    };
    let batches = split(chunks, partitions)
        .into_iter()
        .map(|part| part.into_iter().map(batch).collect::<Result<Vec<_>, _>>())
        .collect::<Result<Vec<_>, _>>()?;
    let scan: Arc<dyn ExecutionPlan> = MemorySourceConfig::try_new_exec(&batches, schema, None)?;
    Ok(scan)
}

/// Fails if `file`, which was just read, is no longer the version it was.
async fn unchanged(store: &Arc<dyn ObjectStore>, file: &File) -> Result<()> {
    let version = &file.version;
    let now = store.head(&version.path).await?;
    if Version::of(&version.store, &now) != *version {
        return exec_err!("{} changed while it was being read", version.path);
    }
    Ok(())
}

/// `arrays` with neighbors made into one while they have at most `rows` rows.
/// Only lengths decide, so the columns of a file still align.
fn joined(arrays: Vec<ArrayRef>, rows: usize) -> Result<Vec<ArrayRef>> {
    let mut result = Vec::new();
    let mut from = 0;
    while from < arrays.len() {
        let mut total = arrays[from].len();
        let mut to = from + 1;
        while to < arrays.len() && total + arrays[to].len() <= rows {
            total += arrays[to].len();
            to += 1;
        }
        result.push(match &arrays[from..to] {
            [one] => one.clone(),
            several => {
                let several: Vec<&dyn Array> = several.iter().map(AsRef::as_ref).collect();
                concat(&several)?
            }
        });
        from = to;
    }
    Ok(result)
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
                // Strings without the annotation are checked in `decode_group`.
                (
                    DataType::Binary | DataType::LargeBinary,
                    Ok(DataType::BinaryView | DataType::Utf8View),
                ) => DataType::BinaryView,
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
    narrows: bool,
) -> Result<Vec<ArrayRef>> {
    let field = schema.field(column);
    let stored = |array: ArrayRef| match narrows {
        true => narrow::narrow(&array),
        false => array,
    };
    let metadata = &file.metadata;
    let Ok(root) = metadata.schema().index_of(field.name()) else {
        let rows = metadata.metadata().row_group(group).num_rows() as usize;
        return Ok((0..rows)
            .step_by(DECODE_ROWS)
            .map(|start| {
                stored(new_null_array(
                    field.data_type(),
                    DECODE_ROWS.min(rows - start),
                ))
            })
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
        .build()?;
    // Each array is stored before the next one is decoded, so that the memory
    // of the wide ones is used again.
    batches
        .map(|batch| Ok(stored(typed(batch?.column(0), field)?)))
        .try_collect()
        .await
}

/// The values of `field` from how the decoder returns them.
fn typed(array: &ArrayRef, field: &Field) -> Result<ArrayRef> {
    if array.data_type() == field.data_type() {
        return Ok(array.clone());
    }
    if let Some(bytes) = array.as_binary_view_opt()
        && *field.data_type() == DataType::Utf8View
    {
        return Ok(Arc::new(text::checked(bytes.clone())?));
    }
    // Not a NULL where the table's type cannot hold the value.
    let options = CastOptions {
        safe: false,
        ..Default::default()
    };
    Ok(cast_with_options(array, field.data_type(), &options)?)
}

/// The chunks of column `name`, one per row group.
fn chunks_of<'a>(
    file: &'a File,
    name: &'a str,
) -> impl Iterator<Item = Option<&'a ColumnChunkMetaData>> {
    let groups = file.metadata.metadata().row_groups().iter();
    groups.map(move |group| {
        let mut columns = group.columns().iter();
        columns.find(|c| c.column_path().parts() == [name])
    })
}

/// The range of the integers, dates or unscaled decimals a file has in column
/// `name`, if its footer says so.
fn range(file: &File, name: &str) -> Option<(i128, i128)> {
    let word = |bytes: Option<&[u8]>| {
        let bytes = bytes.filter(|b| (1..=16).contains(&b.len()))?;
        let mut word = [if bytes[0] & 0x80 == 0 { 0 } else { 0xFF }; 16];
        word[16 - bytes.len()..].copy_from_slice(bytes);
        Some(i128::from_be_bytes(word))
    };
    let mut range: Option<(i128, i128)> = None;
    for chunk in chunks_of(file, name) {
        let statistics = chunk?.statistics()?;
        if statistics.null_count_opt() == Some(chunk?.num_values() as u64) {
            continue;
        }
        let (lo, hi) = match statistics {
            Statistics::Int32(s) => ((*s.min_opt()?).into(), (*s.max_opt()?).into()),
            Statistics::Int64(s) => ((*s.min_opt()?).into(), (*s.max_opt()?).into()),
            Statistics::FixedLenByteArray(s) => {
                (word(s.min_bytes_opt())?, word(s.max_bytes_opt())?)
            }
            _ => return None,
        };
        range = Some(range.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))));
    }
    range
}

/// Whether a file has few distinct values in column `name`: their codes then
/// take a byte or less.
fn few_values(file: &File, name: &str) -> bool {
    chunks_of(file, name).all(|chunk| {
        chunk.is_some_and(|c| {
            c.dictionary_page_offset().is_some()
                && c.uncompressed_size() <= c.num_values().max(4096)
        })
    })
}

/// Estimated bytes of one column in its narrow form.
fn narrow_bytes(file: &File, field: &Field) -> u64 {
    let rows = file.metadata.metadata().file_metadata().num_rows().max(0) as u64;
    let wide = decoded_bytes(file, field);
    if *field.data_type() == DataType::Utf8View {
        return if few_values(file, field.name()) {
            rows
        } else {
            wide
        };
    }
    let width = range(file, field.name()).map(|(lo, hi)| rows * narrow::width(lo, hi) as u64);
    width.map_or(wide, |narrow| narrow.min(wide))
}

impl Summary {
    /// Whether the rows of `files` are many, and their groups may be few.
    fn fits(&self, files: &[File], schema: &Schema) -> bool {
        let rows = |f: &File| f.metadata.metadata().file_metadata().num_rows().max(0) as u64;
        let few = |field: &Field, file: &File| match field.data_type() {
            DataType::Utf8View => few_values(file, field.name()),
            DataType::Int32 | DataType::Int64 | DataType::Date32 | DataType::Decimal128(..) => {
                few_values(file, field.name())
                    || range(file, field.name()).is_some_and(|(lo, hi)| hi - lo < FEW_KEYS)
            }
            other => matches!(other, DataType::Boolean | DataType::Int8 | DataType::Int16),
        };
        files.iter().map(rows).sum::<u64>() >= self.min_rows
            && self.keys.iter().all(|key| {
                let field = schema.field_with_name(key);
                field.is_ok_and(|field| files.iter().all(|file| few(field, file)))
            })
    }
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

/// `chunks` in `partitions` runs of about equal rows, in order.
fn split(chunks: Vec<Chunk>, partitions: usize) -> Vec<Vec<Chunk>> {
    let total: usize = chunks.iter().map(|c| c.rows).sum();
    let mut parts = vec![Vec::new(); partitions];
    let mut before = 0;
    for chunk in chunks {
        let rows = chunk.rows;
        // By the middle row, so that one large chunk does not leave a gap.
        let at = (before + rows / 2) * partitions / total.max(1);
        parts[at.min(partitions - 1)].push(chunk);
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
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if limit.is_none()
            && let Ok(top) = TOP.try_with(Clone::clone)
            && let Some(plan) = self.top_rows(state, projection, &top).await?
        {
            return Ok(plan);
        }
        let summary = SUMMARY.try_with(Clone::clone).ok();
        if let Some(plan) = self.cached(state, projection, limit, summary).await? {
            return Ok(plan);
        }
        self.cache.direct();
        // A listing from before files were added or replaced would read the
        // wrong ones.
        if let Some(cache) = state.runtime_env().cache_manager.get_list_files_cache() {
            cache.clear();
        }
        let unchecked = self.unchecked(state, projection).await?;
        if unchecked.is_empty() {
            let plan = self.files.scan(state, projection, filters, limit).await?;
            return Ok(in_order(plan));
        }
        let bytes = self.as_bytes(state, &unchecked)?;
        let plan = in_order(bytes.scan(state, projection, filters, limit).await?);
        // Filters and columns are still pushed below the check.
        let schema = self.schema();
        let read = plan.schema();
        let exprs = read.fields().iter().enumerate().map(|(i, field)| {
            let column: Arc<dyn PhysicalExpr> = Arc::new(ColumnExpr::new(field.name(), i));
            let wanted = schema.field_with_name(field.name())?.data_type();
            let expr: Arc<dyn PhysicalExpr> = match wanted {
                wanted if wanted == field.data_type() => column,
                DataType::Utf8View => Arc::new(AsText(column)),
                _ => Arc::new(CastExpr::new(column, wanted.clone(), None)),
            };
            Ok((expr, field.name().clone()))
        });
        let exprs = exprs.collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(ProjectionExec::try_new(exprs, plan)?))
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

/// Marks the scan of a query that reads one table once.
#[derive(Debug)]
struct LoneScans;

impl OptimizerRule for LoneScans {
    fn name(&self) -> &str {
        "cuberel_lone_scans"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let (mut scans, mut parquet) = (0, false);
        plan.apply_with_subqueries(|node| {
            if let LogicalPlan::TableScan(scan) = node {
                scans += 1;
                // Not one that this rule marked before.
                parquet = source_as_provider(&scan.source).is_ok_and(|table| {
                    let marked = table.downcast_ref::<Marked>();
                    !marked.is_some_and(|marked| matches!(marked.mark, Mark::Alone))
                        && reads_parquet(unmarked(table).as_ref())
                });
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if scans != 1 || !parquet {
            return Ok(Transformed::no(plan));
        }
        plan.transform_up_with_subqueries(|node| {
            let LogicalPlan::TableScan(mut scan) = node else {
                return Ok(Transformed::no(node));
            };
            let table = source_as_provider(&scan.source)?;
            scan.source = Marked::source(table, Mark::Alone);
            Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
        })
    }
}

/// Marks the scans whose rows only go to an aggregate that
/// [`super::fused`] is likely to take, for their columns to be kept narrow.
/// A wrong guess costs little: any operator can read them.
#[derive(Debug)]
struct FusedScans {
    /// Rows from which aggregates are fused.
    min_rows: u64,
}

/// Add [`FusedScans`] after the rules of `builder`; none to a session whose
/// caller wants none.
pub(super) fn mark_fused_scans(
    mut builder: SessionStateBuilder,
    min_rows: u64,
) -> SessionStateBuilder {
    let mut rules = builder.optimizer().take().unwrap_or_default().rules;
    if !rules.is_empty() {
        rules.push(Arc::new(FusedScans { min_rows }));
    }
    builder.with_optimizer_rules(rules)
}

/// The same for [`CarriedColumns`], which goes after that one.
pub(super) fn mark_carried_columns(
    mut builder: SessionStateBuilder,
    min_rows: u64,
) -> SessionStateBuilder {
    let mut rules = builder.optimizer().take().unwrap_or_default().rules;
    if !rules.is_empty() {
        rules.push(Arc::new(CarriedColumns { min_rows }));
    }
    builder.with_optimizer_rules(rules)
}

impl OptimizerRule for FusedScans {
    fn name(&self) -> &str {
        "cuberel_fused_scans"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        fn mark(plan: LogicalPlan, summary: &Summary) -> Result<Transformed<LogicalPlan>> {
            let LogicalPlan::TableScan(mut scan) = plan else {
                return plan.map_children(|input| mark(input, summary));
            };
            let table = source_as_provider(&scan.source)?;
            let summary = summary.clone();
            scan.source = Marked::source(table, Mark::Summary(summary));
            Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
        }
        plan.transform_down_with_subqueries(|node| {
            let keys = match &node {
                LogicalPlan::Aggregate(aggregate) => scanned_keys(aggregate)?,
                _ => None,
            };
            let Some(keys) = keys else {
                return Ok(Transformed::no(node));
            };
            let summary = Summary {
                keys,
                min_rows: self.min_rows,
            };
            node.map_children(|input| mark(input, &summary))
        })
    }
}

/// Marks the scans below joins that lose rows to a filter or to a join with
/// filtered rows, for the decimals that neither looks at to be kept narrow:
/// the rows are dropped before anyone needs these values. Where all rows are
/// kept, all would be widened, and a join on a device reads plain columns
/// best. Only decimals: they shrink the most, and what looks for keys, ranges
/// and orders in a snapshot finds the other columns as they are.
///
/// Columns are told apart by their names alone. Two tables with the same names
/// have fewer columns kept narrow than there could be.
#[derive(Debug)]
struct CarriedColumns {
    min_rows: u64,
}

/// How a query reads its columns, by their names.
#[derive(Default)]
struct Reads {
    /// Something looks at every row of these.
    whole: HashSet<String>,
    /// The aggregates that read these from a scan marked by [`FusedScans`].
    summaries: HashMap<String, Vec<Summary>>,
}

/// What happens to the rows of a plan above it.
#[derive(Clone, Copy, Default)]
struct Rows {
    /// They go to a join.
    joined: bool,
    /// Some are dropped before anything but filters and joins sees them.
    dropped: bool,
}

impl Rows {
    /// Of input `i` of `plan`, whose own these are.
    fn of_input(self, plan: &LogicalPlan, i: usize) -> Self {
        match plan {
            LogicalPlan::Join(join) => {
                let other = [&join.right, &join.left][i];
                // Whether keys are tested below the join, and whether rows
                // without a partner are left out.
                let (tested, unmatched) = match join.join_type {
                    JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi => (true, true),
                    JoinType::Left | JoinType::LeftAnti => (false, i == 1),
                    JoinType::Right | JoinType::RightAnti => (false, i == 0),
                    _ => (false, false),
                };
                Self {
                    joined: true,
                    dropped: unmatched && filters(other) || tested && self.dropped,
                }
            }
            LogicalPlan::Filter(_) => Self {
                dropped: true,
                ..self
            },
            LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_) => self,
            _ => Self::default(),
        }
    }

    /// Whether these of `scan` go to a join, and not all to what is above it.
    fn loses(self, scan: &TableScan) -> bool {
        self.joined && (self.dropped || !scan.filters.is_empty())
    }
}

/// Whether `plan` leaves rows out by a condition or a limit.
fn filters(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Filter(_) | LogicalPlan::Limit(_) => true,
        LogicalPlan::TableScan(scan) => !scan.filters.is_empty() || scan.fetch.is_some(),
        _ => plan.inputs().into_iter().any(filters),
    }
}

/// What [`FusedScans`] found out about the scan below the filters and
/// projections of `plan`.
fn summary(plan: &LogicalPlan) -> Option<Summary> {
    match plan {
        LogicalPlan::Filter(filter) => summary(&filter.input),
        LogicalPlan::Projection(projection) => summary(&projection.input),
        LogicalPlan::SubqueryAlias(alias) => summary(&alias.input),
        LogicalPlan::TableScan(scan) => {
            let table = source_as_provider(&scan.source).ok()?;
            match &table.downcast_ref::<Marked>()?.mark {
                Mark::Summary(summary) => Some(summary.clone()),
                _ => None,
            }
        }
        _ => None,
    }
}

impl Reads {
    fn add(&mut self, plan: &LogicalPlan, rows: Rows) -> Result<()> {
        let mut looks_at = |expr: &Expr| {
            let columns = expr.column_refs().into_iter();
            self.whole.extend(columns.map(|c| c.name.clone()));
        };
        match plan {
            LogicalPlan::Join(join) => {
                for (left, right) in &join.on {
                    looks_at(left);
                    looks_at(right);
                }
                join.filter.iter().for_each(looks_at);
            }
            // It is part of the aggregate, as is all below it.
            LogicalPlan::Filter(filter) if summary(&filter.input).is_some() => {}
            LogicalPlan::Filter(filter) => looks_at(&filter.predicate),
            LogicalPlan::TableScan(scan) => {
                let names = scan.projected_schema.fields().iter().map(|f| f.name());
                if let Some(summary) = summary(plan) {
                    for name in names {
                        let of = self.summaries.entry(name.clone()).or_default();
                        of.push(summary.clone());
                    }
                } else {
                    scan.filters.iter().for_each(looks_at);
                    if !rows.loses(scan) {
                        self.whole.extend(names.cloned());
                    }
                }
            }
            _ => {}
        }
        for (i, input) in plan.inputs().into_iter().enumerate() {
            self.add(input, rows.of_input(plan, i))?;
        }
        plan.apply_subqueries(|plan| {
            self.add(plan, Rows::default())?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(())
    }
}

impl CarriedColumns {
    fn mark(
        &self,
        plan: LogicalPlan,
        rows: Rows,
        reads: &Reads,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::TableScan(mut scan) = plan else {
            let below: Vec<Rows> = (0..plan.inputs().len())
                .map(|i| rows.of_input(&plan, i))
                .collect();
            let mut below = below.into_iter();
            return plan
                .map_children(|input| self.mark(input, below.next().unwrap_or_default(), reads))?
                .transform_sibling(|plan| {
                    plan.map_subqueries(|plan| self.mark(plan, Rows::default(), reads))
                });
        };
        let table = source_as_provider(&scan.source)?;
        if !rows.loses(&scan) || table.is::<Marked>() || !reads_parquet(table.as_ref()) {
            return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
        }
        let columns: HashMap<String, Vec<Summary>> = (scan.projected_schema.fields().iter())
            .filter(|f| matches!(f.data_type(), DataType::Decimal128(..)))
            .filter(|f| !reads.whole.contains(f.name()))
            .map(|f| {
                let summaries = reads.summaries.get(f.name()).cloned();
                (f.name().clone(), summaries.unwrap_or_default())
            })
            .collect();
        if columns.is_empty() {
            return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
        }
        let carried = Carried {
            columns: Arc::new(columns),
            min_rows: self.min_rows,
        };
        scan.source = Marked::source(table, Mark::Carried(carried));
        Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
    }
}

impl OptimizerRule for CarriedColumns {
    fn name(&self) -> &str {
        "cuberel_carried_columns"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut reads = Reads::default();
        reads.add(&plan, Rows::default())?;
        self.mark(plan, Rows::default(), &reads)
    }
}

/// The table columns `aggregate` groups by, when below it are only filters
/// and projections of a Parquet table, and all of it is of the kind that is
/// fused.
fn scanned_keys(aggregate: &Aggregate) -> Result<Option<Vec<String>>> {
    let only =
        |expr: &Expr, known: fn(&Expr) -> bool| !expr.exists(|e| Ok(!known(e))).unwrap_or(true);
    // Whether no row can make it fail: tests are computed in any order.
    let test = |expr: &Expr| {
        only(expr, |e| match e {
            Expr::BinaryExpr(b) => matches!(
                b.op,
                Operator::And
                    | Operator::Or
                    | Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            ),
            e => matches!(
                e,
                Expr::Column(_)
                    | Expr::Literal(..)
                    | Expr::Like(_)
                    | Expr::Not(_)
                    | Expr::IsNull(_)
                    | Expr::IsNotNull(_)
                    | Expr::Between(_)
                    | Expr::InList(_)
            ),
        })
    };
    let value = |expr: &Expr| {
        only(expr, |e| match e {
            Expr::BinaryExpr(b) => {
                matches!(b.op, Operator::Plus | Operator::Minus | Operator::Multiply)
            }
            e => matches!(
                e,
                Expr::Alias(_) | Expr::Column(_) | Expr::Literal(..) | Expr::Cast(_)
            ),
        })
    };
    let name = |expr: &Expr| match expr {
        Expr::Column(c) => Some(c.name.clone()),
        _ => None,
    };
    let Some(mut keys) = (aggregate.group_expr.iter().map(name)).collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let schema = aggregate.input.schema();
    for expr in &aggregate.aggr_expr {
        let Expr::AggregateFunction(f) = expr.clone().unalias() else {
            return Ok(None);
        };
        let given = &f.params;
        let [arg] = &given.args[..] else {
            return Ok(None);
        };
        if given.distinct || given.filter.is_some() || !given.order_by.is_empty() {
            return Ok(None);
        }
        let function = f.func.name();
        let known = match function {
            "count" => matches!(arg, Expr::Column(_) | Expr::Literal(..)),
            "sum" | "avg" | "min" | "max" => {
                let arg = match arg {
                    // How a mean of integers is planned.
                    Expr::Cast(cast)
                        if function == "avg" && arg.get_type(schema)? == DataType::Float64 =>
                    {
                        cast.expr.as_ref()
                    }
                    arg => arg,
                };
                let integer = match arg.get_type(schema)? {
                    DataType::Int8 | DataType::Int16 | DataType::Int32 => true,
                    DataType::Int64 | DataType::Date32 => function != "avg",
                    // The sum of a mean of more digits takes 256 bits.
                    DataType::Decimal128(digits, _) => function != "avg" || digits <= 25,
                    _ => false,
                };
                integer && value(arg)
            }
            _ => false,
        };
        if !known {
            return Ok(None);
        }
    }
    let mut input = &aggregate.input;
    loop {
        input = match input.as_ref() {
            LogicalPlan::Filter(filter) if test(&filter.predicate) => &filter.input,
            LogicalPlan::SubqueryAlias(alias) => &alias.input,
            LogicalPlan::Projection(projection) if projection.expr.iter().all(value) => {
                let source = |key: &String| {
                    let at = projection.schema.index_of_column_by_name(None, key)?;
                    name(&projection.expr[at].clone().unalias())
                };
                let Some(sources) = keys.iter().map(source).collect() else {
                    return Ok(None);
                };
                keys = sources;
                &projection.input
            }
            LogicalPlan::TableScan(scan) if scan.fetch.is_none() => {
                let table = source_as_provider(&scan.source).ok();
                let parquet = table.is_some_and(|table| reads_parquet(table.as_ref()));
                return Ok(parquet.then_some(keys));
            }
            _ => return Ok(None),
        };
    }
}

/// The table that a rule here marked, for whoever looks for its type.
pub(crate) fn unmarked(mut table: Arc<dyn TableProvider>) -> Arc<dyn TableProvider> {
    while let Some(marked) = table.downcast_ref::<Marked>() {
        table = marked.table.clone();
    }
    table
}

/// `plan` with every partition of a scan reading its own files, in order.
/// Otherwise partitions take files from each other, and a table made of the
/// rows has them mixed.
fn in_order(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let scan = plan.downcast_ref::<DataSourceExec>();
    let files = scan.and_then(|s| s.data_source().downcast_ref::<FileScanConfig>());
    let Some(mut files) = files.cloned() else {
        return plan;
    };
    files.preserve_order = true;
    DataSourceExec::from_data_source(files)
}

/// Whether `table` scans with a [`ParquetTable`].
fn reads_parquet(table: &dyn TableProvider) -> bool {
    #[cfg(feature = "database")]
    if crate::db::reads_parquet(table) {
        return true;
    }
    table.is::<ParquetTable>()
}

/// What a rule found out about the scan of a table.
#[derive(Debug)]
enum Mark {
    /// Its rows go to an aggregate.
    Summary(Summary),
    /// It is the only scan of its query.
    Alone,
    /// Its rows go to a join.
    Carried(Carried),
    /// A sort keeps few of its rows.
    Top(Top),
}

/// A table whose scan is told its [`Mark`], however many providers wrap it.
#[derive(Debug)]
struct Marked {
    table: Arc<dyn TableProvider>,
    mark: Mark,
}

impl Marked {
    fn source(table: Arc<dyn TableProvider>, mark: Mark) -> Arc<dyn TableSource> {
        provider_as_source(Arc::new(Self { table, mark }))
    }
}

#[async_trait::async_trait]
impl TableProvider for Marked {
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.table.constraints()
    }

    fn table_type(&self) -> TableType {
        self.table.table_type()
    }

    fn get_table_definition(&self) -> Option<&str> {
        self.table.get_table_definition()
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.table.get_column_default(column)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let scan = self.table.scan(state, projection, filters, limit);
        match &self.mark {
            Mark::Summary(summary) => SUMMARY.scope(summary.clone(), scan).await,
            Mark::Alone => ALONE.scope((), scan).await,
            Mark::Carried(carried) => CARRIED.scope(carried.clone(), scan).await,
            Mark::Top(top) => TOP.scope(top.clone(), scan).await,
        }
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        self.table.supports_filters_pushdown(filters)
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
    ctx.add_optimizer_rule(Arc::new(TopRows));
    ctx.add_optimizer_rule(Arc::new(LoneScans));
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

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        arrow::{
            array::{Int64Array, StringArray},
            util::pretty::pretty_format_batches,
        },
        execution::runtime_env::RuntimeEnvBuilder,
        parquet::arrow::ArrowWriter,
        prelude::SessionConfig,
    };

    /// 1000 rows of an integer and a string, large from `first_scan` on.
    async fn table(name: &str, first_scan: u64) -> (SessionContext, ColumnCache, Removed) {
        let id: ArrayRef = Arc::new(Int64Array::from_iter_values(0..1000));
        let s = (0..1000).map(|i| Some(format!("a longer value {}", i % 7)));
        let s: ArrayRef = Arc::new(s.collect::<StringArray>());
        let batch = RecordBatch::try_from_iter([("id", id), ("s", s)]).unwrap();
        let name = format!("cuberel-first-{name}-{}.parquet", std::process::id());
        let path = std::env::temp_dir().join(name);
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let mut cache = ColumnCache::new(1 << 30);
        cache.first_scan = first_scan;
        let config = SessionConfig::new().with_target_partitions(2);
        let ctx = enable_parquet(SessionContext::new_with_config(config), &cache);
        register_parquet(&ctx, "t", path.to_str().unwrap(), &cache)
            .await
            .unwrap();
        (ctx, cache, Removed(path))
    }

    struct Removed(std::path::PathBuf);

    impl Drop for Removed {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The rows of `sql`, how many scans read the files, and how many columns
    /// are kept after it.
    async fn run(ctx: &SessionContext, cache: &ColumnCache, sql: &str) -> (String, u64, u64) {
        let before = cache.stats().direct_scans;
        let rows = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let rows = pretty_format_batches(&rows).unwrap().to_string();
        let stats = cache.stats();
        (rows, stats.direct_scans - before, stats.entries)
    }

    #[tokio::test]
    async fn the_second_query_of_one_table_keeps_its_columns() {
        let (ctx, cache, _file) = table("lone", 1000).await;
        let sum = "SELECT SUM(id) FROM t WHERE id > 10";
        let (first, direct, kept) = run(&ctx, &cache, sum).await;
        assert_eq!((direct, kept), (1, 0));
        // A new column has its first query, also next to a known one.
        let both = "SELECT s, SUM(id) FROM t GROUP BY s ORDER BY s";
        let (grouped, direct, kept) = run(&ctx, &cache, both).await;
        assert_eq!((direct, kept), (1, 0));
        let (second, direct, kept) = run(&ctx, &cache, sum).await;
        assert_eq!((direct, kept), (0, 1));
        assert_eq!(first, second);
        let (again, direct, kept) = run(&ctx, &cache, both).await;
        assert_eq!((direct, kept), (0, 2));
        assert_eq!(grouped, again);
        cache.clear();
        assert_eq!(run(&ctx, &cache, sum).await, (first, 1, 0));
    }

    #[tokio::test]
    async fn running_one_plan_again_keeps_its_columns() {
        let (ctx, cache, _file) = table("again", 1000).await;
        let frame = ctx.sql("SELECT MAX(s) FROM t").await.unwrap();
        for kept in [0, 1] {
            frame.clone().collect().await.unwrap();
            assert_eq!(cache.stats().entries, kept);
        }
    }

    #[tokio::test]
    async fn queries_with_more_scans_keep_columns_at_once() {
        for sql in [
            "SELECT COUNT(*) FROM t a JOIN t b ON a.id = b.id WHERE a.s < b.s",
            "SELECT id FROM t WHERE id = (SELECT MAX(id) FROM t)",
        ] {
            let (ctx, cache, _file) = table("scans", 1000).await;
            assert_eq!(run(&ctx, &cache, sql).await.1, 0, "{sql}");
            assert!(cache.stats().entries > 0);
        }
    }

    /// A cache that keeps columns, as those of uploads and join tables do.
    #[derive(Default)]
    struct Users(Mutex<Vec<(ArrayRef, Charge)>>);

    impl Evict for Users {
        fn evict(&self, _: u64) {
            self.0.lock().unwrap().pop();
        }
    }

    #[tokio::test]
    async fn other_caches_make_room_for_columns() {
        let (_, cache, file) = table("room", FIRST_SCAN).await;
        let pool = QueryPool::new(40_000);
        let env = RuntimeEnvBuilder::new().with_memory_pool(Arc::new(pool.clone()));
        let config = SessionConfig::new().with_target_partitions(2);
        let ctx = SessionContext::new_with_config_rt(config, env.build_arc().unwrap());
        let ctx = enable_parquet(ctx, &cache);
        let path = file.0.to_str().unwrap();
        register_parquet(&ctx, "t", path, &cache).await.unwrap();
        let users = Arc::new(Users::default());
        let weak: Weak<dyn Evict> = Arc::downgrade(&users) as _;
        pool.watch(Rank::Upload, weak);
        // One column fits: 8000 bytes of integers or 16000 of strings.
        let integers = "SELECT SUM(id), MIN(id) FROM t";
        let strings = "SELECT MAX(s) FROM t";
        assert_eq!(run(&ctx, &cache, integers).await.1, 0);
        for column in cache.state.lock().unwrap().entries.values() {
            let arrays = column.column.arrays.iter().cloned();
            let charged = arrays.map(|a| (a, pool.cache(1).unwrap()));
            users.0.lock().unwrap().extend(charged);
        }
        assert_eq!(run(&ctx, &cache, strings).await.1, 0);
        assert!(users.0.lock().unwrap().is_empty());
        assert_eq!(cache.stats().entries, 1);
    }

    #[tokio::test]
    async fn few_bytes_are_kept_at_once() {
        let (ctx, cache, _file) = table("small", FIRST_SCAN).await;
        let max = "SELECT MAX(s), MAX(id) FROM t";
        assert_eq!(run(&ctx, &cache, max).await.2, 2);
        assert_eq!(cache.stats().direct_scans, 0);
    }
}
