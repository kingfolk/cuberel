//! Opt-in, bounded cross-query cache of uploaded snapshot inputs.
//!
//! Row fragments over direct immutable memory sources key primitive columns
//! by their ordered source slices before gathering. Their uploaded inputs
//! can therefore be reused even though gathering builds fresh arrays. Dictionary
//! row fragments remain uncached. A row request publishes its cache use only
//! after successful materialization and output ownership.
//!
//! An aggregate over an immutable memory source receives the same Arrow
//! arrays on every query. Without a cache, each query encodes and uploads
//! them again. With one, a windowed global aggregate request, or a device
//! GROUP BY request, whose input columns are exactly the arrays of an earlier
//! successful upload launches on that resident [`DeviceBatch`] instead.
//!
//! Only an aggregate whose input streams an immutable memory snapshot's own
//! arrays uses the cache (`GlobalPlan::snapshot`). Any other input (a
//! filter's, a join's) is new arrays on every query: its entries could never
//! hit, yet would keep those arrays, and the shared host bytes charged for a
//! device operator's output, alive.
//!
//! A device GROUP BY over a snapshot cuts its requests as row ranges of the
//! snapshot itself and keys each by that range and a [`StreamKey`]: the
//! snapshot's input arrays (by address), the dictionaries its string columns
//! are encoded with, and the device types. A hit reads nothing of the host
//! input; a miss gathers the range from the snapshot. The rest of this
//! section is about the buffer keys of windowed global requests.
//!
//! # Why a hit is the same input
//!
//! An entry keeps clones of the [`ArrayRef`]s it was uploaded from. Arrow
//! buffers are immutable once shared (mutation requires unique ownership), so
//! while the entry lives its buffers can be neither changed nor freed, and no
//! other buffer can occupy the same addresses. The key records, per uploaded
//! column, its name, Arrow type, value buffer address and length, array offset
//! and length, and the same for its null buffer. Equal keys therefore denote
//! the same bytes. The upload is a function of those bytes and the executor's
//! input validity/upload modes and device, which the key also records. A hit
//! is the upload the miss would perform again; nothing is inferred from
//! equal contents of different buffers.
//!
//! # Bounds and lifetime
//!
//! - Device: the entries' upload bytes (as charged by the upload itself)
//!   never exceed the capacity. They are held in addition to, and outside,
//!   [`SharedResources`](super::SharedResources) limits, which still admit
//!   every request with its full estimate, cached input included.
//! - Host: each entry keeps its source arrays (and the buffers they slice)
//!   alive until it is evicted or [`InputCache::clear`] is called, even after
//!   the table that produced them is dropped.
//! - Evict least recently used entries, except when admitting a range
//!   would evict a later range of the same scan before it can be read.
//!   Skip admission in that case. Never retain an oversized upload.
//! - An entry is inserted only after its whole window completed successfully.
//!   Any window error or panic removes every entry that window used or was
//!   about to insert, before later requests can see it.
use super::pool::{Charge, Evict, QueryPool, Rank};
use super::{
    dictionary::Dictionary,
    global::{GlobalPlan, Snapshot},
};
use crate::{DeviceBatch, Executor};
use arrow_array::{Array, ArrayRef, RecordBatch};
use std::{
    collections::HashMap,
    fmt,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex, OnceLock, Weak},
};

/// Shared handle to one input cache; clones share entries and statistics.
/// Attach with [`AdapterOptions::with_input_cache`](super::AdapterOptions::with_input_cache).
#[derive(Clone)]
pub struct InputCache {
    inner: Arc<Inner>,
}

/// Cumulative counters and current occupancy of an [`InputCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputCacheStats {
    pub capacity_bytes: u64,
    pub entries: u64,
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    /// Entries removed to make room for a newer upload.
    pub evictions: u64,
    /// Entries removed because a window that used them failed.
    pub invalidations: u64,
    /// Uploads not retained because they alone exceed the capacity, or because
    /// queries use the rest of the [`QueryPool`](super::QueryPool).
    pub oversized: u64,
}

struct Inner {
    capacity: u64,
    state: Mutex<State>,
    pool: OnceLock<QueryPool>,
}

impl Inner {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // Entries are only ever inserted or removed whole; a panic while the
        // lock was held cannot leave a partially built entry behind.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Evict for Inner {
    fn evict(&self, bytes: u64) {
        let mut freed = 0;
        while freed < bytes {
            let mut state = self.lock();
            let Some(oldest) = state.oldest().cloned() else {
                return;
            };
            let entry = state.entries.remove(&oldest).expect("present");
            state.bytes -= entry.bytes;
            state.stats.evictions += 1;
            freed += entry.bytes;
            // Freed outside the lock: it may hold the last use of its source.
            drop(state);
            drop(entry);
        }
    }
}

#[derive(Default)]
struct State {
    entries: HashMap<Key, Entry>,
    bytes: u64,
    tick: u64,
    stats: InputCacheStats,
}

impl State {
    fn oldest(&self) -> Option<&Key> {
        self.entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_use)
            .map(|(key, _)| key)
    }
}

struct Entry {
    batch: DeviceBatch,
    bytes: u64,
    last_use: u64,
    _charge: Option<Charge>,
    /// Keeps the keyed buffers alive and immutable; see the module docs.
    _pins: Vec<ArrayRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    service: cubecl_common::device::ServiceId,
    validity: crate::InputValidityMode,
    upload: crate::InputUploadMode,
    rows: usize,
    columns: Columns,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Columns {
    /// Per uploaded column, its buffers (a windowed global request).
    Buffers(Vec<ColumnKey>),
    /// Device input columns in each source batch, before gathering copies.
    Segments(Vec<Vec<ColumnKey>>),
    /// Rows `start..start + rows` of one aggregate snapshot stream.
    Range {
        stream: Arc<StreamKey>,
        start: usize,
    },
}

impl Key {
    /// A forward scan larger than the cache would otherwise evict its
    /// entire resident suffix on every pass. Only bypass admission if
    /// the LRU victim is ahead in this same scan. Different snapshots,
    /// encodings and request widths may replace one another as usual.
    fn precedes(&self, victim: &Self) -> bool {
        let (
            Columns::Range { stream, start },
            Columns::Range {
                stream: other,
                start: later,
            },
        ) = (&self.columns, &victim.columns)
        else {
            return false;
        };
        start < later
            && self.rows == victim.rows
            && self.service == victim.service
            && self.validity == victim.validity
            && self.upload == victim.upload
            && stream == other
    }
}

/// What a device GROUP BY request over a memory snapshot is uploaded from,
/// apart from its row range: per device column its name, the type it is
/// uploaded as, the dictionary (by address) whose codes it carries and its
/// storage base (see `Storage`); per source batch, the address of each input
/// array.
///
/// An array's address is that of the `Arc` it is shared by. The key keeps
/// the snapshot (so every one of those arrays) and the dictionaries alive, so
/// no other array or dictionary can take those addresses while the key
/// lives, and arrays are immutable. Equal keys therefore denote the same
/// arrays encoded by the same dictionaries: the request
/// [`GlobalPlan::snapshot_request`] builds for a range is the same.
pub(crate) struct StreamKey {
    hash: u64,
    // Device column and half-open bounds for a prefiltered source range.
    pub(crate) date_range: Option<(usize, i32, i32)>,
    columns: Vec<(String, arrow_schema::DataType, usize, i32)>,
    arrays: Vec<usize>,
    _snapshot: Arc<Snapshot>,
    _dictionaries: Vec<Arc<Dictionary>>,
}

impl StreamKey {
    /// The key of `plan`'s snapshot stream; `None` without a snapshot.
    pub(crate) fn new(plan: &GlobalPlan) -> Option<Arc<Self>> {
        Self::with_date_range(plan, None)
    }

    pub(crate) fn with_date_range(
        plan: &GlobalPlan,
        date_range: Option<(usize, i32, i32)>,
    ) -> Option<Arc<Self>> {
        let snapshot = plan.snapshot.as_ref()?;
        let fields = plan.device_schema.fields().iter();
        let columns = fields.zip(&plan.columns).map(|(field, &source)| {
            // A stored column's payload also depends on its base.
            let stored = plan.stored.get(field.name());
            StreamColumn {
                source,
                name: field.name().clone(),
                data_type: field.data_type().clone(),
                dictionary: plan.dictionaries.get(&source).cloned(),
                base: stored.map_or(0, |s| s.storage.base()),
            }
        });
        Some(Self::of(snapshot, columns.collect(), date_range))
    }

    /// The key of the requests that upload `columns` of `snapshot`.
    pub(crate) fn of(
        snapshot: &Arc<Snapshot>,
        columns: Vec<StreamColumn>,
        date_range: Option<(usize, i32, i32)>,
    ) -> Arc<Self> {
        let mut arrays = Vec::with_capacity(snapshot.batches.len() * columns.len());
        for batch in &snapshot.batches {
            for column in &columns {
                let array = &batch.columns[snapshot.columns[column.source]];
                arrays.push(Arc::as_ptr(array) as *const () as usize);
            }
        }
        let dictionaries = columns.iter().filter_map(|c| c.dictionary.clone());
        let dictionaries = dictionaries.collect();
        let columns: Vec<_> = columns
            .into_iter()
            .map(|c| {
                let dictionary = c.dictionary.map_or(0, |d| Arc::as_ptr(&d) as usize);
                (c.name, c.data_type, dictionary, c.base)
            })
            .collect();
        let mut hasher = DefaultHasher::new();
        columns.hash(&mut hasher);
        arrays.hash(&mut hasher);
        date_range.hash(&mut hasher);
        Arc::new(Self {
            hash: hasher.finish(),
            date_range,
            columns,
            arrays,
            _dictionaries: dictionaries,
            _snapshot: snapshot.clone(),
        })
    }
}

/// A column that a request uploads, for [`StreamKey::of`].
pub(crate) struct StreamColumn {
    /// The input column of the snapshot.
    pub(crate) source: usize,
    pub(crate) name: String,
    /// As uploaded.
    pub(crate) data_type: arrow_schema::DataType,
    pub(crate) dictionary: Option<Arc<Dictionary>>,
    pub(crate) base: i32,
}
impl PartialEq for StreamKey {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.date_range == other.date_range
            && self.columns == other.columns
            && self.arrays == other.arrays
    }
}
impl Eq for StreamKey {}
impl Hash for StreamKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}
impl fmt::Debug for StreamKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamKey")
            .field("hash", &self.hash)
            .field("columns", &self.columns)
            .field("arrays", &self.arrays.len())
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ColumnKey {
    name: String,
    data_type: arrow_schema::DataType,
    /// Address and length of the whole value buffer, then the array's offset
    /// and length within it.
    values: (usize, usize),
    offset: usize,
    len: usize,
    /// Null buffer address and byte length, then bit offset and bit length.
    nulls: Option<(usize, usize, usize, usize)>,
    /// The type the column is uploaded as (it may narrow `data_type`).
    device: arrow_schema::DataType,
}

impl ColumnKey {
    /// `None` for an array that is not a single-buffer primitive array.
    fn new(name: &str, array: &ArrayRef, device: &arrow_schema::DataType) -> Option<Self> {
        let data = array.to_data();
        let [values] = data.buffers() else {
            return None;
        };
        if !data.child_data().is_empty() {
            return None;
        }
        Some(Self {
            name: name.to_owned(),
            data_type: data.data_type().clone(),
            values: (values.as_ptr() as usize, values.len()),
            offset: data.offset(),
            len: data.len(),
            nulls: data.nulls().map(|n| {
                (
                    n.buffer().as_ptr() as usize,
                    n.buffer().len(),
                    n.offset(),
                    n.len(),
                )
            }),
            device: device.clone(),
        })
    }
}

/// A key and the arrays that keep it valid.
pub(crate) struct Pinned {
    pub(crate) key: Key,
    arrays: Vec<ArrayRef>,
}

impl InputCache {
    /// A cache holding at most `capacity_bytes` of uploaded input. Zero keeps
    /// nothing.
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            inner: Arc::new(Inner {
                capacity: capacity_bytes,
                state: Mutex::new(State {
                    stats: InputCacheStats {
                        capacity_bytes,
                        ..InputCacheStats::default()
                    },
                    ..State::default()
                }),
                pool: OnceLock::new(),
            }),
        }
    }
    /// Count entries against the limit of `pool`; the first one attached stays.
    pub(crate) fn attach(&self, pool: &QueryPool) {
        if self.inner.pool.set(pool.clone()).is_ok() {
            let cache: Weak<dyn Evict> = Arc::downgrade(&self.inner) as _;
            pool.watch(Rank::Upload, cache);
        }
    }
    pub(crate) fn capacity(&self) -> u64 {
        self.inner.capacity
    }
    pub fn stats(&self) -> InputCacheStats {
        let state = self.lock();
        InputCacheStats {
            entries: state.entries.len() as u64,
            bytes: state.bytes,
            ..state.stats
        }
    }
    /// Drop every entry, releasing its device memory once no in-flight request
    /// uses it, and its source arrays. Counters are kept.
    pub fn clear(&self) {
        let mut state = self.lock();
        state.entries.clear();
        state.bytes = 0;
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner.lock()
    }

    /// Key the named columns of `input` as `executor` would upload them.
    /// `None` (never cached) for a batch without columns or with a column
    /// that is not a single-buffer primitive array.
    pub(crate) fn pin<'a>(
        executor: &Executor,
        input: &RecordBatch,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Option<Pinned> {
        let mut columns = Vec::new();
        let mut arrays = Vec::new();
        for name in names {
            let array = input.column_by_name(name)?;
            columns.push(ColumnKey::new(name, array, array.data_type())?);
            arrays.push(array.clone());
        }
        Self::pinned(executor, input.num_rows(), columns, arrays)
    }

    /// Key primitive inputs of a gathered row fragment by their original
    /// immutable source slices, preserving batch and column order.
    pub(crate) fn segments(
        executor: &Executor,
        batches: &[arrow_array::RecordBatch],
        columns: &[(usize, String)],
    ) -> Option<Pinned> {
        let mut parts = Vec::new();
        let mut arrays = Vec::new();
        let mut rows = 0usize;
        for batch in batches {
            rows = rows.checked_add(batch.num_rows())?;
            let mut keys = Vec::new();
            for (index, name) in columns {
                let array = batch.columns().get(*index)?;
                keys.push(ColumnKey::new(name, array, array.data_type())?);
                arrays.push(array.clone());
            }
            parts.push(keys);
        }
        if rows == 0 || columns.is_empty() {
            return None;
        }
        Some(Pinned {
            key: Key {
                service: executor.client.service_id(),
                validity: executor.input_validity_mode(),
                upload: executor.input_upload_mode(),
                rows,
                columns: Columns::Segments(parts),
            },
            arrays,
        })
    }

    /// Key rows `start..start + rows` of the snapshot stream `stream`.
    pub(crate) fn range(
        executor: &Executor,
        stream: &Arc<StreamKey>,
        start: usize,
        rows: usize,
    ) -> Pinned {
        Pinned {
            key: Key {
                service: executor.client.service_id(),
                validity: executor.input_validity_mode(),
                upload: executor.input_upload_mode(),
                rows,
                columns: Columns::Range {
                    stream: stream.clone(),
                    start,
                },
            },
            arrays: Vec::new(),
        }
    }

    fn pinned(
        executor: &Executor,
        rows: usize,
        columns: Vec<ColumnKey>,
        arrays: Vec<ArrayRef>,
    ) -> Option<Pinned> {
        if columns.is_empty() {
            return None;
        }
        Some(Pinned {
            key: Key {
                service: executor.client.service_id(),
                validity: executor.input_validity_mode(),
                upload: executor.input_upload_mode(),
                rows,
                columns: Columns::Buffers(columns),
            },
            arrays,
        })
    }

    pub(crate) fn get(&self, key: &Key) -> Option<DeviceBatch> {
        let mut state = self.lock();
        state.tick += 1;
        let tick = state.tick;
        match state.entries.get_mut(key) {
            Some(entry) => {
                entry.last_use = tick;
                let batch = entry.batch.clone();
                state.stats.hits += 1;
                Some(batch)
            }
            None => {
                state.stats.misses += 1;
                None
            }
        }
    }

    /// Retain a successful upload of `pinned`. An existing entry for the same
    /// key (a concurrent miss) is kept.
    pub(crate) fn insert(&self, pinned: Pinned, batch: DeviceBatch) {
        let Ok(bytes) = batch.logical_bytes() else {
            return;
        };
        let mut state = self.lock();
        if state.entries.contains_key(&pinned.key) {
            return;
        }
        if bytes > self.inner.capacity {
            state.stats.oversized += 1;
            return;
        }
        while bytes > self.inner.capacity - state.bytes {
            let oldest = state
                .oldest()
                .expect("bytes over zero imply an entry")
                .clone();
            if pinned.key.precedes(&oldest) {
                return;
            }
            let entry = state.entries.remove(&oldest).expect("present");
            state.bytes -= entry.bytes;
            state.stats.evictions += 1;
        }
        let charge = match self.inner.pool.get().map(|pool| pool.cache(bytes)) {
            None => None,
            Some(Some(charge)) => Some(charge),
            // Queries need the memory more.
            Some(None) => {
                state.stats.oversized += 1;
                return;
            }
        };
        state.tick += 1;
        let tick = state.tick;
        state.bytes += bytes;
        state.stats.inserts += 1;
        state.entries.insert(
            pinned.key,
            Entry {
                batch,
                bytes,
                last_use: tick,
                _charge: charge,
                _pins: pinned.arrays,
            },
        );
    }

    pub(crate) fn invalidate<'a>(&self, keys: impl IntoIterator<Item = &'a Key>) {
        let mut state = self.lock();
        for key in keys {
            if let Some(entry) = state.entries.remove(key) {
                state.bytes -= entry.bytes;
                state.stats.invalidations += 1;
            }
        }
    }
}

impl fmt::Debug for InputCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InputCache")
            .field("stats", &self.stats())
            .finish()
    }
}

/// Cache use of one window (or one GROUP BY stream): inserts happen only
/// through [`Self::commit`]; dropping it uncommitted (an error, a panic or a
/// canceled stream) invalidates every key used.
pub(crate) struct WindowCache {
    cache: InputCache,
    used: Vec<Key>,
    pending: Vec<(Pinned, DeviceBatch)>,
}
impl WindowCache {
    pub(crate) fn new(cache: &InputCache) -> Self {
        Self {
            cache: cache.clone(),
            used: Vec::new(),
            pending: Vec::new(),
        }
    }
    pub(crate) fn cache(&self) -> &InputCache {
        &self.cache
    }
    pub(crate) fn hit(&mut self, key: Key) {
        self.used.push(key);
    }
    pub(crate) fn miss(&mut self, pinned: Pinned, batch: DeviceBatch) {
        self.used.push(pinned.key.clone());
        // A repeated forward scan may miss its entire prefix. Do not pin
        // uploads until commit when the current resident suffix would
        // already veto admission. This hint never publishes or evicts:
        // concurrent changes can only forgo an opportunity to cache.
        // Keep the key above for cancellation and error invalidation.
        if self.pending.is_empty()
            && matches!(pinned.key.columns, Columns::Range { .. })
            && let Ok(bytes) = batch.logical_bytes()
            && bytes <= self.cache.inner.capacity
        {
            let state = self.cache.lock();
            if bytes > self.cache.inner.capacity - state.bytes
                && state
                    .oldest()
                    .is_some_and(|victim| pinned.key.precedes(victim))
            {
                return;
            }
        }
        self.pending.push((pinned, batch));
    }
    pub(crate) fn commit(mut self) {
        self.used.clear();
        for (pinned, batch) in std::mem::take(&mut self.pending) {
            self.cache.insert(pinned, batch);
        }
    }
}
impl Drop for WindowCache {
    fn drop(&mut self) {
        if !self.used.is_empty() {
            self.cache.invalidate(&self.used);
        }
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "input_cache_tests.rs"]
mod sql_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_capacity_reports_and_keeps_nothing() {
        let cache = InputCache::new(0);
        assert_eq!(
            cache.stats(),
            InputCacheStats {
                capacity_bytes: 0,
                ..InputCacheStats::default()
            }
        );
    }
}
