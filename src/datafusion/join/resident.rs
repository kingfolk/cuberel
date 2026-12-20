//! Opt-in cross-query reuse of immutable inner-join builds.
use super::{Build, CubeHashJoinExec};
use crate::{
    DeviceJoinTable,
    datafusion::{
        CubeExec,
        exec::Engine,
        pool::{Charge, Evict, QueryPool, Rank},
        resources::batch_buffers,
    },
};
use ::datafusion::arrow::array::ArrayData;
use ::datafusion::{
    common::JoinType,
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, InListExpr, Literal},
    },
    physical_plan::{
        ExecutionPlan, coalesce_partitions::CoalescePartitionsExec, filter::FilterExec,
        joins::HashJoinExec, projection::ProjectionExec,
    },
};
use arrow_array::{
    Array, BinaryViewArray, RecordBatch, RecordBatchOptions, StringViewArray, make_array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow_schema::SchemaRef;
use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Mutex, OnceLock, Weak},
};

/// Completed immutable inner-join builds, shared by clones of this handle.
///
/// Hits require the same adapter engine (options clones); independently
/// created adapters miss even when sharing this cache handle.
/// Source arrays are pinned and compared by identity, with schema, row/batch
/// order, pure expressions and engine identity. Unknown plans, fetch, mutable
/// outer/semi/anti joins and join filters are not cached. No execution plan,
/// task, stream lease or engine is retained.
///
/// Host and device quotas are **additional to SharedResources**, like
/// InputCache. Device occupancy is retained handle bytes; host occupancy
/// deduplicates source buffers within each entry, separately charges copied
/// build buffers, and adds
/// metadata. SharedResources still admits each active hit's full table and
/// payload. Eviction/clear does not invalidate an active reader; its active
/// memory remains charged to SharedResources. Source pins may also retain
/// caller-provided Arrow owners. Drop/clear the cache to release idle residency.
#[derive(Clone)]
pub struct JoinBuildCache(Arc<Inner>);

/// Cumulative counters and current cache occupancy (not process RSS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JoinBuildCacheStats {
    pub max_host_bytes: u64,
    pub max_device_bytes: u64,
    pub max_entries: usize,
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub refused: u64,
}
struct Inner {
    state: Mutex<State>,
    pool: OnceLock<QueryPool>,
}
impl Evict for Inner {
    fn evict(&self, bytes: u64) {
        let mut freed = 0;
        while freed < bytes {
            let mut state = self.state.lock().unwrap();
            if state.entries.is_empty() {
                return;
            }
            let old = state.entries.remove(0);
            state.stats.host_bytes -= old.host;
            state.stats.device_bytes -= old.value.device_bytes;
            state.stats.entries = state.entries.len();
            state.stats.evictions += 1;
            freed += old.host + old.value.device_bytes;
            drop(state);
            drop(old);
        }
    }
}
struct State {
    stats: JoinBuildCacheStats,
    entries: Vec<Entry>,
}
struct Entry {
    key: Key,
    value: Cached,
    host: u64,
    _charge: Option<Charge>,
}
#[derive(Clone)]
pub(super) struct Cached {
    pub batch: RecordBatch,
    pub table: Arc<DeviceJoinTable>,
    pub device_bytes: u64,
}
pub(super) struct Key {
    engine: Weak<Engine>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    source: Vec<Node>,
}
#[derive(PartialEq)]
enum Kind {
    Memory,
    Cube(usize),
    Filter,
    Projection,
    Coalesce,
}
struct Node {
    kind: Kind,
    schema: SchemaRef,
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    batches: Vec<RecordBatch>,
    partitions: Vec<usize>,
    metadata: u64,
}
fn expression_bytes(expr: &Arc<dyn PhysicalExpr>, left: &mut usize) -> Option<u64> {
    if *left == 0 {
        return None;
    }
    *left -= 1;
    let extra = if let Some(column) = expr.downcast_ref::<Column>() {
        column.name().len() as u64
    } else if let Some(literal) = expr.downcast_ref::<Literal>() {
        use arrow_schema::DataType;
        if !matches!(
            literal.value().data_type(),
            DataType::Null
                | DataType::Boolean
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float32
                | DataType::Float64
                | DataType::Date32
                | DataType::Date64
                | DataType::Decimal128(..)
                | DataType::Utf8
                | DataType::Utf8View
                | DataType::LargeUtf8
        ) {
            return None;
        }
        // Twice the literal storage also covers IN's cached lookup data.
        (literal.value().size() as u64).checked_mul(2)?
    } else if expr.is::<BinaryExpr>() || expr.is::<InListExpr>() {
        0
    } else {
        return None;
    };
    expr.children()
        .into_iter()
        .try_fold(512u64.checked_add(extra)?, |n, e| {
            n.checked_add(expression_bytes(e, left)?)
        })
}
fn source(
    plan: &Arc<dyn ExecutionPlan>,
    engine: &Arc<Engine>,
    nodes: &mut Vec<Node>,
) -> Option<()> {
    if nodes.len() >= 64 || plan.fetch().is_some() {
        return None;
    }
    let mut node = Node {
        kind: Kind::Memory,
        schema: plan.schema(),
        exprs: vec![],
        batches: vec![],
        partitions: vec![],
        metadata: 0,
    };
    let child = if let Some(c) = plan.downcast_ref::<CubeExec>() {
        if !Arc::ptr_eq(&c.engine, engine) {
            return None;
        }
        node.kind = Kind::Cube(c.fragment_filters());
        node.exprs = c.fragment.roots.clone();
        Some(c.input.clone())
    } else if let Some(c) = plan.downcast_ref::<FilterExec>() {
        node.kind = Kind::Filter;
        node.exprs.push(c.predicate().clone());
        // A FilterExec's embedded projection is independent of its schema.
        // Retain an exact column expression list in the key.
        if let Some(projection) = c.projection() {
            node.exprs.extend(
                projection
                    .iter()
                    .map(|&i| Arc::new(Column::new("", i)) as Arc<dyn PhysicalExpr>),
            );
        } else {
            node.exprs.push(Arc::new(Literal::new(
                ::datafusion::common::ScalarValue::Null,
            )));
        }
        Some(c.input().clone())
    } else if let Some(c) = plan.downcast_ref::<ProjectionExec>() {
        node.kind = Kind::Projection;
        node.exprs = c.expr().iter().map(|e| e.expr.clone()).collect();
        Some(c.input().clone())
    } else if let Some(c) = plan.downcast_ref::<CoalescePartitionsExec>() {
        node.kind = Kind::Coalesce;
        Some(c.input().clone())
    } else {
        let data = plan.downcast_ref::<DataSourceExec>()?;
        let memory = data.data_source().downcast_ref::<MemorySourceConfig>()?;
        if memory.partitions().len() > 65536 {
            return None;
        }
        // Partition delimiters and empty batches are part of the ordered key.
        for partition in memory.partitions() {
            node.partitions.push(partition.len());
            for batch in partition {
                if node.batches.len() >= 65536 {
                    return None;
                }
                node.batches.push(match memory.projection() {
                    Some(columns) => batch.project(columns).ok()?,
                    None => batch.clone(),
                });
            }
        }
        None
    };
    let mut left = 1024;
    node.metadata = node.exprs.iter().try_fold(1024u64, |n, e| {
        n.checked_add(expression_bytes(e, &mut left)?)
    })?;
    // Account for field/type names and schema metadata retained by the key.
    node.metadata = node
        .metadata
        .checked_add((format!("{:?}", node.schema).len() as u64).checked_mul(4)?)?;
    nodes.push(node);
    if let Some(child) = child {
        source(&child, engine, nodes)?;
    }
    Some(())
}
impl Key {
    fn same(&self, other: &Self) -> bool {
        self.engine.as_ptr() == other.engine.as_ptr()
            && self.keys == other.keys
            && self.source.len() == other.source.len()
            && self.source.iter().zip(&other.source).all(|(a, b)| {
                a.partitions == b.partitions
                    && a.kind == b.kind
                    && a.schema == b.schema
                    && a.exprs == b.exprs
                    && a.batches.len() == b.batches.len()
                    && a.batches.iter().zip(&b.batches).all(|(a, b)| {
                        a.num_rows() == b.num_rows()
                            && a.num_columns() == b.num_columns()
                            && a.columns()
                                .iter()
                                .zip(b.columns())
                                .all(|(a, b)| Arc::ptr_eq(a, b))
                    })
            })
    }
    fn host(&self, batch: &RecordBatch) -> Option<u64> {
        let mut buffers: BTreeMap<usize, u64> = BTreeMap::new();
        // Cache payload is detached, so it cannot share an allocation with
        // the pinned snapshot, even if the original build batch did.
        let payload = batch_buffers(batch)
            .values()
            .try_fold(0u64, |n, b| n.checked_add(*b))?;
        let mut metadata = payload.checked_add(4096 + self.keys.len() as u64 * 256)?;
        for node in &self.source {
            metadata = metadata.checked_add(node.metadata + node.partitions.len() as u64 * 8)?;
            for b in &node.batches {
                metadata = metadata.checked_add(256 + b.num_columns() as u64 * 256)?;
                for (id, bytes) in batch_buffers(b) {
                    let entry = buffers.entry(id).or_default();
                    *entry = (*entry).max(bytes);
                }
            }
        }
        buffers
            .values()
            .try_fold(metadata, |sum, b| sum.checked_add(*b))
    }
}
// Copy every retained allocation, including string-view data and nested
// children. Arrow's concat(one batch) and take(view) may retain output leases.
fn detached_data(data: ArrayData) -> Option<ArrayData> {
    let buffers = data
        .buffers()
        .iter()
        .map(|b| Buffer::from_slice_ref(b.as_slice()))
        .collect();
    let nulls = data.nulls().map(|n| {
        NullBuffer::new(BooleanBuffer::new(
            Buffer::from_slice_ref(n.inner().inner().as_slice()),
            n.offset(),
            n.len(),
        ))
    });
    let children = data
        .child_data()
        .iter()
        .cloned()
        .map(detached_data)
        .collect::<Option<Vec<_>>>()?;
    data.into_builder()
        .buffers(buffers)
        .nulls(nulls)
        .child_data(children)
        .build()
        .ok()
}
pub(crate) fn detached(batch: &RecordBatch) -> Option<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .map(|a| {
            // Take only live view payloads when the source retains much more.
            // Repeated references can be cheaper than a compact copy, so never
            // expand them just to remove a small unused tail.
            macro_rules! compact_view {
                ($ty:ty) => {
                    if let Some(v) = a.as_any().downcast_ref::<$ty>() {
                        let allocated = v.data_buffers().iter().map(|b| b.len()).sum::<usize>();
                        // Arrow gc copies raw views, even under a null bit.
                        let live = v
                            .views()
                            .iter()
                            .map(|view| *view as u32 as usize)
                            .filter(|&len| len > 12)
                            .fold(0usize, usize::saturating_add);
                        if live.saturating_mul(2) < allocated {
                            return detached_data(v.gc().to_data()).map(make_array);
                        }
                    }
                };
            }
            compact_view!(StringViewArray);
            compact_view!(BinaryViewArray);
            detached_data(a.to_data()).map(make_array)
        })
        .collect::<Option<Vec<_>>>()?;
    RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
    .ok()
}

impl JoinBuildCache {
    /// Create an empty cache. Entry count is capped at 1024; zero in any
    /// quota disables retention. Host accounting includes buffer capacities
    /// and a conservative metadata allowance, rather than process RSS.
    pub fn new(max_host_bytes: u64, max_device_bytes: u64, max_entries: usize) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                stats: JoinBuildCacheStats {
                    max_host_bytes,
                    max_device_bytes,
                    max_entries: max_entries.min(1024),
                    ..Default::default()
                },
                entries: vec![],
            }),
            pool: OnceLock::new(),
        }))
    }
    /// Count entries against the limit of `pool`; the first one attached stays.
    pub(crate) fn attach(&self, pool: &QueryPool) {
        if self.0.pool.set(pool.clone()).is_ok() {
            let cache: Weak<dyn Evict> = Arc::downgrade(&self.0) as _;
            pool.watch(Rank::Join, cache);
        }
    }
    pub fn stats(&self) -> JoinBuildCacheStats {
        self.0.state.lock().unwrap().stats
    }
    pub fn clear(&self) {
        let entries = {
            let mut state = self.0.state.lock().unwrap();
            state.stats.host_bytes = 0;
            state.stats.device_bytes = 0;
            state.stats.entries = 0;
            std::mem::take(&mut state.entries)
        };
        drop(entries);
    }
    pub(super) fn key(&self, join: &HashJoinExec, engine: &Arc<Engine>) -> Option<Key> {
        let stats = self.stats();
        if stats.max_entries == 0
            || stats.max_host_bytes == 0
            || stats.max_device_bytes == 0
            || *join.join_type() != JoinType::Inner
            || join.filter().is_some()
            || CubeHashJoinExec::partitioned(join)
            || !join.on().iter().all(|(l, _)| l.is::<Column>())
        {
            return None;
        }
        let mut nodes = vec![];
        source(join.left(), engine, &mut nodes)?;
        Some(Key {
            engine: Arc::downgrade(engine),
            keys: join.on().iter().map(|(l, _)| l.clone()).collect(),
            source: nodes,
        })
    }
    pub(super) fn get(&self, key: &Key) -> Option<Cached> {
        let mut state = self.0.state.lock().unwrap();
        if let Some(index) = state.entries.iter().position(|e| e.key.same(key)) {
            state.stats.hits += 1;
            let entry = state.entries.remove(index);
            let result = entry.value.clone();
            state.entries.push(entry);
            Some(result)
        } else {
            state.stats.misses += 1;
            None
        }
    }
    pub(super) fn insert(&self, key: Key, build: &Build, batch: RecordBatch) {
        let device = build.table.retained_bytes();
        let host = key.host(&batch);
        let mut state = self.0.state.lock().unwrap();
        let Some(host) = host.filter(|h| {
            *h <= state.stats.max_host_bytes
                && device <= state.stats.max_device_bytes
                && state.stats.max_entries != 0
        }) else {
            state.stats.refused += 1;
            return;
        };
        if state.entries.iter().any(|e| e.key.same(&key)) {
            return;
        }
        while state.stats.host_bytes > state.stats.max_host_bytes - host
            || state.stats.device_bytes > state.stats.max_device_bytes - device
            || state.entries.len() >= state.stats.max_entries
        {
            let old = state.entries.remove(0);
            state.stats.host_bytes -= old.host;
            state.stats.device_bytes -= old.value.device_bytes;
            state.stats.evictions += 1;
        }
        let charge = self.0.pool.get().map(|pool| pool.cache(host + device));
        // Evict and validate both quotas before allocating a detached payload.
        // Serialize this short publication so concurrent copies share the bound.
        let batch = match charge {
            Some(None) => None,
            _ => detached(&batch),
        };
        let Some(batch) = batch else {
            state.stats.refused += 1;
            state.stats.entries = state.entries.len();
            return;
        };
        state.entries.push(Entry {
            key,
            value: Cached {
                batch,
                table: build.table.clone(),
                device_bytes: device,
            },
            host,
            _charge: charge.flatten(),
        });
        state.stats.host_bytes += host;
        state.stats.device_bytes += device;
        state.stats.entries = state.entries.len();
        state.stats.inserts += 1;
    }
}
impl fmt::Debug for JoinBuildCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("JoinBuildCache")
            .field(&self.stats())
            .finish()
    }
}

#[cfg(all(test, any(feature = "cpu", feature = "metal")))]
mod tests {
    use super::*;
    use crate::{
        Executor,
        datafusion::{
            AdapterOptions, Placement, SharedLimits, SharedResources, register,
            resources::DeviceHold,
        },
    };
    use ::datafusion::{
        datasource::MemTable,
        execution::session_state::SessionStateBuilder,
        physical_plan::collect,
        prelude::{SessionConfig, SessionContext},
    };
    use arrow_array::Int64Array;
    use std::sync::atomic::AtomicBool;

    fn join(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
        if plan.is::<CubeHashJoinExec>() {
            return Some(plan.clone());
        }
        plan.children().into_iter().find_map(join)
    }
    #[test]
    fn detached_payload_releases_original_nested_and_view_owners() {
        use arrow_array::{ArrayRef, ListArray, StringViewArray, types::Int32Type};
        let long_a = "a".repeat(128);
        let long_b = "b".repeat(256);
        let values: ArrayRef =
            Arc::new(Int64Array::from(vec![Some(0), Some(1), None, Some(3)]).slice(1, 3));
        let views: ArrayRef = Arc::new(
            StringViewArray::from(vec![
                Some("prefix"),
                Some(long_a.as_str()),
                None,
                Some(long_b.as_str()),
            ])
            .slice(1, 3),
        );
        let lists: ArrayRef = Arc::new(
            ListArray::from_iter_primitive::<Int32Type, _, _>([
                Some(vec![Some(0)]),
                None,
                Some(vec![Some(1), None]),
                Some(vec![Some(2)]),
            ])
            .slice(1, 3),
        );
        let batch =
            RecordBatch::try_from_iter([("i", values), ("s", views), ("l", lists)]).unwrap();
        let resources = SharedResources::default();
        let mut lease = resources.request(&batch, 0).unwrap();
        let owned = lease.output(batch).unwrap();
        lease.complete();
        drop(lease);
        assert!(resources.snapshot().host_bytes > 0);
        let copied = detached(&owned).unwrap();
        drop(owned);
        assert_eq!(resources.snapshot().host_bytes, 0);
        let ints = copied
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ints.iter().collect::<Vec<_>>(), [Some(1), None, Some(3)]);
        let strings = copied
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(
            strings.iter().collect::<Vec<_>>(),
            [Some(long_a.as_str()), None, Some(long_b.as_str())]
        );
        let lists = copied
            .column(2)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert!(lists.is_null(0));
        let middle = lists.value(1);
        assert_eq!(
            middle
                .as_any()
                .downcast_ref::<arrow_array::Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [Some(1), None]
        );
    }
    #[test]
    fn detached_compacts_sparse_string_view_buffers_before_copying() {
        use arrow_array::{ArrayRef, StringViewArray, builder::StringViewBuilder};

        let unused = "u".repeat(64 * 1024);
        let live = "selected-value-longer-than-inline".to_owned();
        let mut builder = StringViewBuilder::new();
        builder.append_value(&unused);
        builder.append_value(&live);
        builder.append_null();
        builder.append_value("inline");
        let full = builder.finish();
        let selected = full.slice(1, 3);
        let source_bytes = selected
            .data_buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        let referenced = selected
            .iter()
            .flatten()
            .filter(|value| value.len() > 12)
            .map(str::len)
            .sum::<usize>();
        assert_eq!(selected.views().as_ptr(), full.views()[1..].as_ptr());
        assert!(
            referenced < source_bytes,
            "referenced={referenced}, source={source_bytes}"
        );

        let batch =
            RecordBatch::try_from_iter([("view", Arc::new(selected.clone()) as ArrayRef)]).unwrap();
        let copied = detached(&batch).unwrap();
        assert_eq!(copied.schema(), batch.schema());
        assert_eq!(copied.num_rows(), 3);

        let output = copied
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(output.offset(), 0);
        assert_eq!(output.null_count(), 1);
        assert_eq!(
            output.iter().collect::<Vec<_>>(),
            [Some(live.as_str()), None, Some("inline")]
        );
        let compacted_bytes = output
            .data_buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        assert!(
            compacted_bytes <= live.len() + 64,
            "compacted={compacted_bytes}"
        );
        let source_ptrs = selected
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_ptr())
            .collect::<Vec<_>>();
        assert!(
            output
                .data_buffers()
                .iter()
                .all(|buffer| !source_ptrs.contains(&buffer.as_ptr()))
        );
    }

    #[test]
    fn null_descriptors_do_not_expand_during_detachment() {
        let one = StringViewArray::from(vec!["x".repeat(16384)]);
        let array = StringViewArray::try_new(
            vec![one.views()[0]; 256].into(),
            one.data_buffers().to_vec(),
            Some(NullBuffer::new_null(256)),
        )
        .unwrap();
        let batch =
            RecordBatch::try_from_iter([("v", Arc::new(array) as arrow_array::ArrayRef)]).unwrap();
        let copy = detached(&batch).unwrap();
        let v = copy
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(v.null_count(), 256);
        assert!(v.data_buffers().iter().map(Buffer::len).sum::<usize>() <= 16384);
    }

    #[test]
    fn detached_does_not_gc_repeated_long_view_references() {
        use arrow_array::{ArrayRef, StringViewArray, builder::StringViewBuilder};

        let value = "the-same-referenced-long-value".to_owned();
        let mut builder = StringViewBuilder::new().with_deduplicate_strings();
        for _ in 0..4 {
            builder.append_value(&value);
        }
        let source = builder.finish();
        let backing_bytes = source
            .data_buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        let referenced_bytes = source.iter().flatten().map(str::len).sum::<usize>();
        assert!(referenced_bytes > backing_bytes);

        let batch =
            RecordBatch::try_from_iter([("view", Arc::new(source.clone()) as ArrayRef)]).unwrap();
        let copied = detached(&batch).unwrap();
        let output = copied
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(output.len(), 4);
        assert_eq!(
            output.iter().collect::<Vec<_>>(),
            vec![Some(value.as_str()); 4]
        );
        let output_bytes = output
            .data_buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        assert_eq!(
            output_bytes, backing_bytes,
            "do not expand deduplicated backing data"
        );
        assert_ne!(
            output.data_buffers()[0].as_ptr(),
            source.data_buffers()[0].as_ptr(),
            "detached payload still owns an independent copy"
        );
    }

    #[test]
    fn detached_compacts_sparse_binary_view_buffers_before_copying() {
        use arrow_array::{ArrayRef, BinaryViewArray, builder::BinaryViewBuilder};

        let unused = vec![0x7f; 64 * 1024];
        let live: Vec<u8> = (0..96).map(|i| (i * 37) as u8).collect();
        let mut builder = BinaryViewBuilder::new();
        builder.append_value(unused.as_slice());
        builder.append_value(live.as_slice());
        builder.append_null();
        builder.append_value(b"inline");
        let full = builder.finish();
        let selected = full.slice(1, 3);
        let source_bytes = selected
            .data_buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        let referenced = selected
            .iter()
            .flatten()
            .filter(|value| value.len() > 12)
            .map(|value| value.len())
            .sum::<usize>();
        assert_eq!(selected.views().as_ptr(), full.views()[1..].as_ptr());
        assert!(
            referenced.saturating_mul(2) < source_bytes,
            "referenced={referenced}, source={source_bytes}"
        );

        let batch =
            RecordBatch::try_from_iter([("view", Arc::new(selected.clone()) as ArrayRef)]).unwrap();
        let copied = detached(&batch).unwrap();
        assert_eq!(copied.schema(), batch.schema());
        assert_eq!(copied.num_rows(), 3);

        let output = copied
            .column(0)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        assert_eq!(output.offset(), 0);
        assert_eq!(output.null_count(), 1);
        assert_eq!(
            output.iter().collect::<Vec<_>>(),
            [Some(live.as_slice()), None, Some(b"inline".as_slice())]
        );
        let compacted_bytes = output
            .data_buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum::<usize>();
        assert!(
            compacted_bytes <= live.len() + 64,
            "compacted={compacted_bytes}"
        );
        let source_ptrs = selected
            .data_buffers()
            .iter()
            .map(|buffer| buffer.as_ptr())
            .collect::<Vec<_>>();
        assert!(
            output
                .data_buffers()
                .iter()
                .all(|buffer| !source_ptrs.contains(&buffer.as_ptr()))
        );
    }

    async fn lifecycle(executor: Executor) {
        let resources = SharedResources::new(SharedLimits {
            max_device_bytes: 1 << 20,
            max_host_bytes: 2 << 20,
            ..Default::default()
        });
        let cache = JoinBuildCache::new(8 << 20, 1 << 20, 4);
        let options = AdapterOptions::with_resources(executor, resources.clone())
            .with_join_placement(Placement::Device)
            .with_join_chains(false)
            .with_join_build_cache(cache.clone());
        let weak = Arc::downgrade(options.engine.as_ref().unwrap());
        let mut config = SessionConfig::new().with_target_partitions(1);
        config.options_mut().optimizer.join_reordering = false;
        let ctx = SessionContext::new_with_state(
            register(
                SessionStateBuilder::new_with_default_features().with_config(config),
                options,
            )
            .build(),
        );
        for (name, values) in [("d", vec![1i64, 2, 3]), ("f", vec![2, 3, 4, 5])] {
            let b = RecordBatch::try_from_iter([(
                "k",
                Arc::new(Int64Array::from(values)) as arrow_array::ArrayRef,
            )])
            .unwrap();
            ctx.register_table(
                name,
                Arc::new(MemTable::try_new(b.schema(), vec![vec![b]]).unwrap()),
            )
            .unwrap();
        }
        let sql = "SELECT d.k AS dk, f.k AS fk FROM d JOIN f ON d.k=f.k";
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let cube = join(&plan).expect("device join placed");
        let cube_exec = cube.downcast_ref::<CubeHashJoinExec>().unwrap();
        let canceled = Arc::new(AtomicBool::new(true));
        assert!(
            CubeHashJoinExec::collect_build(
                cube_exec.source.clone(),
                cube_exec.engine.clone(),
                ctx.task_ctx(),
                canceled,
                0,
                None
            )
            .await
            .is_err()
        );
        assert_eq!(cache.stats().entries, 0);
        let rows = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        drop(rows);
        assert_eq!(cache.stats().entries, 1);
        let bytes = cache.stats().device_bytes;
        let mut device = DeviceHold::new(&resources);
        device
            .reserve(resources.limits().max_device_bytes - bytes + 1)
            .unwrap();
        assert!(
            collect(plan.clone(), ctx.task_ctx()).await.is_err(),
            "cache hit must readmit full table"
        );
        drop(device);
        assert_eq!(resources.snapshot().device_bytes, 0);
        let payload = {
            let state = cache.0.state.lock().unwrap();
            batch_buffers(&state.entries[0].value.batch)
                .values()
                .sum::<u64>()
        };
        let mut host = resources.stream(1).unwrap();
        host.workspace(
            resources.limits().max_host_bytes - resources.snapshot().host_bytes - 4224 - payload
                + 1,
        )
        .unwrap();
        assert!(
            collect(plan.clone(), ctx.task_ctx()).await.is_err(),
            "cached payload must be admitted"
        );
        host.finish(false);
        drop(host);
        assert_eq!(
            (
                resources.snapshot().device_bytes,
                resources.snapshot().host_bytes,
                resources.snapshot().active_streams
            ),
            (0, 0, 0)
        );
        let rows = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        drop(rows);
        assert!(cache.stats().hits >= 3);
        // A shared cache does not match a new engine, even for the same source.
        let other = Arc::new(Engine::with_resources(
            cube_exec.engine.executor.clone(),
            resources.clone(),
        ));
        let j = cube_exec.hash_join();
        // Empty tables retain 8-byte key padding + 8-byte slots + 4-byte next.
        // Reject before device work at 19 B, and account exactly at 20 B.
        for limit in [19, 20] {
            let pool = SharedResources::new(SharedLimits {
                max_device_bytes: limit,
                ..Default::default()
            });
            let engine = Arc::new(Engine::with_resources(
                cube_exec.engine.executor.clone(),
                pool.clone(),
            ));
            let before = engine.executor.stats().allocation_calls;
            let result = super::super::device_table(
                &engine,
                j,
                RecordBatch::new_empty(j.left().schema()),
                j.on().iter().map(|(l, _)| l.clone()).collect(),
                None,
                false,
                Arc::new(AtomicBool::new(false)),
            )
            .await;
            if limit == 19 {
                assert!(result.is_err());
                assert_eq!(engine.executor.stats().allocation_calls, before);
            } else {
                let (table, _, _, lease) = result.unwrap();
                assert_eq!(table.retained_bytes(), 20);
                assert_eq!(pool.snapshot().device_bytes, 20);
                drop(table);
                drop(lease);
            }
            assert_eq!(
                (pool.snapshot().device_bytes, pool.snapshot().active_streams),
                (0, 0)
            );
        }

        let limited: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(j.left().clone()).with_fetch(Some(1)));
        assert!(source(&limited, &cube_exec.engine, &mut vec![]).is_none());

        let key = cache.key(j, &other).unwrap();
        assert!(cache.get(&key).is_none());
        drop(key);
        drop(other);
        drop(cube);
        drop(plan);
        drop(ctx);
        for _ in 0..200 {
            if weak.strong_count() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert!(weak.upgrade().is_none(), "cache must not retain engine");
        assert_eq!(
            cache.stats().entries,
            1,
            "residency can outlive its engine until clear"
        );
        cache.clear();
        assert_eq!(
            (
                cache.stats().host_bytes,
                cache.stats().device_bytes,
                cache.stats().entries
            ),
            (0, 0, 0)
        );
        assert_eq!(resources.snapshot().active_requests, 0);
    }
    #[cfg(feature = "cpu")]
    #[tokio::test(flavor = "multi_thread")]
    async fn cpu_cached_build_lifecycle() {
        lifecycle(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap()).await;
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn metal_cached_build_lifecycle() {
        lifecycle(
            Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap(),
        )
        .await;
    }
}
