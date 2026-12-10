//! Immutable device snapshots and explicit blocking completion/materialization.

use crate::completion::{ExitContext, check_all, synchronize};
use crate::{
    Batch, DataType, Error, ExecutionError, Executor, Field, InputKind, KernelProgram,
    NullableBool, NullableF32, NullableI32, Parameters,
    abi::{BindingError, BindingLayout, BufferSource},
    executor::{OutputBytes, SubmittedExpression, decode_validity, read_plane},
};
use cubecl::{bytes::Bytes, prelude::Client, server::Handle};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Cumulative explicit Cuberel transfers, allocation attempts and submissions, shared by executor
/// clones. Excludes runtime metadata, implicit backend copies and allocator caches.
/// Transfer bytes count successful readbacks or uploaded payloads; allocation
/// bytes count requested capacities, including unsuccessful allocation attempts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionStats {
    /// Runtime input create calls; Batched submits multiple planes per call.
    pub upload_calls: u64,
    pub upload_bytes: u64,
    pub readback_calls: u64,
    pub readback_bytes: u64,
    pub kernel_launches: u64,
    /// Selection count reads; aggregate state count words are ordinary readbacks.
    pub count_readbacks: u64,
    /// Explicit requested logical allocation attempts; excludes runtime metadata/cache.
    pub allocation_calls: u64,
    /// Requested capacities; grouped inputs include their explicit backing padding.
    pub allocation_bytes: u64,
}

/// One cumulative execution counter. Every increment also goes to the
/// [`Tally`] installed on the calling thread, if any, so a SQL worker sees
/// only its own work while other requests run concurrently on the device.
pub(crate) struct Counter {
    value: AtomicU64,
    slot: usize,
}
impl Counter {
    const fn new(slot: usize) -> Self {
        Self {
            value: AtomicU64::new(0),
            slot,
        }
    }
    pub(crate) fn fetch_add(&self, value: u64, order: Ordering) -> u64 {
        TALLY.with(|tally| {
            if let Some(tally) = &*tally.borrow() {
                let cell = &tally[self.slot];
                cell.set(cell.get().saturating_add(value));
            }
        });
        self.value.fetch_add(value, order)
    }
    pub(crate) fn load(&self, order: Ordering) -> u64 {
        self.value.load(order)
    }
}
const UPLOADS: usize = 0;
const UPLOAD_BYTES: usize = 1;
const UPLOAD_BUFFERS: usize = 2;
const READS: usize = 3;
const READ_BUFFERS: usize = 4;
const READ_BYTES: usize = 5;
const LAUNCHES: usize = 6;
const COUNT_READS: usize = 7;
const ALLOCATIONS: usize = 8;
const ALLOCATION_BYTES: usize = 9;
const SLOTS: usize = 10;
type Slots = [std::cell::Cell<u64>; SLOTS];
std::thread_local! {
    static TALLY: std::cell::RefCell<Option<std::rc::Rc<Slots>>> =
        const { std::cell::RefCell::new(None) };
}
/// Counts the execution counters' increments made on this thread while it
/// lives, for one blocking SQL worker; restores any previous tally on drop.
pub(crate) struct Tally {
    slots: std::rc::Rc<Slots>,
    previous: Option<std::rc::Rc<Slots>>,
}
impl Tally {
    pub(crate) fn new() -> Self {
        let slots = std::rc::Rc::new(std::array::from_fn(|_| std::cell::Cell::new(0)));
        let previous = TALLY.with(|tally| tally.replace(Some(slots.clone())));
        Self { slots, previous }
    }
    fn get(&self, slot: usize) -> u64 {
        self.slots[slot].get()
    }
    /// This thread's increments so far, as [`ExecutionStats`].
    pub(crate) fn stats(&self) -> ExecutionStats {
        ExecutionStats {
            upload_calls: self.get(UPLOADS),
            upload_bytes: self.get(UPLOAD_BYTES),
            readback_calls: self.get(READS),
            readback_bytes: self.get(READ_BYTES),
            kernel_launches: self.get(LAUNCHES),
            count_readbacks: self.get(COUNT_READS),
            allocation_calls: self.get(ALLOCATIONS),
            allocation_bytes: self.get(ALLOCATION_BYTES),
        }
    }
    pub(crate) fn upload_buffers(&self) -> u64 {
        self.get(UPLOAD_BUFFERS)
    }
    pub(crate) fn readback_buffers(&self) -> u64 {
        self.get(READ_BUFFERS)
    }
}
impl Drop for Tally {
    fn drop(&mut self) {
        TALLY.with(|tally| tally.replace(self.previous.take()));
    }
}

pub(crate) struct ExecutionCounters {
    uploads: Counter,
    upload_bytes: Counter,
    upload_buffers: Counter,
    reads: Counter,
    read_buffers: Counter,
    read_bytes: Counter,
    pub(crate) launches: Counter,
    pub(crate) count_reads: Counter,
    allocations: Counter,
    allocation_bytes: Counter,
}
impl Default for ExecutionCounters {
    fn default() -> Self {
        Self {
            uploads: Counter::new(UPLOADS),
            upload_bytes: Counter::new(UPLOAD_BYTES),
            upload_buffers: Counter::new(UPLOAD_BUFFERS),
            reads: Counter::new(READS),
            read_buffers: Counter::new(READ_BUFFERS),
            read_bytes: Counter::new(READ_BYTES),
            launches: Counter::new(LAUNCHES),
            count_reads: Counter::new(COUNT_READS),
            allocations: Counter::new(ALLOCATIONS),
            allocation_bytes: Counter::new(ALLOCATION_BYTES),
        }
    }
}
impl ExecutionCounters {
    pub(crate) fn read(
        &self,
        client: &Client,
        handle: Handle,
        expected: usize,
    ) -> Result<Bytes, ExecutionError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_buffers.fetch_add(1, Ordering::Relaxed);
        let bytes = read_plane(client, handle, expected)?;
        self.read_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(bytes)
    }
    /// Read immutable U32 scalar planes together. Count one runtime API call,
    /// but expose every requested buffer separately from the call count.
    pub(crate) fn read_words(
        &self,
        client: &Client,
        handles: Vec<Handle>,
    ) -> Result<Vec<u32>, ExecutionError> {
        if handles.is_empty() {
            return Ok(Vec::new());
        }
        let expected = handles.len();
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_buffers
            .fetch_add(expected as u64, Ordering::Relaxed);
        let data = {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::ReadbackApiNs);
            client.read(handles).map_err(ExecutionError::Backend)?
        };
        let _decode = crate::profiling::scope!(crate::profiling::Metric::ScalarDecodeNs);
        if data.len() != expected {
            return Err(ExecutionError::InvalidAggregation {
                reason: "unexpected scalar readback plane count",
            });
        }
        let words = data
            .iter()
            .map(|bytes| {
                let raw: &[u8] = bytes;
                let word: [u8; 4] = raw.try_into().map_err(|_| ExecutionError::OutputLength {
                    expected: 4,
                    actual: bytes.len(),
                })?;
                Ok(u32::from_ne_bytes(word))
            })
            .collect::<Result<Vec<_>, ExecutionError>>()?;
        self.read_bytes
            .fetch_add((words.len() as u64) * 4, Ordering::Relaxed);
        Ok(words)
    }
    /// Read row-sized planes together in one runtime API call. Each plane must
    /// have exactly its expected byte length; the buffer count is exposed
    /// separately from the call count, as for scalar words.
    pub(crate) fn read_planes(
        &self,
        client: &Client,
        planes: Vec<(Handle, usize)>,
    ) -> Result<Vec<Bytes>, ExecutionError> {
        if planes.is_empty() {
            return Ok(Vec::new());
        }
        let (handles, expected): (Vec<_>, Vec<_>) = planes.into_iter().unzip();
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_buffers
            .fetch_add(handles.len() as u64, Ordering::Relaxed);
        let data = {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::ReadbackApiNs);
            client.read(handles).map_err(ExecutionError::Backend)?
        };
        if data.len() != expected.len() {
            return Err(ExecutionError::OutputLength {
                expected: expected.len(),
                actual: data.len(),
            });
        }
        for (bytes, &expected) in data.iter().zip(&expected) {
            if bytes.len() != expected {
                return Err(ExecutionError::OutputLength {
                    expected,
                    actual: bytes.len(),
                });
            }
        }
        self.read_bytes
            .fetch_add(expected.iter().map(|&n| n as u64).sum(), Ordering::Relaxed);
        Ok(data)
    }
    fn snapshot(&self) -> ExecutionStats {
        ExecutionStats {
            upload_calls: self.uploads.load(Ordering::Relaxed),
            upload_bytes: self.upload_bytes.load(Ordering::Relaxed),
            readback_calls: self.reads.load(Ordering::Relaxed),
            readback_bytes: self.read_bytes.load(Ordering::Relaxed),
            kernel_launches: self.launches.load(Ordering::Relaxed),
            count_readbacks: self.count_reads.load(Ordering::Relaxed),
            allocation_calls: self.allocations.load(Ordering::Relaxed),
            allocation_bytes: self.allocation_bytes.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone)]
struct ResidentColumn {
    field: Field,
    has_null: bool,
    validity_kind: crate::abi::InputValidity,
    values: Option<Handle>,
    validity: Option<Handle>,
}

/// An owned, immutable upload of exactly the columns present in a host Batch.
/// No host borrows, raw imports, implicit address cache or mutable buffers.
/// Independently uploaded snapshots have distinct identities, even if equal.
#[derive(Clone)]
pub struct DeviceBatch {
    client: Client,
    rows: u32,
    pub(crate) source: Arc<crate::backing::BatchSource>,
    columns: BTreeMap<String, ResidentColumn>,
}
impl DeviceBatch {
    pub fn row_count(&self) -> u32 {
        self.rows
    }
    pub fn columns(&self) -> impl ExactSizeIterator<Item = &Field> {
        self.columns.values().map(|c| &c.field)
    }
    pub fn same_source(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.source, &other.source)
    }
    pub(crate) fn logical_bytes(&self) -> Result<u64, crate::BudgetError> {
        Ok(self.source.input_bytes)
    }
    /// This batch plus device planes produced for it (same row count):
    /// `(name, type, nullable, values, dense validity)`. The planes become
    /// dense-validity columns; a name already present is an error.
    pub(crate) fn with_planes(
        &self,
        planes: Vec<(String, DataType, bool, Handle, Handle)>,
    ) -> Result<Self, ExecutionError> {
        let mut columns = self.columns.clone();
        let mut bytes = self.source.input_bytes;
        for (name, ty, nullable, values, validity) in planes {
            bytes += values.size_in_used() + validity.size_in_used();
            let column = ResidentColumn {
                field: Field::new(&name, ty).with_nullable(nullable),
                has_null: nullable,
                validity_kind: crate::abi::InputValidity::Dense,
                values: (self.rows != 0).then_some(values),
                validity: (self.rows != 0).then_some(validity),
            };
            if columns.insert(name, column).is_some() {
                return Err(ExecutionError::InvalidProjectionName);
            }
        }
        Ok(Self {
            client: self.client.clone(),
            rows: self.rows,
            source: Arc::new(crate::backing::BatchSource::new(bytes, None)),
            columns,
        })
    }
    pub(crate) fn handles(&self) -> Vec<Handle> {
        self.columns
            .values()
            .flat_map(|c| c.values.iter().chain(&c.validity).cloned())
            .collect()
    }
    // Private allocation-free descriptor; never submitted or exposed as a batch.
    pub(crate) fn describe(executor: &Executor, batch: &Batch<'_>) -> Result<Self, ExecutionError> {
        let rows = batch.row_count() as u64;
        if rows > u64::from(u32::MAX) / 4 {
            return Err(BindingError::AddressOverflow {
                field: "batch_byte_length",
                value: rows.saturating_mul(4),
            }
            .into());
        }
        Ok(Self {
            client: executor.client.clone(),
            rows: rows as u32,
            source: Arc::new(crate::backing::BatchSource::new(
                executor.input_bytes_batch(batch)?,
                None,
            )),
            columns: batch
                .columns()
                .map(|(name, data)| {
                    (
                        name.into(),
                        ResidentColumn {
                            field: Field::new(name, data.data_type()).with_nullable(
                                data.validity().is_some() || batch.bitmaps.contains_key(name),
                            ),
                            has_null: batch.validity(name, data).has_null(),
                            validity_kind: executor.input_kind(batch, name, data),
                            values: None,
                            validity: None,
                        },
                    )
                })
                .collect(),
        })
    }
    pub(crate) fn layout(&self, program: &KernelProgram) -> BindingLayout {
        BindingLayout::with_input_validities(program, |name| {
            self.columns
                .get(name)
                .map_or(crate::abi::InputValidity::Dense, |column| {
                    column.validity_kind
                })
        })
    }
    pub(crate) fn validate_client(&self, client: &Client) -> Result<(), ExecutionError> {
        if self.client.service_id() != client.service_id() {
            return Err(ExecutionError::ForeignDeviceBatch);
        }
        Ok(())
    }
    pub(crate) fn validate(
        &self,
        client: &Client,
        layout: &BindingLayout,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        self.validate_client(client)?;
        let extent = layout.extent(u64::from(self.rows))?;
        layout.bind_scalars(extent, parameters)?;
        for slot in layout.buffers() {
            if let BufferSource::Column(id) = slot.source() {
                let column = self.columns.get(slot.name()).ok_or_else(|| {
                    BindingError::from(Error::MissingInput {
                        kind: InputKind::Column,
                        name: slot.name().into(),
                    })
                })?;
                let expected = slot.element_type().numeric();
                if column.field.data_type() != expected {
                    return Err(BindingError::from(Error::TypeMismatch {
                        kind: InputKind::Column,
                        name: slot.name().into(),
                        expected,
                        actual: column.field.data_type(),
                    })
                    .into());
                }
                if column.has_null
                    && !layout
                        .buffers()
                        .iter()
                        .any(|s| s.source() == BufferSource::ColumnValidity(id))
                {
                    return Err(BindingError::from(Error::UnexpectedNull {
                        kind: InputKind::Column,
                        name: slot.name().into(),
                    })
                    .into());
                }
            }
        }
        Ok(())
    }
    pub(crate) fn value_handle(&self, name: &str) -> Handle {
        self.columns[name]
            .values
            .clone()
            .expect("nonempty validated batch")
    }
    pub(crate) fn validity_handle(&self, name: &str) -> Handle {
        self.columns[name]
            .validity
            .clone()
            .expect("nonempty validated batch")
    }
}

/// A completed column. Validity is always exposed, including all-valid programs.
#[derive(Clone, Debug, PartialEq)]
pub enum HostColumn {
    F32(NullableF32),
    I32(NullableI32),
    Bool(NullableBool),
}

/// One or more pending expression outputs, with a common completion boundary.
/// Clones share immutable outputs. Completion checks every retained resource and
/// every error plane before materialize returns any host columns.
#[derive(Clone)]
pub struct DeviceResult {
    client: Client,
    counters: Arc<ExecutionCounters>,
    outputs: Arc<Vec<(DataType, bool, SubmittedExpression)>>,
}
impl DeviceResult {
    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }
    /// Explicit blocking completion. Checked I32 error planes require readback;
    /// value and validity planes remain on device. Repeated calls repeat checks.
    pub fn complete(&self) -> Result<(), ExecutionError> {
        synchronize(&self.client, &self.handles())?;
        self.complete_in(&mut ExitContext::default())
    }
    pub(crate) fn handles(&self) -> Vec<Handle> {
        self.outputs
            .iter()
            .flat_map(|(_, _, o)| o.retained.iter().cloned())
            .collect()
    }
    pub(crate) fn complete_in(&self, _exit: &mut ExitContext) -> Result<(), ExecutionError> {
        check_all(
            self.outputs
                .iter()
                .map(|(_, _, o)| o.check_errors(&self.client, &self.counters)),
        )
    }
    /// Blocking readback after completion; no partial vector is returned on error.
    /// Output order matches the program slice passed to execute_many_resident.
    pub fn materialize(&self) -> Result<Vec<HostColumn>, ExecutionError> {
        self.complete()?;
        self.read_columns()
    }
    /// Read every output plane in one runtime call, then decode in output order.
    pub(crate) fn read_columns(&self) -> Result<Vec<HostColumn>, ExecutionError> {
        let planes = self
            .outputs
            .iter()
            .flat_map(|(_, _, output)| output.planes())
            .collect();
        let mut bytes = self.counters.read_planes(&self.client, planes)?.into_iter();
        self.outputs
            .iter()
            .map(|(ty, _, output)| {
                decode_host_column(*ty, output.take_bytes(&mut bytes), output.rows as usize)
            })
            .collect()
    }
    pub fn output_type(&self, index: usize) -> Option<DataType> {
        self.outputs.get(index).map(|o| o.0)
    }
    pub fn output_nullable(&self, index: usize) -> Option<bool> {
        self.outputs.get(index).map(|o| o.1)
    }
}

/// Below this many rows, column encoding stays on the calling thread: a
/// scoped thread costs tens of microseconds, comparable to encoding 64K rows.
/// Screening measured parallel encoding 10% slower on 64K-row aggregate
/// batches and faster on 256K-row batches, so 64K batches stay serial.
const PARALLEL_ENCODE_MIN_ROWS: usize = 131_072;

type EncodedColumn = (Bytes, Option<Bytes>);

/// Encode each column's value and validity planes on its own scoped thread
/// (the first on the caller). Pure host work: no runtime call, allocation
/// accounting or upload happens here, so upload order and admission are
/// unchanged. Profiling state is thread-local, so durations and byte counts are
/// recorded on the caller in column order; a worker panic is resumed here.
fn parallel_encode(
    batch: &Batch<'_>,
    columns: Vec<(
        &str,
        crate::ColumnData<'_>,
        crate::validity::HostValidity<'_>,
        crate::abi::InputValidity,
    )>,
    rows: usize,
) -> Vec<EncodedColumn> {
    use std::time::Instant;
    let encode = |(name, data, validity, kind): (
        &str,
        crate::ColumnData<'_>,
        crate::validity::HostValidity<'_>,
        crate::abi::InputValidity,
    )| {
        let start = Instant::now();
        let values = batch.value_bytes(name, data);
        let value_ns = start.elapsed();
        let start = Instant::now();
        let flags = validity.encode(rows, kind);
        (values, flags, value_ns, start.elapsed())
    };
    let results: Vec<_> = std::thread::scope(|scope| {
        let mut columns = columns.into_iter();
        let first = columns.next();
        let workers: Vec<_> = columns.map(|c| scope.spawn(move || encode(c))).collect();
        let first = first.map(encode);
        first
            .into_iter()
            .chain(workers.into_iter().map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            }))
            .collect()
    });
    let nanos = |d: std::time::Duration| d.as_nanos().min(u64::MAX as u128) as u64;
    results
        .into_iter()
        .map(|(values, flags, value_ns, validity_ns)| {
            use crate::profiling::{Metric, add};
            add(Metric::ValueEncodeNs, nanos(value_ns));
            add(Metric::ValueEncodeBytes, values.len() as u64);
            add(Metric::ValidityEncodeNs, nanos(validity_ns));
            if let Some(flags) = &flags {
                add(Metric::ValidityEncodeBytes, flags.len() as u64);
            }
            (values, flags)
        })
        .collect()
}

/// A private request's immutable geometry. Handles of sibling planes retain the
/// entire backing until the runtime's existing completion/drain boundary.
/// This does not grant public output aliasing or cross-request reuse.
#[derive(Debug)]
pub(crate) struct ScratchLayout {
    sizes: Vec<usize>,
    alignment: Option<u64>,
    pub(crate) bytes: u64,
}

impl ScratchLayout {
    fn new(
        sizes: &[usize],
        alignment: Option<u64>,
        max_page: u64,
    ) -> Result<Self, crate::BudgetError> {
        let plain = sizes.iter().try_fold(0u64, |n, &s| {
            crate::budget::add(n, s as u64, "scratch planes")
        })?;
        let backing = alignment.and_then(|a| grouped_bytes(sizes.iter().map(|&s| s as u64), a));
        let grouped = backing.filter(|&b| {
            sizes.len() > 1 && b <= max_page.min(isize::MAX as u64).min(u64::from(u32::MAX))
        });
        Ok(Self {
            sizes: sizes.to_vec(),
            alignment: grouped.and(alignment),
            bytes: grouped.unwrap_or(plain),
        })
    }
    pub(crate) fn allocate(&self, executor: &Executor) -> Vec<Handle> {
        executor.allocate_grouped(&self.sizes, self.alignment)
    }
}

impl Executor {
    /// Plan before admitting or allocating; native layouts are pinned by the
    /// same geometry used for submission. Oversized requests keep separate planes.
    pub(crate) fn scratch_layout(&self, sizes: &[usize]) -> Result<ScratchLayout, ExecutionError> {
        let memory = &self.client.properties().memory;
        let alignment = matches!(self.client.name(), "cpu" | "metal").then_some(memory.alignment);
        Ok(ScratchLayout::new(sizes, alignment, memory.max_page_size)?)
    }
    pub fn stats(&self) -> ExecutionStats {
        self.counters.snapshot()
    }
    /// Input plane descriptors successfully submitted, distinct from create API calls.
    pub fn upload_buffers(&self) -> u64 {
        self.counters.upload_buffers.load(Ordering::Relaxed)
    }
    /// Cumulative buffer descriptors requested by explicit read APIs, including
    /// failed requests. Excludes implicit backend transfers and shares clone counters.
    pub fn readback_buffers(&self) -> u64 {
        self.counters.read_buffers.load(Ordering::Relaxed)
    }
    pub(crate) fn allocate(&self, bytes: usize) -> Handle {
        self.counters.allocations.fetch_add(1, Ordering::Relaxed);
        self.counters
            .allocation_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        let _profile = crate::profiling::scope!(crate::profiling::Metric::RuntimeAllocateNs);
        self.client.empty(bytes)
    }
    /// Allocate `sizes` (bytes) as aligned planes of one backing with a single
    /// runtime call when `alignment` is given and the backing fits one page;
    /// otherwise one allocation per plane. Counts one allocation call and the
    /// padded backing bytes for a grouped request.
    pub(crate) fn allocate_grouped(&self, sizes: &[usize], alignment: Option<u64>) -> Vec<Handle> {
        let max = self
            .client
            .properties()
            .memory
            .max_page_size
            .min(isize::MAX as u64)
            .min(u64::from(u32::MAX));
        let backing = alignment.and_then(|a| grouped_bytes(sizes.iter().map(|&s| s as u64), a));
        let Some(backing) = backing.filter(|&b| sizes.len() > 1 && b <= max) else {
            return sizes.iter().map(|&size| self.allocate(size)).collect();
        };
        use cubecl::server::{MemoryLayoutDescriptor, MemoryLayoutStrategy};
        self.counters.allocations.fetch_add(1, Ordering::Relaxed);
        self.counters
            .allocation_bytes
            .fetch_add(backing, Ordering::Relaxed);
        let layouts = {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::RuntimeAllocateNs);
            self.client.empty_tensors(
                sizes
                    .iter()
                    .map(|&size| {
                        MemoryLayoutDescriptor::new(
                            MemoryLayoutStrategy::Contiguous,
                            [size].into(),
                            1,
                        )
                    })
                    .collect(),
            )
        };
        assert_eq!(layouts.len(), sizes.len(), "grouped plane count changed");
        let id = layouts[0].memory.memory.clone().binding().id().value;
        assert!(
            layouts.iter().zip(sizes).all(|(l, &size)| l
                .memory
                .memory
                .clone()
                .binding()
                .id()
                .value
                == id
                && l.memory.size() == backing
                && l.memory.size_in_used() == size as u64),
            "pinned grouped allocation layout changed"
        );
        layouts.into_iter().map(|l| l.memory).collect()
    }
    // The input plane is already owned and aligned before entering the queued
    // write. Keep its exact logical length and the existing runtime failure path.
    pub(crate) fn upload_owned_bytes(&self, bytes: Bytes) -> Handle {
        let length = bytes.len();
        self.counters.allocations.fetch_add(1, Ordering::Relaxed);
        self.counters
            .allocation_bytes
            .fetch_add(length as u64, Ordering::Relaxed);
        let handle = {
            let _profile = crate::profiling::scope!(crate::profiling::Metric::RuntimeUploadNs);
            self.client.create(bytes)
        };
        self.counters.uploads.fetch_add(1, Ordering::Relaxed);
        self.counters.upload_buffers.fetch_add(1, Ordering::Relaxed);
        self.counters
            .upload_bytes
            .fetch_add(length as u64, Ordering::Relaxed);
        handle
    }
    /// Upload exactly the supplied columns once. To upload a subset, construct a
    /// Batch containing that subset. Missing query inputs fail; no implicit upload.
    /// Each column has a dense validity plane (all ones when non-nullable), so
    /// later nullable programs need no new column uploads. Zero rows allocate none.
    /// CubeCL allocation/transport APIs can panic, as in synchronous execution.
    pub fn upload(&self, batch: &Batch<'_>) -> Result<DeviceBatch, ExecutionError> {
        // Independent of any program; use the common ABI's conservative limits.
        let rows = batch.row_count() as u64;
        if rows > u64::from(u32::MAX) / 4 {
            return Err(BindingError::AddressOverflow {
                field: "batch_byte_length",
                value: rows.saturating_mul(4),
            }
            .into());
        }
        let bytes = self.input_bytes_batch(batch)?;
        self.enforce(crate::ResourceEstimate {
            input_bytes: bytes,
            device_bytes: bytes,
            retained_bytes: bytes,
            output_rows: rows,
            stages: 1,
            ..crate::ResourceEstimate::default()
        })?;
        if self.input_validity == crate::InputValidityMode::Compact || !batch.bitmaps.is_empty() {
            return self.upload_compact(batch, bytes);
        }
        if self.input_upload == crate::InputUploadMode::Batched
            && rows != 0
            && batch.columns().count() != 0
        {
            return self.upload_batched(batch, bytes);
        }
        let mut columns = BTreeMap::new();
        for (name, data) in batch.columns() {
            let validity = data.validity();
            let has_null = validity.is_some_and(|v| v.contains(&0));
            let (values, flags) = if rows == 0 {
                (None, None)
            } else {
                let bytes = {
                    let _profile =
                        crate::profiling::scope!(crate::profiling::Metric::ValueEncodeNs);
                    let bytes = batch.value_bytes(name, data);
                    crate::profiling::add(
                        crate::profiling::Metric::ValueEncodeBytes,
                        bytes.len() as u64,
                    );
                    bytes
                };
                let values = self.upload_owned_bytes(bytes);
                let flags = {
                    let _profile =
                        crate::profiling::scope!(crate::profiling::Metric::ValidityEncodeNs);
                    let flags = crate::input_bytes::validity(validity, batch.row_count());
                    crate::profiling::add(
                        crate::profiling::Metric::ValidityEncodeBytes,
                        flags.len() as u64,
                    );
                    flags
                };
                (Some(values), Some(self.upload_owned_bytes(flags)))
            };
            columns.insert(
                name.into(),
                ResidentColumn {
                    field: Field::new(name, data.data_type()).with_nullable(validity.is_some()),
                    has_null,
                    validity_kind: crate::abi::InputValidity::Dense,
                    values,
                    validity: flags,
                },
            );
        }
        Ok(DeviceBatch {
            client: self.client.clone(),
            rows: rows as u32,
            source: Arc::new(crate::backing::BatchSource::new(bytes, None)),
            columns,
        })
    }
    fn upload_batched(
        &self,
        batch: &Batch<'_>,
        backing_bytes: u64,
    ) -> Result<DeviceBatch, ExecutionError> {
        use cubecl::server::{MemoryLayoutDescriptor, MemoryLayoutStrategy};
        let payload_bytes =
            crate::budget::upload_bytes(batch.row_count() as u64, &batch.value_widths())?;
        let plane_count =
            batch
                .columns()
                .count()
                .checked_mul(2)
                .ok_or(crate::BudgetError::Overflow {
                    component: "input plane descriptors",
                })?;
        let mut descriptors = Vec::with_capacity(plane_count);
        let mut lengths = Vec::with_capacity(plane_count);
        let mut columns = BTreeMap::new();
        for (name, data) in batch.columns() {
            let validity = data.validity();
            let values = {
                let _span = crate::profiling::scope!(crate::profiling::Metric::ValueEncodeNs);
                let bytes = batch.value_bytes(name, data);
                crate::profiling::add(
                    crate::profiling::Metric::ValueEncodeBytes,
                    bytes.len() as u64,
                );
                bytes
            };
            let flags = {
                let _span = crate::profiling::scope!(crate::profiling::Metric::ValidityEncodeNs);
                let bytes = crate::input_bytes::validity(validity, batch.row_count());
                crate::profiling::add(
                    crate::profiling::Metric::ValidityEncodeBytes,
                    bytes.len() as u64,
                );
                bytes
            };
            for bytes in [values, flags] {
                lengths.push(bytes.len() as u64);
                descriptors.push((
                    MemoryLayoutDescriptor::new(
                        MemoryLayoutStrategy::Contiguous,
                        [bytes.len()].into(),
                        1,
                    ),
                    bytes,
                ));
            }
            columns.insert(
                name.to_string(),
                ResidentColumn {
                    field: Field::new(name, data.data_type()).with_nullable(validity.is_some()),
                    has_null: validity.is_some_and(|v| v.contains(&0)),
                    validity_kind: crate::abi::InputValidity::Dense,
                    values: None,
                    validity: None,
                },
            );
        }
        self.counters.allocations.fetch_add(1, Ordering::Relaxed);
        self.counters
            .allocation_bytes
            .fetch_add(backing_bytes, Ordering::Relaxed);
        let layouts = {
            let _span = crate::profiling::scope!(crate::profiling::Metric::RuntimeUploadNs);
            self.client.create_tensors(descriptors)
        };
        assert_eq!(
            layouts.len(),
            plane_count,
            "pinned grouped layout shape changed"
        );
        let id = layouts[0].memory.memory.clone().binding().id().value;
        assert!(
            layouts.iter().zip(&lengths).all(|(l, &len)| l
                .memory
                .memory
                .clone()
                .binding()
                .id()
                .value
                == id
                && l.memory.size() == backing_bytes
                && l.memory.size_in_used() == len
                && l.strides[0] == 1),
            "pinned contiguous backing layout changed"
        );
        self.counters.uploads.fetch_add(1, Ordering::Relaxed);
        self.counters
            .upload_buffers
            .fetch_add(plane_count as u64, Ordering::Relaxed);
        self.counters
            .upload_bytes
            .fetch_add(payload_bytes, Ordering::Relaxed);
        let mut handles = layouts.into_iter().map(|l| l.memory);
        for column in columns.values_mut() {
            column.values = Some(handles.next().expect("value layout"));
            column.validity = Some(handles.next().expect("validity layout"));
        }
        Ok(DeviceBatch {
            client: self.client.clone(),
            rows: batch.row_count() as u32,
            source: Arc::new(crate::backing::BatchSource::new(backing_bytes, Some(id))),
            columns,
        })
    }
    fn upload_compact(
        &self,
        batch: &Batch<'_>,
        backing_bytes: u64,
    ) -> Result<DeviceBatch, ExecutionError> {
        use cubecl::server::{MemoryLayoutDescriptor, MemoryLayoutStrategy};
        let mut columns = BTreeMap::new();
        let mut planes = Vec::new();
        let rows = batch.row_count();
        let parallel = rows >= PARALLEL_ENCODE_MIN_ROWS && batch.columns().count() > 1;
        let mut encoded = if parallel {
            parallel_encode(
                batch,
                batch
                    .columns()
                    .map(|(name, data)| {
                        (
                            name,
                            data,
                            batch.validity(name, data),
                            self.input_kind(batch, name, data),
                        )
                    })
                    .collect(),
                rows,
            )
            .into_iter()
        } else {
            Vec::new().into_iter()
        };
        for (name, data) in batch.columns() {
            let validity = batch.validity(name, data);
            let kind = self.input_kind(batch, name, data);
            if parallel {
                let (values, flags) = encoded.next().expect("one encoding per column");
                planes.push(values);
                planes.extend(flags);
            } else if rows != 0 {
                let values = {
                    let _span = crate::profiling::scope!(crate::profiling::Metric::ValueEncodeNs);
                    let bytes = batch.value_bytes(name, data);
                    crate::profiling::add(
                        crate::profiling::Metric::ValueEncodeBytes,
                        bytes.len() as u64,
                    );
                    bytes
                };
                planes.push(values);
                let _span = crate::profiling::scope!(crate::profiling::Metric::ValidityEncodeNs);
                if let Some(bytes) = validity.encode(rows, kind) {
                    crate::profiling::add(
                        crate::profiling::Metric::ValidityEncodeBytes,
                        bytes.len() as u64,
                    );
                    planes.push(bytes);
                }
            }
            columns.insert(
                name.to_string(),
                ResidentColumn {
                    field: Field::new(name, data.data_type()).with_nullable(
                        data.validity().is_some() || batch.bitmaps.contains_key(name),
                    ),
                    has_null: validity.has_null(),
                    validity_kind: kind,
                    values: None,
                    validity: None,
                },
            );
        }
        let grouped = self.input_upload == crate::InputUploadMode::Batched && !planes.is_empty();
        let payload = planes.iter().map(|b| b.len() as u64).sum::<u64>();
        let count = planes.len();
        let lengths: Vec<_> = planes.iter().map(|b| b.len() as u64).collect();
        let handles = if grouped {
            self.counters.allocations.fetch_add(1, Ordering::Relaxed);
            self.counters
                .allocation_bytes
                .fetch_add(backing_bytes, Ordering::Relaxed);
            let layouts = {
                let _span = crate::profiling::scope!(crate::profiling::Metric::RuntimeUploadNs);
                self.client.create_tensors(
                    planes
                        .into_iter()
                        .map(|bytes| {
                            (
                                MemoryLayoutDescriptor::new(
                                    MemoryLayoutStrategy::Contiguous,
                                    [bytes.len()].into(),
                                    1,
                                ),
                                bytes,
                            )
                        })
                        .collect(),
                )
            };
            assert_eq!(layouts.len(), count, "pinned compact plane count changed");
            let id = layouts[0].memory.memory.clone().binding().id().value;
            assert!(
                layouts.iter().zip(lengths).all(|(layout, len)| layout
                    .memory
                    .memory
                    .clone()
                    .binding()
                    .id()
                    .value
                    == id
                    && layout.memory.size() == backing_bytes
                    && layout.memory.size_in_used() == len
                    && layout.strides[0] == 1),
                "pinned compact backing layout changed"
            );
            self.counters.uploads.fetch_add(1, Ordering::Relaxed);
            self.counters
                .upload_buffers
                .fetch_add(count as u64, Ordering::Relaxed);
            self.counters
                .upload_bytes
                .fetch_add(payload, Ordering::Relaxed);
            layouts.into_iter().map(|l| l.memory).collect::<Vec<_>>()
        } else {
            planes
                .into_iter()
                .map(|bytes| self.upload_owned_bytes(bytes))
                .collect()
        };
        let backing = if grouped {
            Some(handles[0].memory.clone().binding().id().value)
        } else {
            None
        };
        let mut handles = handles.into_iter();
        if batch.row_count() != 0 {
            for column in columns.values_mut() {
                column.values = Some(handles.next().expect("compact value plane"));
                if column.validity_kind != crate::abi::InputValidity::AllValid {
                    column.validity = Some(handles.next().expect("compact bitmap plane"));
                }
            }
        }
        Ok(DeviceBatch {
            client: self.client.clone(),
            rows: batch.row_count() as u32,
            source: Arc::new(crate::backing::BatchSource::new(backing_bytes, backing)),
            columns,
        })
    }
    /// Submit one program using resident inputs. Does not complete or read back.
    pub fn execute_resident(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<DeviceResult, ExecutionError> {
        self.execute_many_resident(std::slice::from_ref(program), batch, parameters)
    }
    /// Validate all bindings before submitting any program. Parameters are rebound
    /// on every call; snapshots and program identities remain independent.
    pub fn execute_many_resident(
        &self,
        programs: &[KernelProgram],
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<DeviceResult, ExecutionError> {
        // Also reject a foreign empty batch / empty program list.
        if self.client.service_id() != batch.client.service_id() {
            return Err(ExecutionError::ForeignDeviceBatch);
        }
        for program in programs {
            let layout = batch.layout(program);
            batch.validate(&self.client, &layout, parameters)?;
            self.preflight_expression(&layout, u64::from(batch.rows))?;
        }
        self.enforce(self.expression_estimate(
            batch,
            None,
            &programs.iter().collect::<Vec<_>>(),
        )?)?;
        let mut outputs = Vec::with_capacity(programs.len());
        for program in programs {
            outputs.push((
                program.output_type(),
                program.output_nullable(),
                self.submit_resident_expression(program, batch, parameters)?,
            ));
        }
        Ok(DeviceResult {
            client: self.client.clone(),
            counters: self.counters.clone(),
            outputs: Arc::new(outputs),
        })
    }
}

/// Backing bytes of planes each rounded up to `alignment` (a power of two);
/// `None` on overflow or an invalid alignment.
pub(crate) fn grouped_bytes(sizes: impl IntoIterator<Item = u64>, alignment: u64) -> Option<u64> {
    if !alignment.is_power_of_two() {
        return None;
    }
    sizes.into_iter().try_fold(0u64, |total, size| {
        total.checked_add(size.checked_next_multiple_of(alignment)?)
    })
}

pub(crate) fn decode_host_column(
    ty: DataType,
    bytes: OutputBytes,
    rows: usize,
) -> Result<HostColumn, ExecutionError> {
    let validity = match bytes.validity {
        Some(v) => decode_validity(&v)?,
        None => vec![1; rows],
    };
    Ok(match ty {
        DataType::F32 => HostColumn::F32(NullableF32::new(
            bytes
                .values
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_ne_bytes(*v))
                .collect(),
            validity,
        )),
        DataType::I32 => HostColumn::I32(NullableI32::new(
            bytes
                .values
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_ne_bytes(*v))
                .collect(),
            validity,
        )),
        DataType::Bool => {
            HostColumn::Bool(NullableBool::new(decode_validity(&bytes.values)?, validity))
        }
        // Preflight rejects I64 expression outputs before any submission.
        DataType::I64 => {
            return Err(ExecutionError::OutputType {
                expected: DataType::I32,
                actual: DataType::I64,
            });
        }
    })
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
mod tests {
    use super::DeviceResult;
    use crate::{
        Batch, ColumnData, DataType, ExecutionError, Executor, Parameters, Schema, col, prepare,
    };
    use cubecl::Device;
    use std::sync::Arc;
    fn completion(device: Device) {
        let client = device.client();
        let executor = Executor::new(client.clone()).unwrap();
        let schema = Schema::new(&[("x", DataType::F32)], &[]).unwrap();
        let program = prepare(&col("x"), &schema).unwrap();
        let batch = executor
            .upload(
                &Batch::new(2)
                    .with_column("x", ColumnData::F32(&[1.0, 2.0]))
                    .unwrap(),
            )
            .unwrap();
        let mut result: DeviceResult = executor
            .execute_many_resident(
                &[program.clone(), program.clone()],
                &batch,
                &Parameters::new(),
            )
            .unwrap();
        // First prove both real outputs succeeded. Then a separate retained
        // resource fails verification; neither primary output carries its error.
        result.complete().unwrap();
        let marker =
            crate::selection::completion_tests::rejected_handle(&client, executor.settings());
        Arc::get_mut(&mut result.outputs).unwrap()[1]
            .2
            .retained
            .push(marker);
        let before = executor.stats();
        assert!(matches!(result.complete(), Err(ExecutionError::Backend(_))));
        assert!(matches!(
            result.materialize(),
            Err(ExecutionError::Backend(_))
        ));
        assert_eq!(executor.stats().readback_calls, before.readback_calls);
        executor
            .execute_resident(&program, &batch, &Parameters::new())
            .unwrap()
            .materialize()
            .unwrap();
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_multi_output_completion_checks_all_resources() {
        completion(Device::cpu().expect("CPU required"));
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_multi_output_completion_checks_all_resources() {
        completion(Device::metal(Default::default()).expect("native Metal required"));
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "resident_upload_tests.rs"]
mod upload_tests;

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "batched_upload_tests.rs"]
mod batched_upload_tests;

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "compact_input_tests.rs"]
mod compact_input_tests;

#[cfg(test)]
mod tally_tests {
    use super::{ExecutionCounters, Tally};
    use std::sync::{Arc, atomic::Ordering};

    #[test]
    fn tally_counts_only_its_own_thread() {
        let counters = Arc::new(ExecutionCounters::default());
        let outer = Tally::new();
        counters.launches.fetch_add(2, Ordering::Relaxed);
        let other = counters.clone();
        std::thread::spawn(move || {
            let _theirs = Tally::new();
            other.launches.fetch_add(5, Ordering::Relaxed);
        })
        .join()
        .unwrap();
        {
            let inner = Tally::new();
            counters.count_reads.fetch_add(1, Ordering::Relaxed);
            assert_eq!(inner.stats().count_readbacks, 1);
            assert_eq!(inner.stats().kernel_launches, 0);
        }
        // The inner tally restored the outer one on drop.
        counters.launches.fetch_add(1, Ordering::Relaxed);
        assert_eq!(outer.stats().kernel_launches, 3);
        assert_eq!(outer.stats().count_readbacks, 0);
        assert_eq!(counters.snapshot().kernel_launches, 8);
    }
}

#[cfg(test)]
mod scratch_geometry_tests {
    use super::ScratchLayout;
    fn siblings(device: cubecl::Device) {
        let e = crate::Executor::new(device.client()).unwrap();
        let plan = e.scratch_layout(&[4, 8, 12]).unwrap();
        let before = e.stats();
        let handles = plan.allocate(&e);
        assert_eq!(e.stats().allocation_calls - before.allocation_calls, 1);
        assert_eq!(
            e.stats().allocation_bytes - before.allocation_bytes,
            plan.bytes
        );
        let id = handles[0].memory.clone().binding().id().value;
        assert!(
            handles
                .iter()
                .all(|h| h.memory.clone().binding().id().value == id && h.size() == plan.bytes)
        );
        crate::group_kernel::GroupInitKernel::new(
            vec![vec![7], vec![11], vec![19]],
            e.client.clone(),
            e.settings(),
            e.define_count.clone(),
        )
        .launch(&[
            (handles[0].clone(), 1),
            (handles[1].clone(), 2),
            (handles[2].clone(), 3),
        ]);
        let last = handles[2].clone();
        drop(handles);
        let bytes = e.counters.read(&e.client, last, 12).unwrap();
        assert_eq!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_ne_bytes(*w))
                .collect::<Vec<_>>(),
            [19, 19, 19]
        );
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_last_sibling_keeps_backing_through_completion() {
        siblings(cubecl::Device::cpu().unwrap());
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_last_sibling_keeps_backing_through_completion() {
        siblings(cubecl::Device::metal(Default::default()).unwrap());
    }
    #[test]
    fn padding_and_fallback_are_planned_without_allocating() {
        let p = ScratchLayout::new(&[4, 17, 0], Some(16), 64).unwrap();
        assert_eq!(p.bytes, 48);
        assert_eq!(p.alignment, Some(16));
        // Crossing the page bound falls back; standalone planes retain their
        // full element address range, not the grouped U32 byte-index bound.
        let p = ScratchLayout::new(&[4, 17], Some(16), 47).unwrap();
        assert_eq!(p.bytes, 21);
        assert_eq!(p.alignment, None);
        let p = ScratchLayout::new(&[u32::MAX as usize + 1, 4], Some(16), u64::MAX).unwrap();
        assert_eq!(p.bytes, u64::from(u32::MAX) + 5);
        assert_eq!(p.alignment, None);
        assert_eq!(ScratchLayout::new(&[4, 17], Some(3), 64).unwrap().bytes, 21);
        assert_eq!(ScratchLayout::new(&[4], Some(16), 64).unwrap().bytes, 4);
        assert_eq!(ScratchLayout::new(&[], Some(16), 64).unwrap().bytes, 0);
        assert!(ScratchLayout::new(&[usize::MAX, 1], None, u64::MAX).is_err());
    }
}
