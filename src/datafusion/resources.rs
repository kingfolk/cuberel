//! Shared logical reservations. No waits while retaining unadmitted host batches.
use ::datafusion::{
    arrow::array::ArrayData,
    common::{
        DataFusionError, Result,
        tree_node::{TreeNode, TreeNodeRecursion},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_plan::ExecutionPlan,
};
use arrow_array::{RecordBatch, RecordBatchOptions, make_array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    error::Error,
    fmt,
    ptr::NonNull,
    sync::{Arc, Mutex},
};
use tokio::sync::Semaphore;

/// Logical adapter limits, excluding upstream caches and backend/driver caches.
/// Admission fails rather than waiting for bytes held by a downstream consumer.
/// Buffers of memory sources in a placed plan are upstream data the plan
/// already holds: retaining them costs no host bytes ([`BorrowedSources`]).
#[derive(Clone, Copy, Debug)]
pub struct SharedLimits {
    pub max_device_bytes: u64,
    pub max_host_bytes: u64,
    pub max_requests: u64,
    pub max_streams: u64,
    /// Device requests that run at once (at least 1), each on its own device
    /// stream; see [`SharedResources`].
    pub max_device_requests: u64,
    /// Input batches streams may hold while gathering a request ahead of the
    /// one in flight, on top of `max_host_bytes`. Reaching it never fails a
    /// stream: it stops gathering until its request in flight completes. 0
    /// gathers nothing ahead.
    pub max_readahead_bytes: u64,
}
impl Default for SharedLimits {
    /// 72 request slots: for each of four concurrent streams, one largest
    /// Windowed completion (16 requests) plus the base window (2) a growing
    /// window keeps free for another stream. Under the fair reserve, four
    /// streams can then each grow to a full window while a newcomer's base
    /// window still fits. Slots are logical; byte limits bound memory.
    fn default() -> Self {
        Self {
            max_device_bytes: 256 * 1024 * 1024,
            max_host_bytes: 512 * 1024 * 1024,
            max_requests: (DEFAULT_FULL_WINDOWS
                * (super::completion_mode::MAX_WINDOW_REQUESTS
                    + super::completion_mode::DEFAULT_WINDOW_REQUESTS))
                as u64,
            max_streams: 64,
            max_device_requests: DEFAULT_DEVICE_REQUESTS,
            max_readahead_bytes: DEFAULT_READAHEAD_BYTES,
        }
    }
}
/// Default [`SharedLimits::max_device_requests`].
const DEFAULT_DEVICE_REQUESTS: u64 = 4;
/// Default [`SharedLimits::max_readahead_bytes`]: eight streams' requests of
/// 2^18 rows at 32 bytes a row.
const DEFAULT_READAHEAD_BYTES: u64 = 64 * 1024 * 1024;
/// Concurrent streams the default request slots let grow to a full window.
const DEFAULT_FULL_WINDOWS: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SharedResourceError {
    Exhausted {
        resource: &'static str,
        required: u64,
        limit: u64,
    },
    EstimateOverflow,
    Poisoned,
}
impl fmt::Display for SharedResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted {
                resource,
                required,
                limit,
            } => write!(f, "shared {resource} needs {required}, limit is {limit}"),
            Self::EstimateOverflow => write!(f, "shared resource estimate overflow"),
            Self::Poisoned => write!(
                f,
                "shared resource group is poisoned after failed backend drain"
            ),
        }
    }
}
impl Error for SharedResourceError {}
fn error(e: SharedResourceError) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| error(SharedResourceError::EstimateOverflow))
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| error(SharedResourceError::EstimateOverflow))
}
fn check(resource: &'static str, required: u64, limit: u64) -> Result<()> {
    if required > limit {
        Err(error(SharedResourceError::Exhausted {
            resource,
            required,
            limit,
        }))
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceSnapshot {
    pub active_streams: u64,
    pub active_requests: u64,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub peak_device_bytes: u64,
    pub peak_host_bytes: u64,
    pub peak_requests: u64,
    /// Input gathered ahead of requests in flight; not part of `host_bytes`.
    pub readahead_bytes: u64,
    pub peak_readahead_bytes: u64,
    pub completed_requests: u64,
    pub canceled_streams: u64,
    pub failed_streams: u64,
    pub rejected_reservations: u64,
    pub poisoned: bool,
}
#[derive(Default)]
struct State {
    snapshot: ResourceSnapshot,
    scratch: u64,
    /// Retained output buffers by base address: (bytes, owners).
    buffers: BTreeMap<usize, (u64, u64)>,
    /// The sum of `buffers`' bytes, kept so [`Self::host`] does not walk
    /// every live buffer (O(n²) over a join's output batches, G8).
    held: u64,
    /// Base addresses of memory-source buffers that placed plans hold, by
    /// registration count; see [`BorrowedSources`].
    borrowed: HashMap<usize, u64>,
}
impl State {
    fn host(&self) -> u64 {
        self.scratch + self.held
    }
    /// Drop the buffers a placed plan's memory sources hold: the plan keeps
    /// them alive whether or not the adapter retains them.
    fn charged(&self, buffers: &mut BTreeMap<usize, u64>) {
        if !self.borrowed.is_empty() {
            buffers.retain(|id, _| !self.borrowed.contains_key(id));
        }
    }
    fn update(&mut self) {
        self.snapshot.host_bytes = self.host();
        self.snapshot.peak_host_bytes = self.snapshot.peak_host_bytes.max(self.snapshot.host_bytes);
        self.snapshot.peak_device_bytes = self
            .snapshot
            .peak_device_bytes
            .max(self.snapshot.device_bytes);
        self.snapshot.peak_requests = self
            .snapshot
            .peak_requests
            .max(self.snapshot.active_requests);
    }
    fn extra(&self, buffers: &BTreeMap<usize, u64>) -> Result<u64> {
        buffers.iter().try_fold(0, |sum, (id, bytes)| {
            add(
                sum,
                bytes.saturating_sub(self.buffers.get(id).map_or(0, |e| e.0)),
            )
        })
    }
    fn retain(&mut self, buffers: &BTreeMap<usize, u64>) {
        for (id, bytes) in buffers {
            let entry = self.buffers.entry(*id).or_default();
            self.held += bytes.saturating_sub(entry.0);
            entry.0 = entry.0.max(*bytes);
            entry.1 += 1;
        }
    }
    fn release(&mut self, ids: &[usize]) {
        for id in ids {
            let entry = self.buffers.get_mut(id).expect("live reservation");
            entry.1 -= 1;
            if entry.1 == 0 {
                self.held -= entry.0;
                self.buffers.remove(id);
            }
        }
    }
}
struct Inner {
    limits: SharedLimits,
    state: Mutex<State>,
    /// FIFO admission of device requests: `max_device_requests` permits.
    gate: Arc<Semaphore>,
    /// One device stream per permit.
    lanes: Arc<Lanes>,
}
/// Stream ids of the lanes; far from CubeCL's per-thread ids, which count
/// from 0.
const LANE_BASE: u64 = 1 << 40;
/// The device streams a resource group's requests run on, one per gate
/// permit (G8). A request holding a permit takes a free lane and runs its
/// device work there, so the group uses `max_device_requests` streams
/// whichever blocking threads run it: their memory pools stay warm, and work
/// of consecutive requests stays on one stream instead of crossing streams
/// with every change of thread.
pub(crate) struct Lanes(Mutex<Vec<u64>>);
impl Lanes {
    /// A free lane. Call only while holding a gate permit: there are as
    /// many lanes as permits.
    pub(crate) fn take(self: &Arc<Self>) -> Lane {
        let id = self
            .0
            .lock()
            .unwrap()
            .pop()
            .expect("a free lane for every gate permit");
        Lane {
            lanes: self.clone(),
            id,
        }
    }
}
/// A lane taken for one request; returned to its group when dropped, which
/// must happen before the request's gate permit is released.
pub(crate) struct Lane {
    lanes: Arc<Lanes>,
    id: u64,
}
impl Lane {
    /// Run `f` with this lane's stream as the current device stream.
    pub(crate) fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        cubecl_environment::stream::StreamId { value: self.id }.executes(f)
    }
}
impl Drop for Lane {
    fn drop(&mut self) {
        self.lanes.0.lock().unwrap().push(self.id);
    }
}
/// Clone this controller to share bytes/admission across separately registered
/// adapters. Options clones always share it. Independently created groups do not.
#[derive(Clone)]
pub struct SharedResources(Arc<Inner>);
impl fmt::Debug for SharedResources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedResources")
            .field("limits", &self.limits())
            .field("snapshot", &self.snapshot())
            .finish()
    }
}
impl Default for SharedResources {
    fn default() -> Self {
        Self::new(SharedLimits::default())
    }
}
impl SharedResources {
    pub fn new(limits: SharedLimits) -> Self {
        Self(Arc::new(Inner {
            limits,
            state: Mutex::new(State::default()),
            gate: Arc::new(Semaphore::new(limits.max_device_requests.max(1) as usize)),
            lanes: Arc::new(Lanes(Mutex::new(
                (0..limits.max_device_requests.max(1))
                    .rev()
                    .map(|k| LANE_BASE + k)
                    .collect(),
            ))),
        }))
    }
    pub fn limits(&self) -> SharedLimits {
        self.0.limits
    }
    pub fn snapshot(&self) -> ResourceSnapshot {
        self.0.state.lock().unwrap().snapshot
    }
    pub(crate) fn gate(&self) -> Arc<Semaphore> {
        self.0.gate.clone()
    }
    pub(crate) fn lanes(&self) -> Arc<Lanes> {
        self.0.lanes.clone()
    }
    pub(crate) fn poison(&self) {
        self.0.state.lock().unwrap().snapshot.poisoned = true;
    }
    pub(crate) fn ensure_healthy(&self) -> Result<()> {
        if self.snapshot().poisoned {
            Err(error(SharedResourceError::Poisoned))
        } else {
            Ok(())
        }
    }
    /// Unreserved room under the shared limits right now.
    pub(crate) fn headroom(&self) -> Headroom {
        let state = self.0.state.lock().unwrap();
        let limits = self.0.limits;
        Headroom {
            host_bytes: limits
                .max_host_bytes
                .saturating_sub(state.snapshot.host_bytes),
            device_bytes: limits
                .max_device_bytes
                .saturating_sub(state.snapshot.device_bytes),
            requests: limits
                .max_requests
                .saturating_sub(state.snapshot.active_requests),
            streams: state.snapshot.active_streams,
        }
    }
    /// Returns the host bytes this reservation added: newly retained buffer
    /// bytes plus scratch.
    /// Removes from `buffers` those that cost nothing (see [`State::charged`]),
    /// so the caller releases exactly the buffers retained.
    fn reserve(
        &self,
        buffers: &mut BTreeMap<usize, u64>,
        scratch: u64,
        stream: bool,
    ) -> Result<u64> {
        let mut state = self.0.state.lock().unwrap();
        state.charged(buffers);
        let buffers = &*buffers;
        let result = (|| {
            if state.snapshot.poisoned {
                return Err(error(SharedResourceError::Poisoned));
            }
            if stream {
                check(
                    "streams",
                    add(state.snapshot.active_streams, 1)?,
                    self.0.limits.max_streams,
                )?;
            } else {
                check(
                    "requests",
                    add(state.snapshot.active_requests, 1)?,
                    self.0.limits.max_requests,
                )?;
            }
            check(
                "host_bytes",
                add(add(state.host(), state.extra(buffers)?)?, scratch)?,
                self.0.limits.max_host_bytes,
            )
        })();
        if let Err(e) = result {
            state.snapshot.rejected_reservations += 1;
            return Err(e);
        }
        let added = add(state.extra(buffers)?, scratch)?;
        state.retain(buffers);
        state.scratch += scratch;
        if stream {
            state.snapshot.active_streams += 1;
        } else {
            state.snapshot.active_requests += 1;
        }
        state.update();
        Ok(added)
    }
    pub(crate) fn stream(&self, outputs: usize) -> Result<StreamLease> {
        let scratch = add(4096, mul(outputs as u64, 128)?)?;
        self.reserve(&mut BTreeMap::new(), scratch, true)?;
        Ok(StreamLease {
            resources: self.clone(),
            scratch,
            device: 0,
            finished: false,
            failed: false,
        })
    }
    pub(crate) fn request(&self, batch: &RecordBatch, scratch: u64) -> Result<RequestLease> {
        self.request_with_sources(batch, &[], scratch)
    }
    /// Charge the device input and any source arrays retained for a later
    /// gather together. Slices sharing an allocation count only once.
    pub(crate) fn request_with_sources(
        &self,
        batch: &RecordBatch,
        sources: &[RecordBatch],
        scratch: u64,
    ) -> Result<RequestLease> {
        let mut buffers = batch_buffers(batch);
        for source in sources {
            add_buffers(&mut buffers, source);
        }
        self.request_buffers(buffers, scratch)
    }
    /// A resident request holds no Arrow input. Reserve its slot and all
    /// workspace as usual; device bytes are admitted at staging.
    pub(crate) fn resident_request(&self, scratch: u64) -> Result<RequestLease> {
        self.request_buffers(BTreeMap::new(), scratch)
    }
    fn request_buffers(
        &self,
        mut buffers: BTreeMap<usize, u64>,
        scratch: u64,
    ) -> Result<RequestLease> {
        let host = self.reserve(&mut buffers, scratch, false)?;
        Ok(RequestLease {
            resources: self.clone(),
            host,
            scratch,
            ids: buffers.keys().copied().collect(),
            device: 0,
            completed: false,
        })
    }
    fn output(&self, batch: RecordBatch, scratch: &mut u64) -> Result<RecordBatch> {
        let mut buffers = batch_buffers(&batch);
        {
            let mut state = self.0.state.lock().unwrap();
            state.charged(&mut buffers);
            let extra = state.extra(&buffers)?;
            // Convert existing workspace credit atomically into output ownership.
            if let Err(e) = check("output_estimate", extra, *scratch) {
                state.snapshot.rejected_reservations += 1;
                return Err(e);
            }
            *scratch -= extra;
            state.scratch -= extra;
            state.retain(&buffers);
            state.update();
        }
        self.wrap(batch, &buffers)
    }
    /// Admit `batch` as output with no prior workspace credit: reserve
    /// exactly the bytes of its buffers that are not already owned, so
    /// slices of one batch and views sharing data buffers count once.
    fn own(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let mut buffers = batch_buffers(&batch);
        {
            let mut state = self.0.state.lock().unwrap();
            state.charged(&mut buffers);
            let extra = state.extra(&buffers)?;
            if let Err(e) = check(
                "host_bytes",
                add(state.host(), extra)?,
                self.0.limits.max_host_bytes,
            ) {
                state.snapshot.rejected_reservations += 1;
                return Err(e);
            }
            state.retain(&buffers);
            state.update();
        }
        self.wrap(batch, &buffers)
    }
    fn wrap(&self, batch: RecordBatch, buffers: &BTreeMap<usize, u64>) -> Result<RecordBatch> {
        let lease = Arc::new(OutputLease {
            resources: self.clone(),
            ids: buffers.keys().copied().collect(),
        });
        let arrays = batch
            .columns()
            .iter()
            .map(|a| wrap_data(a.to_data(), &lease).map(make_array))
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new_with_options(
            batch.schema(),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }
}
impl SharedResources {
    /// Register the buffers of every memory source under `plan` as borrowed
    /// until the returned guard drops. Call from a placed node that holds
    /// `plan`: the node then keeps those buffers alive for as long as the
    /// guard, so no other allocation can reuse their addresses meanwhile.
    pub(crate) fn borrow_sources(&self, plan: &Arc<dyn ExecutionPlan>) -> BorrowedSources {
        let mut ids = Vec::new();
        let _ = plan.apply(|node| {
            if let Some(memory) = node
                .downcast_ref::<DataSourceExec>()
                .and_then(|p| p.data_source().downcast_ref::<MemorySourceConfig>())
            {
                let mut buffers = BTreeMap::new();
                for batch in memory.partitions().iter().flatten() {
                    add_buffers(&mut buffers, batch);
                }
                ids.extend(buffers.into_keys());
            }
            Ok(TreeNodeRecursion::Continue)
        });
        ids.sort_unstable();
        ids.dedup();
        let mut state = self.0.state.lock().unwrap();
        for id in &ids {
            *state.borrowed.entry(*id).or_default() += 1;
        }
        BorrowedSources {
            resources: self.clone(),
            ids,
        }
    }
}
/// Memory-source buffers a placed node holds; see
/// [`SharedResources::borrow_sources`]. Buffers retained before it was
/// registered stay charged until released.
pub(crate) struct BorrowedSources {
    resources: SharedResources,
    ids: Vec<usize>,
}
impl fmt::Debug for BorrowedSources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BorrowedSources({} buffers)", self.ids.len())
    }
}
impl Drop for BorrowedSources {
    fn drop(&mut self) {
        let mut state = self.resources.0.state.lock().unwrap();
        for id in &self.ids {
            let count = state.borrowed.get_mut(id).expect("borrowed buffer");
            *count -= 1;
            if *count == 0 {
                state.borrowed.remove(id);
            }
        }
    }
}
/// Conservative adapter-owned working planes: bitmap expansion, upload copies,
/// readback/packing plus small metadata. This is not a physical driver peak.
pub(crate) fn workspace(rows: usize, inputs: usize, outputs: usize) -> Result<u64> {
    add(
        add(4096, mul(add(inputs as u64, outputs as u64)?, 1024)?)?,
        add(
            mul(mul(rows as u64, inputs as u64)?, 32)?,
            mul(mul(rows as u64, outputs as u64)?, 32)?,
        )?,
    )
}
/// Adapter-owned host working planes of one global aggregate request. Each
/// uploaded input column allocates at most three row-sized planes: a dense
/// validity expansion (Dense mode), its dense U32 flag copy (or a Compact
/// bitmap), and a value copy when the Arrow buffer cannot be shared, each
/// 4 B/row. Each plane is rounded up to 16 bytes; that rounding, plan metadata
/// and the 4-byte scalar readback words are covered by the per-column and
/// per-output constants. Unlike projections, outputs are never row-sized.
pub(crate) fn aggregate_workspace(rows: usize, inputs: usize, outputs: usize) -> Result<u64> {
    add(
        add(4096, mul(add(inputs as u64, outputs as u64)?, 1024)?)?,
        mul(mul(rows as u64, inputs as u64)?, AGGREGATE_INPUT_ROW_BYTES)?,
    )
}
/// Upper bound of host bytes per row per aggregate input; see [`aggregate_workspace`].
pub(crate) const AGGREGATE_INPUT_ROW_BYTES: u64 = 12;
pub(crate) struct StreamLease {
    resources: SharedResources,
    scratch: u64,
    /// Device bytes held for the whole stream (a grouped aggregate's table).
    device: u64,
    finished: bool,
    failed: bool,
}
impl StreamLease {
    pub(crate) fn device_bytes(&self) -> u64 {
        self.device
    }
    /// Hold `bytes` more device memory until the stream ends.
    pub(crate) fn device(&mut self, bytes: u64) -> Result<()> {
        let mut state = self.resources.0.state.lock().unwrap();
        let required = add(state.snapshot.device_bytes, bytes)?;
        if let Err(e) = check(
            "device_bytes",
            required,
            self.resources.0.limits.max_device_bytes,
        ) {
            state.snapshot.rejected_reservations += 1;
            return Err(e);
        }
        state.snapshot.device_bytes = required;
        self.device = add(self.device, bytes)?;
        state.update();
        Ok(())
    }
    /// Reserve `bytes` more host workspace (later converted into output
    /// ownership by [`output`](Self::output)).
    #[cfg(test)]
    pub(crate) fn workspace(&mut self, bytes: u64) -> Result<()> {
        let mut state = self.resources.0.state.lock().unwrap();
        if let Err(e) = check(
            "host_bytes",
            add(state.host(), bytes)?,
            self.resources.0.limits.max_host_bytes,
        ) {
            state.snapshot.rejected_reservations += 1;
            return Err(e);
        }
        state.scratch += bytes;
        self.scratch = add(self.scratch, bytes)?;
        state.update();
        Ok(())
    }
    pub(crate) fn finish(&mut self, failed: bool) {
        self.finished = true;
        self.failed = failed;
    }
    pub(crate) fn output(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        self.resources.output(batch, &mut self.scratch)
    }
    /// Own an output batch built outside any workspace estimate (host
    /// gathers and slices); see [`SharedResources::own`].
    pub(crate) fn own(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        self.resources.own(batch)
    }
}
impl Drop for StreamLease {
    fn drop(&mut self) {
        let mut state = self.resources.0.state.lock().unwrap();
        state.scratch -= self.scratch;
        state.snapshot.device_bytes -= self.device;
        state.snapshot.active_streams -= 1;
        if !self.finished {
            state.snapshot.canceled_streams += 1;
        }
        if self.failed {
            state.snapshot.failed_streams += 1;
        }
        state.update();
    }
}
/// Input batches a stream gathered ahead of its request in flight, charged to
/// [`SharedLimits::max_readahead_bytes`] alone: admission fails rather than
/// waits, so optional work must not take room a required reservation needs.
pub(crate) struct ReadaheadHold {
    resources: SharedResources,
    /// Buffers charged, each once however many batches share it.
    ids: HashSet<usize>,
    bytes: u64,
}
impl ReadaheadHold {
    pub(crate) fn new(resources: &SharedResources) -> Self {
        Self {
            resources: resources.clone(),
            ids: HashSet::new(),
            bytes: 0,
        }
    }
    /// Charge `batch`, gathered while a request was in flight; false, charging
    /// nothing, when the limit has no room for it. Buffers the group already
    /// counts (a device child's output) or a plan holds cost nothing.
    pub(crate) fn grow(&mut self, batch: &RecordBatch) -> bool {
        let mut buffers = batch_buffers(batch);
        let limit = self.resources.0.limits.max_readahead_bytes;
        let mut state = self.resources.0.state.lock().unwrap();
        state.charged(&mut buffers);
        buffers.retain(|id, _| !state.buffers.contains_key(id) && !self.ids.contains(id));
        let added = buffers
            .values()
            .fold(0_u64, |sum, b| sum.saturating_add(*b));
        let total = state.snapshot.readahead_bytes.saturating_add(added);
        if limit == 0 || total > limit {
            return false;
        }
        state.snapshot.readahead_bytes = total;
        state.snapshot.peak_readahead_bytes = state.snapshot.peak_readahead_bytes.max(total);
        self.bytes += added;
        self.ids.extend(buffers.into_keys());
        true
    }
    /// Release everything: the batches became a request, or were dropped.
    pub(crate) fn clear(&mut self) {
        if self.bytes != 0 {
            let mut state = self.resources.0.state.lock().unwrap();
            state.snapshot.readahead_bytes -= self.bytes;
            self.bytes = 0;
        }
        self.ids.clear();
    }
}
impl Drop for ReadaheadHold {
    fn drop(&mut self) {
        self.clear();
    }
}
/// Device bytes held until dropped that only grow on demand: a grouped
/// aggregate's table, reserved at its initial size and before each grow
/// (G2), so concurrent aggregates hold what they use rather than their cap.
pub(crate) struct DeviceHold {
    resources: SharedResources,
    bytes: u64,
}
impl DeviceHold {
    pub(crate) fn new(resources: &SharedResources) -> Self {
        Self {
            resources: resources.clone(),
            bytes: 0,
        }
    }
    /// An empty hold on the same shared resources.
    pub(crate) fn sibling(&self) -> Self {
        Self::new(&self.resources)
    }
    /// The bytes held.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Hold at least `bytes` in all; fails, holding what it held, when the
    /// shared limit would be exceeded.
    pub(crate) fn reserve(&mut self, bytes: u64) -> Result<()> {
        if bytes <= self.bytes {
            return Ok(());
        }
        let mut state = self.resources.0.state.lock().unwrap();
        let required = add(state.snapshot.device_bytes, bytes - self.bytes)?;
        if let Err(e) = check(
            "device_bytes",
            required,
            self.resources.0.limits.max_device_bytes,
        ) {
            state.snapshot.rejected_reservations += 1;
            return Err(e);
        }
        state.snapshot.device_bytes = required;
        self.bytes = bytes;
        state.update();
        Ok(())
    }
}
impl Drop for DeviceHold {
    fn drop(&mut self) {
        let mut state = self.resources.0.state.lock().unwrap();
        state.snapshot.device_bytes -= self.bytes;
        state.update();
    }
}
/// Unreserved shared capacity; see [`SharedResources::headroom`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Headroom {
    pub(crate) host_bytes: u64,
    pub(crate) device_bytes: u64,
    pub(crate) requests: u64,
    /// Streams holding a stream lease, including the caller's own.
    pub(crate) streams: u64,
}
pub(crate) struct RequestLease {
    resources: SharedResources,
    /// Host bytes this request added at admission.
    host: u64,
    scratch: u64,
    ids: Vec<usize>,
    device: u64,
    completed: bool,
}
impl RequestLease {
    pub(crate) fn host_bytes(&self) -> u64 {
        self.host
    }
    pub(crate) fn device(&mut self, bytes: u64) -> Result<()> {
        let mut state = self.resources.0.state.lock().unwrap();
        let required = add(state.snapshot.device_bytes - self.device, bytes)?;
        if let Err(e) = check(
            "device_bytes",
            required,
            self.resources.0.limits.max_device_bytes,
        ) {
            state.snapshot.rejected_reservations += 1;
            return Err(e);
        }
        state.snapshot.device_bytes = required;
        self.device = bytes;
        state.update();
        Ok(())
    }
    pub(crate) fn output(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        self.resources.output(batch, &mut self.scratch)
    }
    /// Own an output batch outside the workspace estimate; see
    /// [`SharedResources::own`].
    pub(crate) fn own(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        self.resources.own(batch)
    }
    pub(crate) fn complete(&mut self) {
        self.completed = true;
    }
}
impl Drop for RequestLease {
    fn drop(&mut self) {
        let mut state = self.resources.0.state.lock().unwrap();
        state.scratch -= self.scratch;
        state.release(&self.ids);
        state.snapshot.device_bytes -= self.device;
        state.snapshot.active_requests -= 1;
        if self.completed {
            state.snapshot.completed_requests += 1;
        }
        state.update();
    }
}
struct OutputLease {
    resources: SharedResources,
    ids: Vec<usize>,
}
impl Drop for OutputLease {
    fn drop(&mut self) {
        let mut state = self.resources.0.state.lock().unwrap();
        state.release(&self.ids);
        state.update();
    }
}

pub(crate) fn batch_buffers(batch: &RecordBatch) -> BTreeMap<usize, u64> {
    let mut buffers = BTreeMap::new();
    add_buffers(&mut buffers, batch);
    buffers
}

fn add_buffers(buffers: &mut BTreeMap<usize, u64>, batch: &RecordBatch) {
    let mut pending = batch
        .columns()
        .iter()
        .map(|a| a.to_data())
        .collect::<Vec<_>>();
    while let Some(data) = pending.pop() {
        for b in data
            .buffers()
            .iter()
            .chain(data.nulls().map(|n| n.inner().inner()))
        {
            let bytes = b.capacity().max(b.len() + b.ptr_offset()) as u64;
            if bytes != 0 {
                let entry = buffers
                    .entry(b.data_ptr().as_ptr() as usize)
                    .or_insert(0_u64);
                *entry = (*entry).max(bytes);
            }
        }
        pending.extend(data.child_data().iter().cloned());
    }
}
// The owner pins both original allocation and reservation. Rebuilding ArrayData
// preserves concrete Arrow array types, offsets and validity without copies.
struct BufferOwner {
    _buffer: Buffer,
    _lease: Arc<OutputLease>,
}
fn wrap_buffer(buffer: Buffer, lease: &Arc<OutputLease>) -> Buffer {
    let ptr: NonNull<u8> = buffer.data_ptr();
    let len = buffer.len();
    let offset = buffer.ptr_offset();
    let owner = Arc::new(BufferOwner {
        _buffer: buffer,
        _lease: lease.clone(),
    });
    // SAFETY: the owner retains the immutable original Buffer for the entire
    // custom allocation lifetime. The original Bytes contains the initialized
    // prefix through offset+len; preserving its base also preserves dedup IDs.
    unsafe { Buffer::from_custom_allocation(ptr, offset + len, owner) }
        .slice_with_length(offset, len)
}
fn wrap_data(data: ArrayData, lease: &Arc<OutputLease>) -> Result<ArrayData> {
    let buffers = data
        .buffers()
        .iter()
        .map(|b| wrap_buffer(b.clone(), lease))
        .collect();
    let nulls = data.nulls().map(|n| {
        NullBuffer::new(BooleanBuffer::new(
            wrap_buffer(n.inner().inner().clone(), lease),
            n.offset(),
            n.len(),
        ))
    });
    let children = data
        .child_data()
        .iter()
        .cloned()
        .map(|d| wrap_data(d, lease))
        .collect::<Result<Vec<_>>>()?;
    let builder = data
        .into_builder()
        .buffers(buffers)
        .nulls(nulls)
        .child_data(children);
    // SAFETY: `data` was valid ArrayData and the rebuilt one differs only in
    // the owner of each buffer: the same bytes at the same addresses, lengths
    // and offsets. Validating again (`build`) re-checks every offset and
    // every UTF-8 view, which made owning a join's gathered output cost
    // ~100 µs per 8192-row batch (G8).
    Ok(unsafe { builder.build_unchecked() })
}

#[cfg(test)]
mod tests {
    use super::{SharedLimits, SharedResources, aggregate_workspace, batch_buffers, workspace};
    use arrow_array::{Array, Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;
    fn batch() -> RecordBatch {
        let a = Arc::new(Int32Array::from(vec![Some(8), None, Some(30), Some(40)]));
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("x", DataType::Int32, true),
                Field::new("y", DataType::Int32, true),
            ])),
            vec![a.clone(), a],
        )
        .unwrap()
        .slice(1, 3)
    }
    /// A placed plan's memory sources cost no host bytes while it holds them:
    /// requests and outputs reusing their buffers charge only scratch.
    #[test]
    fn borrowed_memory_sources_cost_nothing_while_registered() {
        use ::datafusion::{datasource::memory::MemorySourceConfig, physical_plan::ExecutionPlan};
        let b = batch();
        let plan: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[vec![b.clone()]], b.schema(), None).unwrap();
        let resources = SharedResources::default();
        let source_bytes: u64 = batch_buffers(&b).values().sum();
        assert!(source_bytes > 0);
        assert_eq!(
            resources.request(&b, 4096).unwrap().host_bytes(),
            4096 + source_bytes
        );
        let borrowed = resources.borrow_sources(&plan);
        let again = resources.borrow_sources(&plan);
        {
            let request = resources.request(&b, 4096).unwrap();
            assert_eq!(request.host_bytes(), 4096);
            let mut stream = resources.stream(1).unwrap();
            let stream_scratch = resources.snapshot().host_bytes - 4096;
            let owned = stream.own(b.slice(0, 1)).unwrap();
            assert_eq!(resources.snapshot().host_bytes, 4096 + stream_scratch);
            drop(owned);
        }
        // Counted per registration: one guard left still exempts them.
        drop(borrowed);
        assert_eq!(resources.request(&b, 0).unwrap().host_bytes(), 0);
        drop(again);
        assert_eq!(resources.request(&b, 0).unwrap().host_bytes(), source_bytes);
        assert_eq!(resources.snapshot().host_bytes, 0);
    }
    #[test]
    fn dedup_and_arrow_output_ownership_survive_slices_and_clones() {
        let resources = SharedResources::default();
        let b = batch();
        let bytes = batch_buffers(&b).values().sum::<u64>();
        let mut first = resources.request(&b, 4096).unwrap();
        let second = resources.request(&b, 0).unwrap();
        assert_eq!(resources.snapshot().host_bytes, bytes + 4096);
        let result = first.output(b.clone()).unwrap();
        let nested = resources.request(&result, 0).unwrap();
        assert_eq!(
            resources.snapshot().host_bytes,
            bytes + 4096,
            "rebound sliced outputs retain allocation identity"
        );
        drop(nested);
        let slice = result.column(0).slice(1, 2);
        assert_eq!(
            slice
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            [Some(30), Some(40)]
        );
        assert!(result.column(0).is_null(0));
        drop(result);
        drop(first);
        drop(second);
        drop(b);
        assert_eq!(resources.snapshot().host_bytes, bytes);
        drop(slice);
        assert_eq!(resources.snapshot().host_bytes, 0);
        assert_eq!(resources.snapshot().active_requests, 0);
    }
    #[test]
    fn device_holds_grow_on_demand_and_release() {
        let resources = SharedResources::new(SharedLimits {
            max_device_bytes: 1000,
            ..SharedLimits::default()
        });
        let mut a = super::DeviceHold::new(&resources);
        let mut b = super::DeviceHold::new(&resources);
        a.reserve(300).unwrap();
        a.reserve(200).unwrap(); // never shrinks
        b.reserve(600).unwrap();
        assert_eq!(resources.snapshot().device_bytes, 900);
        // Over the limit: refused, keeping what it held.
        assert!(a.reserve(500).is_err());
        assert_eq!(resources.snapshot().device_bytes, 900);
        drop(b);
        a.reserve(1000).unwrap();
        assert_eq!(resources.snapshot().device_bytes, 1000);
        drop(a);
        assert_eq!(resources.snapshot().device_bytes, 0);
    }
    #[test]
    fn retained_gather_sources_are_charged_once_and_released() {
        let input = batch();
        let payload = batch();
        let sources = [payload.slice(0, 2), payload.slice(2, 1), input.slice(0, 1)];
        let bytes = batch_buffers(&input).values().sum::<u64>()
            + batch_buffers(&payload).values().sum::<u64>();
        let resources = SharedResources::new(SharedLimits {
            max_host_bytes: bytes,
            ..SharedLimits::default()
        });
        assert!(resources.request_with_sources(&input, &sources, 1).is_err());
        assert_eq!(resources.snapshot().host_bytes, 0);
        assert_eq!(resources.snapshot().active_requests, 0);
        let lease = resources.request_with_sources(&input, &sources, 0).unwrap();
        assert_eq!(resources.snapshot().host_bytes, bytes);
        drop(lease);
        assert_eq!(resources.snapshot().host_bytes, 0);
        assert_eq!(resources.snapshot().active_requests, 0);
    }

    #[test]
    fn owned_slices_count_their_buffers_once() {
        let resources = SharedResources::default();
        let whole = batch();
        let bytes = batch_buffers(&whole).values().sum::<u64>();
        let mut stream = resources.stream(1).unwrap();
        let base = resources.snapshot().host_bytes;
        let parts: Vec<_> = (0..3)
            .map(|i| stream.own(whole.slice(i, 1)).unwrap())
            .collect();
        assert_eq!(resources.snapshot().host_bytes, base + bytes);
        drop(parts);
        assert_eq!(resources.snapshot().host_bytes, base);
        drop(stream);
        assert_eq!(resources.snapshot().host_bytes, 0);
        let tight = SharedResources::new(SharedLimits {
            max_host_bytes: base + bytes - 1,
            ..SharedLimits::default()
        });
        let mut stream = tight.stream(1).unwrap();
        assert!(stream.own(whole).is_err());
        assert_eq!(tight.snapshot().host_bytes, base);
    }
    #[test]
    fn failed_reservations_are_atomic_and_do_not_release_other_requests() {
        let resources = SharedResources::new(SharedLimits {
            max_device_bytes: 100,
            max_host_bytes: 8192,
            max_requests: 2,
            max_streams: 1,
            ..SharedLimits::default()
        });
        let b = batch();
        let mut first = resources.request(&b, 0).unwrap();
        first.device(80).unwrap();
        let mut second = resources.request(&b, 0).unwrap();
        assert!(second.device(30).is_err());
        assert_eq!(resources.snapshot().device_bytes, 80);
        assert!(resources.request(&b, 0).is_err());
        assert!(resources.request(&b, 9000).is_err());
        drop(first);
        assert_eq!(resources.snapshot().active_requests, 1);
        second.device(100).unwrap();
        drop(second);
        assert_eq!(resources.snapshot().device_bytes, 0);
        assert_eq!(resources.snapshot().host_bytes, 0);
        let stream = resources.stream(1).unwrap();
        assert!(resources.stream(1).is_err());
        drop(stream);
        assert_eq!(resources.snapshot().active_streams, 0);
        assert!(workspace(usize::MAX, usize::MAX, 32).is_err());
        assert!(aggregate_workspace(usize::MAX, 2, 5).is_err());
        assert_eq!(
            aggregate_workspace(262_144, 2, 5).unwrap(),
            11_264 + 24 * 262_144
        );
    }
}
