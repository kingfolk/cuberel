//! Device equi-join table (TPC-H stage D1).
//!
//! [`Executor::join_table`] uploads the build side's key columns once and
//! builds a row-id hash table on the device (see `join_kernel`). The table
//! detects whether any key repeats. [`DeviceJoinTable::probe`] then matches
//! probe batches against it and returns (probe row, build row) pairs in probe
//! row order; for a repeated build key, the pairs of one probe row follow the
//! table's probe order. Rows with a NULL key column never match, as for SQL
//! `=`. The caller gathers payload columns from the pair indices.
//!
//! With unique build keys a probe is one pass: each probe row's match (or
//! none) is read back. With repeated keys the device lists only the probe
//! rows that match, as (row, first match, match count), and the host reads
//! back that list rather than a word per probe row. Rows with one match are
//! then done; one more pass expands only the rows with several (G8).
use crate::{
    DeviceBatch, Executor, KernelProgram, Parameters,
    abi::{BindingLayout, BufferSource, InputValidity},
    budget::ResourceEstimate,
    completion::synchronized,
    executor::ExecutionError,
    group_kernel::EMPTY,
    input_bytes,
    join_kernel::{
        CONTROL_DUPLICATES, JOIN_CONTROL_WORDS, JoinKernel, JoinKeyLayout, JoinPairFilter,
        JoinStage,
    },
};
use cubecl::{
    future::block_on,
    prelude::{BufferIOAttr, Client},
    server::Handle,
};
use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Whether a kernel can bind the planes of `keys` key columns on both sides,
/// the table's slots and links, a validity plane, and `others` of its own.
pub(crate) fn probes_on(executor: &Executor, keys: usize, others: usize) -> bool {
    keys.saturating_mul(2).saturating_add(3 + others) <= executor.max_buffers()
}

/// Whether a device lookup over `keys` key columns can run.
#[cfg(feature = "datafusion")]
pub(crate) fn looks_up_on(executor: &Executor, keys: usize) -> bool {
    probes_on(executor, keys, 1) && gathered_at_once(executor) > 0
}

/// Payload planes that one kernel can gather: it binds the first matches and
/// the match flags, and every plane on both sides.
fn gathered_at_once(executor: &Executor) -> usize {
    executor.max_buffers().saturating_sub(2) / 2
}

/// Probe rows a unique table sees before [`DeviceJoinTable::probe`] judges
/// whether its matches are sparse.
const SPARSE_SAMPLE_ROWS: u64 = 1 << 16;

/// One key column of one side: I32 (also Date32 days) or I64 values.
#[derive(Clone, Copy, Debug)]
pub enum JoinKeyColumn<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl JoinKeyColumn<'_> {
    fn len(&self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
        }
    }
    fn width(&self) -> u32 {
        match self {
            Self::I32(_) => 1,
            Self::I64(_) => 2,
        }
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: i32/i64 have no padding; every value is initialized and the
        // byte slice covers exactly the column. Little-endian I64 values are
        // their (low, high) U32 words in order, which is the kernel layout.
        unsafe {
            match self {
                Self::I32(v) => std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(*v)),
                Self::I64(v) => std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(*v)),
            }
        }
    }
}

/// One side's key columns, all of the same length, and which rows have a
/// valid key: `valid[row] != 0` when every key column is non-NULL. `None`
/// means every row is valid.
#[derive(Clone, Debug)]
pub struct JoinKeys<'a> {
    pub columns: Vec<JoinKeyColumn<'a>>,
    pub valid: Option<&'a [u32]>,
    /// Owners of the column values, by column (Arrow adapters): a column
    /// whose owner covers exactly its values uploads it in place, without
    /// a host copy.
    #[cfg(feature = "arrow")]
    pub(crate) owners: Vec<Option<bytes::Bytes>>,
}

impl<'a> JoinKeys<'a> {
    pub fn new(columns: Vec<JoinKeyColumn<'a>>, valid: Option<&'a [u32]>) -> Self {
        Self {
            columns,
            valid,
            #[cfg(feature = "arrow")]
            owners: Vec::new(),
        }
    }
    fn rows(&self) -> Result<usize, ExecutionError> {
        let rows = self.columns.first().map_or(0, JoinKeyColumn::len);
        if self.columns.is_empty() {
            return Err(invalid("a join needs at least one key column"));
        }
        if self.columns.iter().any(|c| c.len() != rows)
            || self.valid.is_some_and(|v| v.len() != rows)
        {
            return Err(invalid("join key columns must have the same length"));
        }
        if rows >= EMPTY as usize {
            return Err(invalid("too many join rows"));
        }
        Ok(rows)
    }
    fn layout(&self) -> JoinKeyLayout {
        JoinKeyLayout {
            widths: self.columns.iter().map(JoinKeyColumn::width).collect(),
        }
    }
}

fn invalid(reason: &'static str) -> ExecutionError {
    ExecutionError::InvalidJoin { reason }
}

/// A join filter for [`DeviceJoinTable::mark_filtered`]: `program` over
/// columns of `build` (uploaded build-side columns, one row per build row)
/// and `probe` (this request's probe-side columns), told apart by name.
pub(crate) struct PairFilter<'a> {
    pub(crate) program: &'a KernelProgram,
    pub(crate) parameters: &'a Parameters,
    pub(crate) build: &'a DeviceBatch,
    pub(crate) probe: &'a DeviceBatch,
}

/// Matched (probe row, build row) pairs, ordered by probe row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JoinMatches {
    pub probe: Vec<u32>,
    pub build: Vec<u32>,
}

/// One build-side payload column for [`DeviceJoinTable::payload`]: its
/// values (`width` U32 words per row, little-endian) and dense validity.
pub(crate) struct PayloadColumn {
    pub(crate) values: cubecl::bytes::Bytes,
    pub(crate) width: u32,
    /// One word a row, unless none is NULL.
    pub(crate) valid: Option<Vec<u32>>,
}

/// Probe-side keys resident on the device.
#[derive(Clone)]
pub(crate) struct ProbeKeys {
    /// One plane a key column, of `widths` words a row.
    pub(crate) columns: Vec<Handle>,
    pub(crate) widths: Vec<u32>,
    /// One word a row, see [`JoinKeys::valid`].
    pub(crate) valid: Option<Handle>,
}

/// Build-side payload columns resident on the device.
pub(crate) struct BuildPayload {
    /// Values, words a row and validity of each column.
    columns: Vec<(Handle, u32, Option<Handle>)>,
}

/// Device planes of one lookup, aligned with the probe rows: the match flag
/// (1 or 0) and each payload column's gathered values and validity.
pub(crate) struct Lookup {
    pub(crate) flag: Handle,
    /// No validity where the payload has none: it then says nothing about the
    /// rows without a match.
    pub(crate) columns: Vec<(Handle, Option<Handle>)>,
}

/// One device word per build row: whether some probe row matched it
/// (left semi and anti joins).
pub struct VisitedRows {
    plane: Handle,
    rows: u32,
}

/// Build-side keys resident on the device, hashed into a key-chained table:
/// one slot per distinct key, its build rows chained through `next`.
pub struct DeviceJoinTable {
    executor: Executor,
    client: Client,
    layout: JoinKeyLayout,
    rows: u32,
    capacity: u32,
    keys: Vec<Handle>,
    slots: Handle,
    /// Per build row: the next build row with the same key, or `EMPTY`.
    next: Handle,
    duplicate_rows: u32,
    /// Probe rows and matches seen by [`Self::probe`] on a unique table,
    /// which lists only the matching rows on the device once matches are
    /// sparse.
    probed: AtomicU64,
    matched: AtomicU64,
}

/// Pending unique-key join results in selected-row order. Clones retain
/// the selection and predicate/error dependencies. Submission reads no
/// device counters or payloads.
#[derive(Clone)]
pub struct SelectedJoinProbe {
    executor: Executor,
    selection: crate::DeviceSelection,
    first: Option<Handle>,
    table_bytes: u64,
}
impl SelectedJoinProbe {
    /// Keep matching probe rows as a device selection in original source
    /// coordinates. The result can feed aggregate_selected directly.
    pub fn matched_selection(&self) -> Result<crate::DeviceSelection, ExecutionError> {
        self.executor
            .compact_join_matches(&self.selection, self.first.clone())
    }

    /// Compact successful pairs on the device and read only that prefix.
    /// Original probe coordinates and all predicate errors are preserved.
    pub fn materialize_compact(&self) -> Result<JoinMatches, ExecutionError> {
        block_on(self.materialize_compact_async())
    }
    /// [`Self::materialize_compact`] without blocking the thread.
    pub(crate) async fn materialize_compact_async(&self) -> Result<JoinMatches, ExecutionError> {
        let rows = self.selection.capacity();
        if rows == 0 {
            self.selection.selected_count_async().await?;
            return Ok(JoinMatches::default());
        }
        if self.executor.client.properties().hardware.max_bindings < 7 {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "selected pairs need 7 bindings",
            });
        }
        let e = &self.executor;
        e.enforce(e.selected_pair_estimate(&self.selection, self.table_bytes)?)?;
        let slots = e.compact_join_slots(&self.selection, self.first.clone())?;
        let probe = e.allocate(rows as usize * 4);
        let build = e.allocate(rows as usize * 4);
        let buffers = [
            (self.selection.indices_handle(), BufferIOAttr::ReadOnly),
            (
                self.first.clone().expect("nonempty probe"),
                BufferIOAttr::ReadOnly,
            ),
            (slots.indices_handle(), BufferIOAttr::ReadOnly),
            (slots.count_handle(), BufferIOAttr::ReadOnly),
            (probe.clone(), BufferIOAttr::WriteOnly),
            (build.clone(), BufferIOAttr::WriteOnly),
        ];
        e.join_kernel(
            JoinStage::SelectedPairs,
            &JoinKeyLayout { widths: vec![] },
            false,
        )
        .launch(&buffers, rows, 0);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        let count = slots.selected_count_async().await?;
        if count == 0 {
            return Ok(JoinMatches::default());
        }
        let bytes = u64::from(count) * 4;
        let mut planes = Vec::with_capacity(2);
        for plane in [probe, build] {
            let unused = plane.size_in_used() - bytes;
            let plane = plane.offset_end(unused);
            let plane = e.counters.read_async(&e.client, plane, bytes as usize);
            planes.push(words(&plane.await?));
        }
        let build = planes.pop().expect("two planes");
        let probe = planes.pop().expect("two planes");
        Ok(JoinMatches { probe, build })
    }

    pub fn materialize(&self) -> Result<JoinMatches, ExecutionError> {
        block_on(self.materialize_async())
    }
    /// [`Self::materialize`] without blocking the thread.
    pub(crate) async fn materialize_async(&self) -> Result<JoinMatches, ExecutionError> {
        let count = self.selection.selected_count_async().await?;
        if count == 0 {
            return Ok(JoinMatches::default());
        }
        let ids = self.selection.read_indices(count).await?;
        let first = self.first.clone().expect("nonempty probe");
        let unused = first.size_in_used() - u64::from(count) * 4;
        let Executor {
            counters, client, ..
        } = &self.executor;
        let first = counters.read_async(client, first.offset_end(unused), count as usize * 4);
        let first = words(&first.await?);
        let mut result = JoinMatches::default();
        for (id, b) in ids.into_iter().zip(first) {
            if b != EMPTY {
                result.probe.push(id);
                result.build.push(b);
            }
        }
        Ok(result)
    }
}

impl Executor {
    /// Upload `build`'s keys and build the join table. Synchronous: the
    /// table is complete, and its duplicate count read, when this returns.
    pub fn join_table(&self, build: &JoinKeys<'_>) -> Result<DeviceJoinTable, ExecutionError> {
        block_on(self.join_table_async(build))
    }
    /// [`Self::join_table`] without blocking the thread.
    pub(crate) async fn join_table_async(
        &self,
        build: &JoinKeys<'_>,
    ) -> Result<DeviceJoinTable, ExecutionError> {
        let rows = build.rows()? as u32;
        let layout = build.layout();
        let capacity = (u64::from(rows) * 2).next_power_of_two().max(2);
        if capacity > 1 << 31 {
            return Err(invalid("join build side too large"));
        }
        let capacity = capacity as u32;
        let key_bytes: u64 = build.columns.iter().map(|c| c.bytes().len() as u64).sum();
        let table_bytes = u64::from(capacity) * 4 + u64::from(rows.max(1)) * 4 + key_bytes;
        self.enforce(ResourceEstimate {
            partial_bytes: table_bytes,
            device_bytes: table_bytes,
            retained_bytes: table_bytes,
            stages: 3,
            ..ResourceEstimate::default()
        })?;
        let keys: Vec<Handle> = build
            .columns
            .iter()
            .enumerate()
            .map(|(i, _)| self.upload_key(build, i))
            .collect();
        let valid = build
            .valid
            .map(|v| self.upload_owned_bytes(input_bytes::words(nonempty(v))));
        let slots = self.allocate(capacity as usize * 4);
        // Written by the build kernel for every valid row; never read for
        // the others.
        let next = self.allocate(rows.max(1) as usize * 4);
        crate::group_kernel::GroupInitKernel::new(
            vec![vec![EMPTY]],
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        )
        .launch(&[(slots.clone(), capacity)]);
        let control = self.allocate(JOIN_CONTROL_WORDS * 4);
        crate::group_kernel::GroupInitKernel::new(
            vec![vec![0]],
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        )
        .launch(&[(control.clone(), JOIN_CONTROL_WORDS as u32)]);
        let mut duplicate_rows = 0;
        if rows > 0 {
            let side: Vec<_> = keys
                .iter()
                .cloned()
                .chain(valid.clone())
                .map(|h| (h, BufferIOAttr::ReadOnly))
                .collect();
            let mut buffers = side.clone();
            buffers.push((slots.clone(), BufferIOAttr::ReadWrite));
            buffers.push((next.clone(), BufferIOAttr::ReadWrite));
            self.join_kernel(JoinStage::Build, &layout, valid.is_some())
                .launch(&buffers, rows, capacity);
            let mut buffers = side;
            buffers.push((slots.clone(), BufferIOAttr::ReadOnly));
            buffers.push((next.clone(), BufferIOAttr::ReadOnly));
            buffers.push((control.clone(), BufferIOAttr::ReadWrite));
            self.join_kernel(JoinStage::Duplicates, &layout, valid.is_some())
                .launch(&buffers, rows, capacity);
            self.counters.launches.fetch_add(2, Ordering::Relaxed);
            synchronized(&self.client, &[slots.clone(), control.clone()]).await?;
            let words = self
                .counters
                .read_async(&self.client, control, JOIN_CONTROL_WORDS * 4)
                .await?;
            duplicate_rows = u32::from_ne_bytes(
                words[CONTROL_DUPLICATES * 4..CONTROL_DUPLICATES * 4 + 4]
                    .try_into()
                    .expect("control word"),
            );
        }
        self.counters.launches.fetch_add(2, Ordering::Relaxed);
        Ok(DeviceJoinTable {
            executor: self.clone(),
            client: self.client.clone(),
            layout,
            rows,
            capacity,
            keys,
            slots,
            next,
            duplicate_rows,
            probed: AtomicU64::new(0),
            matched: AtomicU64::new(0),
        })
    }

    /// Upload key column `column` of `keys`: in place when its owner
    /// covers exactly its values, else copied into owned storage.
    fn upload_key(&self, keys: &JoinKeys<'_>, column: usize) -> Handle {
        let bytes = keys.columns[column].bytes();
        #[cfg(feature = "arrow")]
        if let Some(Some(owner)) = keys.owners.get(column)
            && !bytes.is_empty()
            && owner.as_ptr() == bytes.as_ptr()
            && owner.len() == bytes.len()
        {
            return self.upload_owned_bytes(cubecl_common::bytes::Bytes::from_shared(
                owner.clone(),
                cubecl_common::bytes::AllocationProperty::Native,
            ));
        }
        self.upload_owned_bytes(input_bytes::copy(padded(bytes)))
    }

    /// Upload the key planes and the validity plane of `keys`.
    fn upload_keys(&self, keys: &JoinKeys<'_>) -> (Vec<Handle>, Option<Handle>) {
        let columns = (0..keys.columns.len()).map(|i| self.upload_key(keys, i));
        let valid = keys
            .valid
            .map(|v| self.upload_owned_bytes(input_bytes::words(nonempty(v))));
        (columns.collect(), valid)
    }

    /// Upload the keys of probe rows, for [`DeviceJoinTable::lookup`].
    #[cfg(feature = "datafusion")]
    pub(crate) fn upload_probe_keys(
        &self,
        keys: &JoinKeys<'_>,
    ) -> Result<ProbeKeys, ExecutionError> {
        keys.rows()?;
        let (columns, valid) = self.upload_keys(keys);
        Ok(ProbeKeys {
            columns,
            widths: keys.layout().widths,
            valid,
        })
    }

    pub(crate) fn join_kernel(
        &self,
        stage: JoinStage,
        layout: &JoinKeyLayout,
        nullable: bool,
    ) -> JoinKernel {
        JoinKernel {
            stage,
            layout: layout.clone(),
            nullable,
            filter: None,
            client: self.client.clone(),
            settings: self.settings(),
            definitions: self.define_count.clone(),
        }
    }
}

/// CubeCL cannot create an empty buffer; a zero-row side uploads one word.
fn padded(bytes: &[u8]) -> &[u8] {
    if bytes.is_empty() { &[0; 8] } else { bytes }
}

fn nonempty(words: &[u32]) -> &[u32] {
    if words.is_empty() { &[0] } else { words }
}

impl DeviceJoinTable {
    #[cfg(feature = "datafusion")]
    pub(crate) fn retained_bytes(&self) -> u64 {
        self.keys.iter().map(Handle::size_in_used).sum::<u64>()
            + self.slots.size_in_used()
            + self.next.size_in_used()
    }

    /// Build rows, including rows with a NULL key.
    pub fn build_rows(&self) -> u32 {
        self.rows
    }
    /// Whether no two valid build rows share a key: then every probe row
    /// matches at most one build row.
    pub fn unique(&self) -> bool {
        self.duplicate_rows == 0
    }
    /// Valid build rows whose key equals another valid build row's.
    pub fn duplicate_rows(&self) -> u32 {
        self.duplicate_rows
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    /// Whether earlier probes of this unique table matched under a sixteenth
    /// of their rows: then [`Self::probe`] lists the matches on the device
    /// and reads back only them, instead of a word per probe row. Listing
    /// costs a second readback (its length), which outweighs the smaller
    /// list at denser matches when requests overlap (Q5's 14% probe of
    /// lineitem was 30% slower listed).
    fn sparse(&self) -> bool {
        let probed = self.probed.load(Ordering::Relaxed);
        probed >= SPARSE_SAMPLE_ROWS && self.matched.load(Ordering::Relaxed) * 16 < probed
    }

    fn check(&self, probe: &JoinKeys<'_>) -> Result<usize, ExecutionError> {
        let rows = probe.rows()?;
        if probe.layout() != self.layout {
            return Err(invalid("probe key types differ from the build key types"));
        }
        Ok(rows)
    }

    /// Upload `probe`'s keys; the buffers in kernel order (build keys,
    /// slots, next, probe keys, probe valid).
    fn probe_inputs(&self, probe: &JoinKeys<'_>) -> Vec<(Handle, BufferIOAttr)> {
        let (keys, valid) = self.executor.upload_keys(probe);
        self.bind(keys.into_iter().chain(valid))
    }

    /// The table's planes followed by `probe`'s, read-only, in kernel ABI order.
    fn bind(&self, probe: impl IntoIterator<Item = Handle>) -> Vec<(Handle, BufferIOAttr)> {
        self.keys
            .iter()
            .cloned()
            .chain([self.slots.clone(), self.next.clone()])
            .chain(probe)
            .map(|h| (h, BufferIOAttr::ReadOnly))
            .collect()
    }

    /// The first matching build row of each probe row, or `u32::MAX` when
    /// none matches. For a unique table this is the only match.
    pub fn probe_first(&self, probe: &JoinKeys<'_>) -> Result<Vec<u32>, ExecutionError> {
        block_on(self.probe_first_async(probe))
    }
    /// [`Self::probe_first`] without blocking the thread.
    pub(crate) async fn probe_first_async(
        &self,
        probe: &JoinKeys<'_>,
    ) -> Result<Vec<u32>, ExecutionError> {
        let rows = self.check(probe)?;
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.probe_pass(probe, rows).await
    }

    /// Probe a unique table directly from a resident batch and its device
    /// selection. No key upload or selection readback occurs before launch.
    /// Returned probe IDs are original batch coordinates.
    pub fn submit_selected_probe(
        &self,
        batch: &DeviceBatch,
        keys: &[&str],
        selection: &crate::DeviceSelection,
    ) -> Result<SelectedJoinProbe, ExecutionError> {
        batch.validate_client(&self.client)?;
        if !selection.belongs_to(batch) {
            return Err(invalid("selection belongs to another resident source"));
        }
        if !self.unique() {
            return Err(invalid("selected probe requires unique build keys"));
        }
        let (planes, widths) = batch.join_planes(keys)?;
        if widths != self.layout.widths {
            return Err(invalid("resident key layout differs from build"));
        }
        // The probe rows and their number take the place of a validity plane.
        if !probes_on(&self.executor, widths.len(), 1) {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "selected probe exceeds buffer binding limit",
            });
        }
        let rows = selection.capacity() as usize;
        if rows == 0 {
            return Ok(SelectedJoinProbe {
                executor: self.executor.clone(),
                selection: selection.clone(),
                first: None,
                table_bytes: 0,
            });
        }
        let e = &self.executor;
        let table_bytes = self
            .keys
            .iter()
            .chain([&self.slots, &self.next])
            .try_fold(0u64, |sum, h| sum.checked_add(h.size_in_used()))
            .ok_or_else(|| invalid("resident join byte extent overflow"))?;
        let device_bytes = batch
            .logical_bytes()?
            .checked_add(selection.residency().total_bytes())
            .and_then(|n| n.checked_add(table_bytes))
            .and_then(|n| n.checked_add(rows as u64 * 4))
            .ok_or_else(|| invalid("resident probe byte extent overflow"))?;
        e.enforce(ResourceEstimate {
            partial_bytes: rows as u64 * 16,
            device_bytes,
            output_rows: rows as u64,
            stages: selection.stats().kernel_launches as u64 + 1,
            ..ResourceEstimate::default()
        })?;
        let first = e.allocate(rows * 4);
        let mut buffers = self.bind(planes);
        buffers.push((selection.indices_handle(), BufferIOAttr::ReadOnly));
        buffers.push((selection.count_handle(), BufferIOAttr::ReadOnly));
        buffers.push((first.clone(), BufferIOAttr::WriteOnly));
        e.join_kernel(JoinStage::SelectedProbe, &self.layout, false)
            .launch(&buffers, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        Ok(SelectedJoinProbe {
            executor: e.clone(),
            selection: selection.clone(),
            first: Some(first),
            table_bytes,
        })
    }

    /// Submit and complete a selected resident probe.
    pub fn probe_selected(
        &self,
        batch: &DeviceBatch,
        keys: &[&str],
        selection: &crate::DeviceSelection,
    ) -> Result<JoinMatches, ExecutionError> {
        self.submit_selected_probe(batch, keys, selection)?
            .materialize()
    }

    /// Run the probe kernel; returns each row's first match.
    async fn probe_pass(
        &self,
        probe: &JoinKeys<'_>,
        rows: usize,
    ) -> Result<Vec<u32>, ExecutionError> {
        let e = &self.executor;
        e.enforce(ResourceEstimate {
            partial_bytes: rows as u64 * 8,
            device_bytes: rows as u64 * 16,
            output_rows: rows as u64,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut buffers = self.probe_inputs(probe);
        let first = e.allocate(rows * 4);
        buffers.push((first.clone(), BufferIOAttr::WriteOnly));
        e.join_kernel(JoinStage::Probe, &self.layout, probe.valid.is_some())
            .launch(&buffers, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        let first = e.counters.read_async(&self.client, first, rows * 4).await?;
        Ok(words(&first))
    }

    /// Each probe row with a match, as (row, first match, match count), in
    /// probe row order. The device lists only the matching rows, so the
    /// readback and the host work scale with them rather than with the
    /// probe: one read for the list length, one for the list.
    async fn compact(
        &self,
        probe: &[(Handle, BufferIOAttr)],
        nullable: bool,
        rows: usize,
    ) -> Result<Vec<[u32; 3]>, ExecutionError> {
        let e = &self.executor;
        e.enforce(ResourceEstimate {
            partial_bytes: rows as u64 * 12,
            device_bytes: rows as u64 * 12 + 4,
            output_rows: rows as u64,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut buffers = probe.to_vec();
        let cursor = e.upload_owned_bytes(input_bytes::words(&[0]));
        buffers.push((cursor.clone(), BufferIOAttr::ReadWrite));
        let list = e.allocate(rows * 12);
        buffers.push((list.clone(), BufferIOAttr::WriteOnly));
        e.join_kernel(JoinStage::Compact, &self.layout, nullable)
            .launch(&buffers, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        let listed = e
            .counters
            .read_words_async(&self.client, vec![cursor])
            .await?[0] as usize;
        if listed > rows {
            return Err(invalid("join match list longer than the probe"));
        }
        if listed == 0 {
            return Ok(Vec::new());
        }
        let unused = list.size_in_used() - listed as u64 * 12;
        let bytes = e
            .counters
            .read_async(&self.client, list.offset_end(unused), listed * 12)
            .await?;
        let entries: Vec<[u32; 3]> = bytes
            .as_chunks::<12>()
            .0
            .iter()
            .map(|w| {
                let word = |k: usize| u32::from_ne_bytes(w[k * 4..k * 4 + 4].try_into().unwrap());
                [word(0), word(1), word(2)]
            })
            .collect();
        Ok(probe_ordered(entries, rows))
    }

    /// Upload build-side payload columns (one row per build row) once, for
    /// [`Self::lookup`].
    pub(crate) fn payload(
        &self,
        columns: Vec<PayloadColumn>,
    ) -> Result<BuildPayload, ExecutionError> {
        let e = &self.executor;
        let bytes: u64 = columns
            .iter()
            .map(|c| c.values.len() as u64 + c.valid.as_ref().map_or(0, Vec::len) as u64 * 4)
            .sum();
        e.enforce(ResourceEstimate {
            partial_bytes: bytes,
            device_bytes: bytes,
            retained_bytes: bytes,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut planes = Vec::with_capacity(columns.len());
        for c in columns {
            if c.valid
                .as_ref()
                .is_some_and(|v| v.len() != self.rows as usize)
                || c.values.len() != self.rows as usize * c.width as usize * 4
            {
                return Err(invalid("payload column length differs from the build rows"));
            }
            let values = e.upload_owned_bytes(input_bytes::copy(padded(&c.values)));
            let valid = c
                .valid
                .map(|v| e.upload_owned_bytes(input_bytes::words(nonempty(&v))));
            planes.push((values, c.width, valid));
        }
        Ok(BuildPayload { columns: planes })
    }

    /// Probe a unique table and gather `payload` for every probe row, all on
    /// the device: nothing is read back. Unmatched rows get flag 0, zero
    /// payload words and validity 0.
    pub(crate) fn lookup(
        &self,
        rows: usize,
        probe: &ProbeKeys,
        payload: &BuildPayload,
    ) -> Result<Lookup, ExecutionError> {
        if !self.unique() && !payload.columns.is_empty() {
            return Err(invalid("device lookup needs unique build keys"));
        }
        if probe.widths != self.layout.widths {
            return Err(invalid("probe key types differ from the build key types"));
        }
        let e = &self.executor;
        // The planes to gather: the values, then the validity of each column.
        let inputs: Vec<(Handle, u32)> = payload
            .columns
            .iter()
            .flat_map(|(values, width, valid)| {
                let valid = valid.iter().map(|v| (v.clone(), 1));
                std::iter::once((values.clone(), *width)).chain(valid)
            })
            .collect();
        let words = inputs.iter().map(|&(_, w)| u64::from(w)).sum::<u64>() + 2;
        e.enforce(ResourceEstimate {
            partial_bytes: rows as u64 * 4 * words,
            device_bytes: rows as u64 * 4 * words,
            output_rows: rows as u64,
            stages: 2,
            ..ResourceEstimate::default()
        })?;
        let alloc = |words: usize| e.allocate(words.max(1) * 4);
        let first = alloc(rows);
        let flag = alloc(rows);
        let outputs: Vec<Handle> = inputs
            .iter()
            .map(|&(_, w)| alloc(rows * w as usize))
            .collect();
        let mut planes = outputs.iter().cloned();
        let mut plane = || planes.next().expect("a plane for each input");
        let columns = payload
            .columns
            .iter()
            .map(|(_, _, valid)| (plane(), valid.as_ref().map(|_| plane())))
            .collect();
        if rows == 0 {
            return Ok(Lookup { flag, columns });
        }
        let mut buffers = self.bind(probe.columns.iter().chain(&probe.valid).cloned());
        buffers.push((first.clone(), BufferIOAttr::WriteOnly));
        e.join_kernel(JoinStage::Probe, &self.layout, probe.valid.is_some())
            .launch(&buffers, rows as u32, self.capacity);
        // Every gather writes the flags, one without columns too.
        let at_once = gathered_at_once(e).max(1);
        let gathers = inputs.len().div_ceil(at_once).max(1);
        for gather in 0..gathers {
            let range = gather * at_once..((gather + 1) * at_once).min(inputs.len());
            let (from, to) = (&inputs[range.clone()], &outputs[range]);
            let mut buffers = vec![(first.clone(), BufferIOAttr::ReadOnly)];
            buffers.extend(
                from.iter()
                    .map(|(h, _)| (h.clone(), BufferIOAttr::ReadOnly)),
            );
            buffers.push((flag.clone(), BufferIOAttr::WriteOnly));
            buffers.extend(to.iter().map(|h| (h.clone(), BufferIOAttr::WriteOnly)));
            let layout = JoinKeyLayout {
                widths: from.iter().map(|&(_, w)| w).collect(),
            };
            e.join_kernel(JoinStage::Gather, &layout, false).launch(
                &buffers,
                rows as u32,
                self.capacity,
            );
        }
        let launches = 1 + gathers as u64;
        e.counters.launches.fetch_add(launches, Ordering::Relaxed);
        Ok(Lookup { flag, columns })
    }

    /// A zeroed device plane with one word per build row, for
    /// [`Self::mark`]. Synchronous.
    pub fn visited(&self) -> Result<VisitedRows, ExecutionError> {
        block_on(self.visited_async())
    }
    /// [`Self::visited`] without blocking the thread.
    pub(crate) async fn visited_async(&self) -> Result<VisitedRows, ExecutionError> {
        let e = &self.executor;
        let bytes = u64::from(self.rows.max(1)) * 4;
        e.enforce(ResourceEstimate {
            partial_bytes: bytes,
            device_bytes: bytes,
            retained_bytes: bytes,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let words = self.rows.max(1);
        let plane = e.allocate(words as usize * 4);
        crate::group_kernel::GroupInitKernel::new(
            vec![vec![0]],
            self.client.clone(),
            e.settings(),
            e.define_count.clone(),
        )
        .launch(&[(plane.clone(), words)]);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        synchronized(&self.client, std::slice::from_ref(&plane)).await?;
        Ok(VisitedRows {
            plane,
            rows: self.rows,
        })
    }

    /// Mark every build row that some row of `probe` matches. Synchronous:
    /// the marks are complete when this returns, so another thread may read
    /// `visited` afterwards.
    pub fn mark(&self, probe: &JoinKeys<'_>, visited: &VisitedRows) -> Result<(), ExecutionError> {
        block_on(self.mark_async(probe, visited))
    }
    /// [`Self::mark`] without blocking the thread.
    pub(crate) async fn mark_async(
        &self,
        probe: &JoinKeys<'_>,
        visited: &VisitedRows,
    ) -> Result<(), ExecutionError> {
        let rows = self.check(probe)?;
        if visited.rows != self.rows {
            return Err(invalid("visited rows belong to another join table"));
        }
        if rows == 0 || self.rows == 0 {
            return Ok(());
        }
        let e = &self.executor;
        e.enforce(ResourceEstimate {
            partial_bytes: rows as u64 * 4,
            device_bytes: rows as u64 * 12,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut buffers = self.probe_inputs(probe);
        buffers.push((visited.plane.clone(), BufferIOAttr::ReadWrite));
        e.join_kernel(JoinStage::Mark, &self.layout, probe.valid.is_some())
            .launch(&buffers, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        synchronized(&self.client, std::slice::from_ref(&visited.plane)).await
    }

    /// [`Self::mark`], marking a matching build row only when its pair
    /// passes `filter`.
    pub(crate) async fn mark_filtered(
        &self,
        probe: &JoinKeys<'_>,
        visited: &VisitedRows,
        filter: &PairFilter<'_>,
    ) -> Result<(), ExecutionError> {
        let rows = self.check(probe)?;
        if visited.rows != self.rows {
            return Err(invalid("visited rows belong to another join table"));
        }
        if rows == 0 || self.rows == 0 {
            return Ok(());
        }
        if filter.build.row_count() != self.rows || filter.probe.row_count() as usize != rows {
            return Err(invalid("join filter columns do not match the join rows"));
        }
        let e = &self.executor;
        e.enforce(ResourceEstimate {
            partial_bytes: rows as u64 * 4,
            device_bytes: rows as u64 * 12,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let side = |name: &str| {
            if filter.build.input_validity(name).is_some() {
                filter.build
            } else {
                filter.probe
            }
        };
        let layout = BindingLayout::with_input_validities(filter.program, |name| {
            side(name)
                .input_validity(name)
                .unwrap_or(InputValidity::Dense)
        });
        let scalars = layout.bind_scalars(layout.extent(rows as u64)?, filter.parameters)?;
        let mut build_columns = BTreeSet::new();
        let mut buffers = Vec::new();
        for slot in layout.buffers() {
            let batch = side(slot.name());
            match slot.source() {
                BufferSource::Column(id) => {
                    if std::ptr::eq(batch, filter.build) {
                        build_columns.insert(id.index());
                    }
                    buffers.push((batch.value_handle(slot.name()), BufferIOAttr::ReadOnly));
                }
                BufferSource::ColumnValidity(_) => {
                    buffers.push((batch.validity_handle(slot.name()), BufferIOAttr::ReadOnly));
                }
                _ => {}
            }
        }
        buffers.extend(self.probe_inputs(probe));
        buffers.push((visited.plane.clone(), BufferIOAttr::ReadWrite));
        let kernel = JoinKernel {
            filter: Some(Arc::new(JoinPairFilter {
                program: filter.program.clone(),
                layout,
                build: build_columns,
            })),
            ..e.join_kernel(JoinStage::Mark, &self.layout, probe.valid.is_some())
        };
        kernel.launch_with(&buffers, &scalars, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        synchronized(&self.client, std::slice::from_ref(&visited.plane)).await
    }

    /// Which build rows [`Self::mark`] has marked so far.
    pub fn read_visited(&self, visited: &VisitedRows) -> Result<Vec<bool>, ExecutionError> {
        block_on(self.read_visited_async(visited))
    }
    /// [`Self::read_visited`] without blocking the thread.
    pub(crate) async fn read_visited_async(
        &self,
        visited: &VisitedRows,
    ) -> Result<Vec<bool>, ExecutionError> {
        if visited.rows == 0 {
            return Ok(Vec::new());
        }
        let plane = visited.plane.clone();
        let counters = &self.executor.counters;
        let bytes = counters
            .read_async(&self.client, plane, visited.rows as usize * 4)
            .await?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_ne_bytes(*w) != 0)
            .collect())
    }

    /// Every matching (probe row, build row) pair, ordered by probe row.
    pub fn probe(&self, probe: &JoinKeys<'_>) -> Result<JoinMatches, ExecutionError> {
        let (matches, _) = block_on(self.probe_async(probe, u64::MAX))?;
        Ok(matches)
    }
    /// [`Self::probe`] without blocking the thread, for the first probe rows
    /// alone: as many as have up to `limit` pairs together, but at least one
    /// that has any. Returns also how many rows these are. Each pair takes up
    /// to 16 bytes of memory, and a few thousand rows can have billions.
    pub(crate) async fn probe_async(
        &self,
        probe: &JoinKeys<'_>,
        limit: u64,
    ) -> Result<(JoinMatches, usize), ExecutionError> {
        let rows = self.check(probe)?;
        if rows == 0 || self.rows == 0 {
            return Ok((JoinMatches::default(), rows));
        }
        if self.unique() {
            let matches = if self.sparse() {
                let entries = self
                    .compact(&self.probe_inputs(probe), probe.valid.is_some(), rows)
                    .await?;
                JoinMatches {
                    probe: entries.iter().map(|entry| entry[0]).collect(),
                    build: entries.iter().map(|entry| entry[1]).collect(),
                }
            } else {
                dense_matches(self.probe_pass(probe, rows).await?)
            };
            self.probed.fetch_add(rows as u64, Ordering::Relaxed);
            self.matched
                .fetch_add(matches.probe.len() as u64, Ordering::Relaxed);
            return Ok((matches, rows));
        }
        // Upload the probe keys once for both passes; the expand pass binds
        // no validity plane (its rows all have matches).
        let (keys, valid) = self.executor.upload_keys(probe);
        let mut entries = self
            .compact(
                &self.bind(keys.iter().cloned().chain(valid)),
                probe.valid.is_some(),
                rows,
            )
            .await?;
        let (total, rows) = first_rows(&mut entries, rows, limit);
        if total >= u64::from(EMPTY) {
            return Err(invalid("join output exceeds the U32 row limit"));
        }
        let total = total as usize;
        let mut matches = JoinMatches {
            probe: Vec::with_capacity(total),
            build: Vec::with_capacity(total),
        };
        // Rows with one match are complete; the others get their pairs from
        // the expand pass, at `offsets` in its output and `at` in ours.
        let (mut listed, mut offsets, mut at, mut counts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut expanded: u32 = 0;
        for &[row, first, count] in &entries {
            if count == 1 {
                matches.probe.push(row);
                matches.build.push(first);
            } else {
                listed.push(row);
                offsets.push(expanded);
                at.push(matches.build.len());
                counts.push(count as usize);
                matches
                    .probe
                    .extend(std::iter::repeat_n(row, count as usize));
                matches
                    .build
                    .extend(std::iter::repeat_n(EMPTY, count as usize));
                expanded += count;
            }
        }
        if listed.is_empty() {
            return Ok((matches, rows));
        }
        let e = &self.executor;
        e.enforce(ResourceEstimate {
            partial_bytes: u64::from(expanded) * 4,
            device_bytes: listed.len() as u64 * 8 + u64::from(expanded) * 4,
            output_rows: u64::from(expanded),
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut buffers = self.bind(keys);
        let pairs = e.allocate(expanded as usize * 4);
        buffers.extend([
            (
                e.upload_owned_bytes(input_bytes::words(&listed)),
                BufferIOAttr::ReadOnly,
            ),
            (
                e.upload_owned_bytes(input_bytes::words(&offsets)),
                BufferIOAttr::ReadOnly,
            ),
            (pairs.clone(), BufferIOAttr::WriteOnly),
        ]);
        e.join_kernel(JoinStage::ExpandRows, &self.layout, false)
            .launch(&buffers, listed.len() as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        let pairs = words(
            &e.counters
                .read_async(&self.client, pairs, expanded as usize * 4)
                .await?,
        );
        for ((&offset, &at), &count) in offsets.iter().zip(&at).zip(&counts) {
            let offset = offset as usize;
            matches.build[at..at + count].copy_from_slice(&pairs[offset..offset + count]);
        }
        Ok((matches, rows))
    }
}

/// Keep of `entries`, (probe row, first match, matches) in probe row order,
/// the first with up to `limit` matches together, but at least one. Returns
/// how many matches these have, and how many of the `rows` they are for.
fn first_rows(entries: &mut Vec<[u32; 3]>, rows: usize, limit: u64) -> (u64, usize) {
    let mut total = 0;
    for (i, &[row, _, count]) in entries.iter().enumerate() {
        let more = total + u64::from(count);
        if i > 0 && more > limit {
            entries.truncate(i);
            return (total, row as usize);
        }
        total = more;
    }
    (total, rows)
}

/// The matches of a unique probe from each row's first match (`EMPTY` for
/// none). Every row matching is common (foreign keys), so that case takes the
/// rows as they are.
fn dense_matches(first: Vec<u32>) -> JoinMatches {
    let matched = first.iter().filter(|&&b| b != EMPTY).count();
    if matched == first.len() {
        return JoinMatches {
            probe: (0..first.len() as u32).collect(),
            build: first,
        };
    }
    let mut matches = JoinMatches {
        probe: Vec::with_capacity(matched),
        build: Vec::with_capacity(matched),
    };
    for (i, &b) in first.iter().enumerate() {
        if b != EMPTY {
            matches.probe.push(i as u32);
            matches.build.push(b);
        }
    }
    matches
}

/// `entries` in probe row order. Each probe row appears at most once and is
/// below `rows`, so a dense list is ordered by placing every entry at its row
/// in one pass over `rows`; a sparse one is sorted.
fn probe_ordered(mut entries: Vec<[u32; 3]>, rows: usize) -> Vec<[u32; 3]> {
    if entries.len() * 16 < rows {
        entries.sort_unstable_by_key(|entry| entry[0]);
        return entries;
    }
    let mut at = vec![u32::MAX; rows];
    for (k, entry) in entries.iter().enumerate() {
        at[entry[0] as usize] = k as u32;
    }
    at.into_iter()
        .filter(|&k| k != u32::MAX)
        .map(|k| entries[k as usize])
        .collect()
}

/// Native-endian U32 words of `bytes`.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_ne_bytes(*w))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{first_rows, probe_ordered};

    #[test]
    fn first_rows_stop_before_the_limit() {
        // Rows 0, 3, 6 and 9 of 12 have matches: 5, 1, 7 and 2.
        let all = [[0, 0, 5], [3, 0, 1], [6, 0, 7], [9, 0, 2]];
        for (limit, kept, total, rows) in [
            (0, 1, 5, 3),
            (5, 1, 5, 3),
            (6, 2, 6, 6),
            (12, 2, 6, 6),
            (13, 3, 13, 9),
            (15, 4, 15, 12),
            (u64::MAX, 4, 15, 12),
        ] {
            let mut entries = all.to_vec();
            assert_eq!(first_rows(&mut entries, 12, limit), (total, rows));
            assert_eq!(entries, all[..kept], "limit {limit}");
        }
        assert_eq!(first_rows(&mut Vec::new(), 12, 0), (0, 12));
        // More than a U32 counts.
        let mut large = vec![[0, 0, u32::MAX], [1, 0, u32::MAX]];
        let total = 2 * u64::from(u32::MAX);
        assert_eq!(first_rows(&mut large, 2, u64::MAX), (total, 2));
    }

    #[test]
    fn probe_ordered_sorts_sparse_and_dense_lists() {
        // Device append order is arbitrary; the result follows probe rows.
        let shuffled = |rows: &[u32]| -> Vec<[u32; 3]> {
            rows.iter().map(|&r| [r, r + 100, r % 3 + 1]).collect()
        };
        let rows = [7, 2, 9, 0, 5];
        let mut expected = shuffled(&rows);
        expected.sort_unstable_by_key(|e| e[0]);
        // Sparse: 5 entries over 1000 rows are sorted.
        assert_eq!(probe_ordered(shuffled(&rows), 1000), expected);
        // Dense: 5 entries over 10 rows are placed by row.
        assert_eq!(probe_ordered(shuffled(&rows), 10), expected);
        assert!(probe_ordered(Vec::new(), 10).is_empty());
    }
}
