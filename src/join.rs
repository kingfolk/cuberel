//! Device equi-join table (TPC-H stage D1).
//!
//! [`Executor::join_table`] uploads the build side's key columns once and
//! builds a row-id hash table on the device (see `join_kernel`). The table
//! detects whether any key repeats. [`DeviceJoinTable::probe`] then matches
//! probe batches against it and returns (probe row, build row) pairs in probe
//! row order; for a repeated build key, the pairs of one probe row follow the
//! table's probe order. Rows with a NULL key column never match, as for SQL
//! `=`. The caller gathers payload columns from the pair indices.
use crate::{
    Executor,
    budget::ResourceEstimate,
    completion::synchronize,
    executor::ExecutionError,
    group_kernel::EMPTY,
    input_bytes,
    join_kernel::{CONTROL_DUPLICATES, JOIN_CONTROL_WORDS, JoinKernel, JoinKeyLayout, JoinStage},
};
use cubecl::{
    prelude::{BufferIOAttr, Client},
    server::Handle,
};
use std::sync::atomic::Ordering;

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
}

impl JoinKeys<'_> {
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
    pub(crate) valid: Vec<u32>,
}

/// Build-side payload columns resident on the device.
pub(crate) struct BuildPayload {
    columns: Vec<(Handle, Handle)>,
    widths: Vec<u32>,
}

/// Device planes of one lookup, aligned with the probe rows: the match flag
/// (1 or 0) and each payload column's gathered values and validity.
pub(crate) struct Lookup {
    pub(crate) flag: Handle,
    /// The same flags in a second plane, for use as the flag's validity.
    pub(crate) flag_valid: Handle,
    pub(crate) columns: Vec<(Handle, Handle)>,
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
}

impl Executor {
    /// Upload `build`'s keys and build the join table. Synchronous: the
    /// table is complete, and its duplicate count read, when this returns.
    pub fn join_table(&self, build: &JoinKeys<'_>) -> Result<DeviceJoinTable, ExecutionError> {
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
            .map(|c| self.upload_owned_bytes(input_bytes::copy(padded(c.bytes()))))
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
            synchronize(&self.client, &[slots.clone(), control.clone()])?;
            let words = self
                .counters
                .read(&self.client, control, JOIN_CONTROL_WORDS * 4)?;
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
        })
    }

    fn join_kernel(&self, stage: JoinStage, layout: &JoinKeyLayout, nullable: bool) -> JoinKernel {
        JoinKernel {
            stage,
            layout: layout.clone(),
            nullable,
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
        let e = &self.executor;
        let probe_keys = probe
            .columns
            .iter()
            .map(|c| e.upload_owned_bytes(input_bytes::copy(padded(c.bytes()))));
        let probe_valid = probe
            .valid
            .map(|v| e.upload_owned_bytes(input_bytes::words(nonempty(v))));
        self.keys
            .iter()
            .cloned()
            .chain([self.slots.clone(), self.next.clone()])
            .chain(probe_keys)
            .chain(probe_valid)
            .map(|h| (h, BufferIOAttr::ReadOnly))
            .collect()
    }

    /// The first matching build row of each probe row, or `u32::MAX` when
    /// none matches. For a unique table this is the only match.
    pub fn probe_first(&self, probe: &JoinKeys<'_>) -> Result<Vec<u32>, ExecutionError> {
        let rows = self.check(probe)?;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let (first, _) = self.probe_pass(probe, rows, true)?;
        Ok(first)
    }

    /// Run the probe kernel; returns each row's first match and, unless
    /// `unique`, its match count.
    fn probe_pass(
        &self,
        probe: &JoinKeys<'_>,
        rows: usize,
        unique: bool,
    ) -> Result<(Vec<u32>, Option<Vec<u32>>), ExecutionError> {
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
        let count = (!unique).then(|| e.allocate(rows * 4));
        if let Some(count) = &count {
            buffers.push((count.clone(), BufferIOAttr::WriteOnly));
        }
        e.join_kernel(
            JoinStage::Probe { unique },
            &self.layout,
            probe.valid.is_some(),
        )
        .launch(&buffers, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        let mut planes = vec![(first, rows * 4)];
        planes.extend(count.map(|c| (c, rows * 4)));
        let planes = e.counters.read_planes(&self.client, planes)?;
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_ne_bytes(*w))
                .collect()
        };
        let first = words(&planes[0]);
        let count = planes.get(1).map(|p| words(p));
        Ok((first, count))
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
            .map(|c| c.values.len() as u64 + c.valid.len() as u64 * 4)
            .sum();
        e.enforce(ResourceEstimate {
            partial_bytes: bytes,
            device_bytes: bytes,
            retained_bytes: bytes,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut planes = Vec::with_capacity(columns.len());
        let mut widths = Vec::with_capacity(columns.len());
        for c in columns {
            if c.valid.len() != self.rows as usize
                || c.values.len() != self.rows as usize * c.width as usize * 4
            {
                return Err(invalid("payload column length differs from the build rows"));
            }
            let values = e.upload_owned_bytes(input_bytes::copy(padded(&c.values)));
            let valid = e.upload_owned_bytes(input_bytes::words(nonempty(&c.valid)));
            planes.push((values, valid));
            widths.push(c.width);
        }
        Ok(BuildPayload {
            columns: planes,
            widths,
        })
    }

    /// Probe a unique table and gather `payload` for every probe row, all on
    /// the device: nothing is read back. Unmatched rows get flag 0, zero
    /// payload words and validity 0.
    pub(crate) fn lookup(
        &self,
        probe: &JoinKeys<'_>,
        payload: &BuildPayload,
    ) -> Result<Lookup, ExecutionError> {
        if !self.unique() && !payload.widths.is_empty() {
            return Err(invalid("device lookup needs unique build keys"));
        }
        let rows = self.check(probe)?;
        let e = &self.executor;
        let words: u64 = payload
            .widths
            .iter()
            .map(|&w| u64::from(w) + 1)
            .sum::<u64>()
            + 3;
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
        let flag_valid = alloc(rows);
        let columns: Vec<(Handle, Handle)> = payload
            .widths
            .iter()
            .map(|&w| (alloc(rows * w as usize), alloc(rows)))
            .collect();
        if rows == 0 {
            return Ok(Lookup {
                flag,
                flag_valid,
                columns,
            });
        }
        let mut buffers = self.probe_inputs(probe);
        buffers.push((first.clone(), BufferIOAttr::WriteOnly));
        e.join_kernel(
            JoinStage::Probe { unique: true },
            &self.layout,
            probe.valid.is_some(),
        )
        .launch(&buffers, rows as u32, self.capacity);
        let mut buffers = vec![(first, BufferIOAttr::ReadOnly)];
        for (values, valid) in &payload.columns {
            buffers.push((values.clone(), BufferIOAttr::ReadOnly));
            buffers.push((valid.clone(), BufferIOAttr::ReadOnly));
        }
        buffers.push((flag.clone(), BufferIOAttr::WriteOnly));
        buffers.push((flag_valid.clone(), BufferIOAttr::WriteOnly));
        for (values, valid) in &columns {
            buffers.push((values.clone(), BufferIOAttr::WriteOnly));
            buffers.push((valid.clone(), BufferIOAttr::WriteOnly));
        }
        let layout = JoinKeyLayout {
            widths: payload.widths.clone(),
        };
        e.join_kernel(JoinStage::Gather, &layout, false).launch(
            &buffers,
            rows as u32,
            self.capacity,
        );
        e.counters.launches.fetch_add(2, Ordering::Relaxed);
        Ok(Lookup {
            flag,
            flag_valid,
            columns,
        })
    }

    /// A zeroed device plane with one word per build row, for
    /// [`Self::mark`]. Synchronous.
    pub fn visited(&self) -> Result<VisitedRows, ExecutionError> {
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
        synchronize(&self.client, std::slice::from_ref(&plane))?;
        Ok(VisitedRows {
            plane,
            rows: self.rows,
        })
    }

    /// Mark every build row that some row of `probe` matches. Synchronous:
    /// the marks are complete when this returns, so another thread may read
    /// `visited` afterwards.
    pub fn mark(&self, probe: &JoinKeys<'_>, visited: &VisitedRows) -> Result<(), ExecutionError> {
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
        synchronize(&self.client, std::slice::from_ref(&visited.plane))
    }

    /// Which build rows [`Self::mark`] has marked so far.
    pub fn read_visited(&self, visited: &VisitedRows) -> Result<Vec<bool>, ExecutionError> {
        if visited.rows == 0 {
            return Ok(Vec::new());
        }
        let bytes = self.executor.counters.read(
            &self.client,
            visited.plane.clone(),
            visited.rows as usize * 4,
        )?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_ne_bytes(*w) != 0)
            .collect())
    }

    /// Every matching (probe row, build row) pair, ordered by probe row.
    pub fn probe(&self, probe: &JoinKeys<'_>) -> Result<JoinMatches, ExecutionError> {
        let rows = self.check(probe)?;
        if rows == 0 || self.rows == 0 {
            return Ok(JoinMatches::default());
        }
        if self.unique() {
            let (first, _) = self.probe_pass(probe, rows, true)?;
            let mut matches = JoinMatches::default();
            for (i, &b) in first.iter().enumerate() {
                if b != EMPTY {
                    matches.probe.push(i as u32);
                    matches.build.push(b);
                }
            }
            return Ok(matches);
        }
        let (_, count) = self.probe_pass(probe, rows, false)?;
        let count = count.expect("match counts");
        let mut offsets = Vec::with_capacity(rows);
        let mut total: u64 = 0;
        for &n in &count {
            offsets.push(total as u32);
            total += u64::from(n);
        }
        if total >= u64::from(EMPTY) {
            return Err(invalid("join output exceeds the U32 row limit"));
        }
        let total = total as usize;
        let mut matches = JoinMatches {
            probe: Vec::with_capacity(total),
            build: Vec::new(),
        };
        for (i, &n) in count.iter().enumerate() {
            matches
                .probe
                .extend(std::iter::repeat_n(i as u32, n as usize));
        }
        if total == 0 {
            return Ok(matches);
        }
        let e = &self.executor;
        e.enforce(ResourceEstimate {
            partial_bytes: total as u64 * 4,
            device_bytes: rows as u64 * 12 + total as u64 * 4,
            output_rows: total as u64,
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut buffers = self.probe_inputs(probe);
        let offsets = e.upload_owned_bytes(input_bytes::words(&offsets));
        buffers.push((offsets, BufferIOAttr::ReadOnly));
        let pairs = e.allocate(total * 4);
        buffers.push((pairs.clone(), BufferIOAttr::WriteOnly));
        e.join_kernel(JoinStage::Expand, &self.layout, probe.valid.is_some())
            .launch(&buffers, rows as u32, self.capacity);
        e.counters.launches.fetch_add(1, Ordering::Relaxed);
        let bytes = e.counters.read(&self.client, pairs, total * 4)?;
        matches.build = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_ne_bytes(*w))
            .collect();
        Ok(matches)
    }
}
