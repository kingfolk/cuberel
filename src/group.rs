//! Grouped aggregation into a device-resident hash table.
//!
//! A [`DeviceGroupTable`] keeps one open-addressing table on the device for its
//! whole lifetime: every accumulated batch updates it in place with atomics, and
//! nothing is read back until [`DeviceGroupTable::materialize`]. See
//! [`crate::group_kernel`] for the table layout and `docs/gpu-group-by.md` for
//! the contract.
use crate::completion::{ExitContext, check_all, synchronize};
use crate::{
    Aggregate, AggregateValue, DataType, DeviceBatch, DeviceProjection, DeviceSelection,
    ExecutionError, Executor, KernelProgram, Parameters, ResourceEstimate,
    executor::SubmittedExpression,
    group_kernel::{
        CONTROL_GROUPS, CONTROL_OVERFLOW, CONTROL_WORDS, EMPTY, GroupAccumulateKernel,
        GroupArgument, GroupCompactKernel, GroupInitKernel, GroupLayout, GroupOp,
        GroupRehashKernel, LocalPlan, SIGN, compact_row_words,
    },
    resident::ExecutionCounters,
};
use cubecl::{prelude::Client, server::Handle};
use std::{collections::BTreeSet, sync::Arc, sync::atomic::Ordering};

/// Largest accepted `max_groups`. The table holds `2 * max_groups` rounded up
/// to a power of two; materialization compacts the present groups on the
/// device and reads back only those.
pub const MAX_GROUPS: u32 = 1 << 22;

/// Largest number of input rows one table accepts across all batches. Keeps
/// U32 counts exact and every I64 SUM inside its range, as for global SUM.
pub const MAX_GROUP_INPUT_ROWS: u64 = u32::MAX as u64;

/// Largest local table. On M1, tables of 64 / 128 slots for up to 32 / 64
/// groups cut 1-64 group batches from 13-58 ms to 9-10 ms per 8M rows, while
/// from 128 groups on the global table is as fast (contention is spread) and
/// larger local tables only add per-cube initialization and merge work. See
/// `docs/benchmarks/gpu-group-by-gb3.md`.
const LOCAL_MAX_SLOTS: u32 = 128;
/// Shared memory one cube's local table may use.
const LOCAL_BUDGET: u64 = 16 * 1024;
/// Row tiles per cube on the local path (`tiles * cube_dim` rows per cube).
const LOCAL_TILES: u32 = 16;

/// The threadgroup pre-aggregation plan for a table, if it pays off: a GPU
/// client, and a local table that fits [`LOCAL_BUDGET`] with every possible
/// group at most half full, so no row spills to the global table and each
/// cube merges at most `max_groups + 2` slots instead of issuing one update
/// per row. The CPU backend emulates shared-memory atomics and barriers
/// orders of magnitude slower than its global atomics, so it never uses it.
fn local_plan(
    client: &Client,
    max_groups: u32,
    stride: u32,
    shared_limit: usize,
) -> Option<LocalPlan> {
    if client.name() == "cpu" {
        return None;
    }
    let slots = (u64::from(max_groups) * 2).next_power_of_two().max(64);
    if slots > u64::from(LOCAL_MAX_SLOTS) {
        return None;
    }
    let plan = LocalPlan {
        slots: slots as u32,
        tiles: LOCAL_TILES,
    };
    (plan.shared_bytes(stride) <= LOCAL_BUDGET.min(shared_limit as u64)).then_some(plan)
}

/// Completed groups, one row per distinct key, in unspecified order (as SQL
/// GROUP BY). Use [`sorted`](Self::sorted) for a deterministic order.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedResult {
    pub keys: Vec<Option<i32>>,
    /// One column per aggregate, in request order, each with one value per key.
    pub columns: Vec<(String, Vec<AggregateValue>)>,
}
impl GroupedResult {
    /// Reorder rows by key ascending, with the NULL key last.
    pub fn sorted(self) -> Self {
        let mut order: Vec<usize> = (0..self.keys.len()).collect();
        order.sort_unstable_by_key(|&row| (self.keys[row].is_none(), self.keys[row]));
        Self {
            keys: order.iter().map(|&row| self.keys[row]).collect(),
            columns: self
                .columns
                .into_iter()
                .map(|(name, values)| {
                    (name, order.iter().map(|&row| values[row].clone()).collect())
                })
                .collect(),
        }
    }
}

/// Logical table geometry and work, excluding argument expression planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupTableStats {
    pub capacity: u32,
    pub max_groups: u32,
    /// Bytes of every table plane, including the control words.
    pub table_bytes: u64,
    pub batches: u64,
    /// Logical input rows submitted (before any selection).
    pub input_rows: u64,
    /// Hashed slots of each cube's shared-memory pre-aggregation table, or 0
    /// when rows update the global table directly.
    pub local_slots: u32,
    /// Device rehashes into a larger table ([`DeviceGroupTable::grow`]).
    pub grows: u64,
}

/// How one aggregate decodes from its slot words.
#[derive(Clone, Copy, Debug)]
enum Decode {
    /// COUNT(*) and COUNT(x) read one count word (0 is the row count).
    Count {
        count: u32,
    },
    Sum {
        count: u32,
        low: u32,
    },
    Min {
        count: u32,
        word: u32,
    },
    Max {
        count: u32,
        word: u32,
    },
}

struct Entry {
    name: String,
    decode: Decode,
}

enum Dependency {
    Dense(SubmittedExpression),
    Selected(DeviceProjection),
}

/// Pending grouped aggregates over any number of resident batches.
///
/// Errors are reported at [`complete`](Self::complete) or
/// [`materialize`](Self::materialize): checked I32 key/argument overflow first
/// (earliest batch, then smallest row), then a group limit violation. After
/// any reported error the table is poisoned and every later call fails.
pub struct DeviceGroupTable {
    executor: Executor,
    client: Client,
    counters: Arc<ExecutionCounters>,
    key: KernelProgram,
    /// Distinct argument programs, parallel to `layout.arguments`.
    arguments: Vec<KernelProgram>,
    layout: GroupLayout,
    entries: Vec<Entry>,
    capacity: u32,
    max_groups: u32,
    local: Option<LocalPlan>,
    control: Handle,
    keys: Handle,
    states: Handle,
    /// Claimed hash slots as of the last completion.
    claimed: u32,
    /// Per batch, its expression dependencies; retained until completion.
    pending: Vec<Vec<Dependency>>,
    retained: Vec<Handle>,
    stats: GroupTableStats,
    poisoned: bool,
}

const POISONED: ExecutionError = ExecutionError::InvalidAggregation {
    reason: "group table already failed",
};

/// Validate named aggregates and lay out their slot words: distinct argument
/// programs, the state layout, and how each aggregate decodes.
fn group_layout(
    aggregates: &[(&str, Aggregate)],
) -> Result<(Vec<KernelProgram>, GroupLayout, Vec<Entry>), ExecutionError> {
    if aggregates.is_empty() {
        return Err(ExecutionError::InvalidAggregation {
            reason: "at least one named aggregate is required",
        });
    }
    let mut names = BTreeSet::new();
    let mut arguments: Vec<KernelProgram> = Vec::new();
    let mut layout = GroupLayout {
        stride: 1,
        arguments: Vec::new(),
    };
    let mut entries = Vec::with_capacity(aggregates.len());
    for (name, aggregate) in aggregates {
        if name.is_empty() || !names.insert(*name) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "aggregate names must be nonempty and unique",
            });
        }
        let Some(program) = aggregate.program() else {
            entries.push(Entry {
                name: (*name).to_string(),
                decode: Decode::Count { count: 0 },
            });
            continue;
        };
        if !matches!(aggregate, Aggregate::Count(_)) && program.output_type() != DataType::I32 {
            return Err(ExecutionError::InvalidAggregation {
                reason: "grouped SUM/MIN/MAX require I32 arguments",
            });
        }
        let index = match arguments.iter().position(|a| a.same_program(program)) {
            Some(index) => index,
            None => {
                arguments.push(program.clone());
                layout.arguments.push(GroupArgument {
                    nullable: program.output_nullable(),
                    count: None,
                    ops: Vec::new(),
                });
                arguments.len() - 1
            }
        };
        let argument = &mut layout.arguments[index];
        let count = if argument.nullable {
            *argument.count.get_or_insert_with(|| {
                layout.stride += 1;
                layout.stride - 1
            })
        } else {
            0
        };
        let word = layout.stride;
        let (op, decode) = match aggregate {
            Aggregate::Count(_) => (None, Decode::Count { count }),
            Aggregate::Sum(_) => (
                Some(GroupOp::SumI64 { low: word }),
                Decode::Sum { count, low: word },
            ),
            Aggregate::Min(_) => (Some(GroupOp::MinI32 { word }), Decode::Min { count, word }),
            Aggregate::Max(_) => (Some(GroupOp::MaxI32 { word }), Decode::Max { count, word }),
            Aggregate::CountStar => unreachable!("argument aggregate"),
        };
        if let Some(op) = op {
            layout.stride += op.words();
            argument.ops.push(op);
        }
        entries.push(Entry {
            name: (*name).to_string(),
            decode,
        });
    }
    Ok((arguments, layout, entries))
}

/// Plane bytes of a table for `max_groups` groups of these aggregates (the
/// key planes, every slot's state words and the control words), without
/// allocating it: the exact size [`Executor::group_table`] and
/// [`DeviceGroupTable::grow`] charge.
pub(crate) fn group_table_bytes(
    aggregates: &[(&str, Aggregate)],
    max_groups: u32,
) -> Result<u64, ExecutionError> {
    let (_, layout, _) = group_layout(aggregates)?;
    let capacity = (u64::from(max_groups.max(1)) * 2).next_power_of_two();
    Ok((capacity + (capacity + 2) * u64::from(layout.stride) + CONTROL_WORDS as u64) * 4)
}

impl Executor {
    /// Create an empty device group table for `key` (an I32 expression, NULL
    /// forming its own group) and named COUNT(*)/COUNT/SUM(I32)/MIN(I32)/MAX(I32)
    /// aggregates. At most `max_groups` distinct keys may be accumulated; more
    /// is reported as [`ExecutionError::GroupLimitExceeded`] at completion.
    pub fn group_table(
        &self,
        key: &KernelProgram,
        aggregates: &[(&str, Aggregate)],
        max_groups: u32,
    ) -> Result<DeviceGroupTable, ExecutionError> {
        if key.output_type() != DataType::I32 {
            return Err(ExecutionError::InvalidAggregation {
                reason: "group key must be an I32 expression",
            });
        }
        if !(1..=MAX_GROUPS).contains(&max_groups) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "max_groups must be between 1 and MAX_GROUPS",
            });
        }
        let (arguments, layout, entries) = group_layout(aggregates)?;
        let hw = &self.client.properties().hardware;
        if layout.buffer_count() as u64 + 1 > u64::from(hw.max_bindings) {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "grouped aggregates exceed the device buffer binding limit",
            });
        }
        let (capacity, table_bytes) = self.group_table_size(&layout, max_groups)?;
        let (control, keys, states) = self.group_planes(&layout, capacity);
        let local = local_plan(
            &self.client,
            max_groups,
            layout.stride,
            hw.max_shared_memory_size,
        );
        Ok(DeviceGroupTable {
            executor: self.clone(),
            client: self.client.clone(),
            counters: self.counters.clone(),
            key: key.clone(),
            arguments,
            layout,
            entries,
            capacity,
            max_groups,
            local,
            control,
            keys,
            states,
            claimed: 0,
            pending: Vec::new(),
            retained: Vec::new(),
            stats: GroupTableStats {
                capacity,
                max_groups,
                table_bytes,
                local_slots: local.map_or(0, |plan| plan.slots),
                ..GroupTableStats::default()
            },
            poisoned: false,
        })
    }

    /// Capacity and plane bytes of a table for `max_groups`, checked against
    /// the grid and the executor budget.
    fn group_table_size(
        &self,
        layout: &GroupLayout,
        max_groups: u32,
    ) -> Result<(u32, u64), ExecutionError> {
        let hw = &self.client.properties().hardware;
        let capacity = (u64::from(max_groups) * 2).next_power_of_two() as u32;
        let state_words = u64::from(capacity + 2) * u64::from(layout.stride);
        let table_bytes = (u64::from(capacity) + state_words + CONTROL_WORDS as u64) * 4;
        let blocks = state_words.div_ceil(u64::from(self.cube_size()));
        if blocks > u64::from(hw.max_cube_count.0) || state_words > u64::from(u32::MAX) {
            return Err(ExecutionError::GridTooLarge {
                required: blocks.min(u64::from(u32::MAX)) as u32,
                max: hw.max_cube_count.0,
            });
        }
        self.enforce(ResourceEstimate {
            partial_bytes: table_bytes,
            device_bytes: table_bytes,
            retained_bytes: table_bytes,
            output_rows: u64::from(max_groups),
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        Ok((capacity, table_bytes))
    }

    /// Allocate and initialize (one kernel) the control, key and state planes.
    fn group_planes(&self, layout: &GroupLayout, capacity: u32) -> (Handle, Handle, Handle) {
        let state_words = (capacity + 2) * layout.stride;
        let control = self.allocate(CONTROL_WORDS * 4);
        let keys = self.allocate(capacity as usize * 4);
        let states = self.allocate(state_words as usize * 4);
        GroupInitKernel::new(
            vec![vec![0], vec![EMPTY], layout.init()],
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        )
        .launch(&[
            (control.clone(), CONTROL_WORDS as u32),
            (keys.clone(), capacity),
            (states.clone(), state_words),
        ]);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        (control, keys, states)
    }
}

impl DeviceGroupTable {
    pub fn stats(&self) -> GroupTableStats {
        self.stats
    }

    /// Complete, then bound the groups the table holds: claimed hash slots
    /// plus the two fixed slots. Completion reads the control words once; with
    /// no batch pending since the last completion nothing is read.
    pub fn groups_upper_bound(&mut self) -> Result<u64, ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        if !self.pending.is_empty() {
            self.complete()?;
        }
        Ok(u64::from(self.claimed) + 2)
    }

    /// Re-choose the local pre-aggregation plan from the groups claimed as of
    /// the last completion instead of the limit: a large table that has seen
    /// at most 64 groups pre-aggregates later batches in shared memory, and
    /// stops again once more groups appear. Nothing is read back.
    pub fn adapt_local_plan(&mut self) {
        let seen = (u64::from(self.claimed) + 2).min(u64::from(MAX_GROUPS)) as u32;
        let hw = &self.client.properties().hardware;
        self.local = local_plan(
            &self.client,
            seen.min(self.max_groups),
            self.layout.stride,
            hw.max_shared_memory_size,
        );
        self.stats.local_slots = self.local.map_or(0, |plan| plan.slots);
    }

    /// Complete, then empty the table in place (one init kernel) so it can
    /// accumulate again; input-row accounting restarts. Callers materialize
    /// first to keep the groups.
    pub fn reset(&mut self) -> Result<(), ExecutionError> {
        self.complete()?;
        let state_words = (self.capacity + 2) * self.layout.stride;
        GroupInitKernel::new(
            vec![vec![0], vec![EMPTY], self.layout.init()],
            self.client.clone(),
            self.executor.settings(),
            self.executor.define_count.clone(),
        )
        .launch(&[
            (self.control.clone(), CONTROL_WORDS as u32),
            (self.keys.clone(), self.capacity),
            (self.states.clone(), state_words),
        ]);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        self.stats.input_rows = 0;
        self.claimed = 0;
        Ok(())
    }

    /// Complete, then raise the group limit to `max_groups` in place. When
    /// the capacity grows, a larger table is allocated and every present slot
    /// is merged into it on the device (one init and one rehash kernel);
    /// nothing is read back. The local pre-aggregation plan is re-chosen for
    /// the new limit. Input-row accounting carries over.
    pub fn grow(&mut self, max_groups: u32) -> Result<(), ExecutionError> {
        self.complete()?;
        if !(self.max_groups..=MAX_GROUPS).contains(&max_groups) {
            return Err(ExecutionError::InvalidAggregation {
                reason: "a group table only grows, up to MAX_GROUPS",
            });
        }
        let executor = self.executor.clone();
        let (capacity, table_bytes) = executor.group_table_size(&self.layout, max_groups)?;
        if capacity > self.capacity {
            let (control, keys, states) = executor.group_planes(&self.layout, capacity);
            GroupRehashKernel {
                layout: self.layout.clone(),
                client: self.client.clone(),
                settings: executor.settings(),
                definitions: executor.define_count.clone(),
            }
            .launch(
                self.capacity,
                capacity,
                [
                    self.keys.clone(),
                    self.states.clone(),
                    control.clone(),
                    keys.clone(),
                    states.clone(),
                ],
            );
            self.counters.launches.fetch_add(1, Ordering::Relaxed);
            // The old planes stay alive until the next completion.
            self.retained.extend([
                std::mem::replace(&mut self.control, control),
                std::mem::replace(&mut self.keys, keys),
                std::mem::replace(&mut self.states, states),
            ]);
            self.capacity = capacity;
            self.stats.capacity = capacity;
            self.stats.table_bytes = table_bytes;
            self.stats.grows += 1;
        }
        self.max_groups = max_groups;
        self.stats.max_groups = max_groups;
        let hw = &self.client.properties().hardware;
        self.local = local_plan(
            &self.client,
            max_groups,
            self.layout.stride,
            hw.max_shared_memory_size,
        );
        self.stats.local_slots = self.local.map_or(0, |plan| plan.slots);
        Ok(())
    }

    /// Force (or disable) the local path for tests and benchmarks.
    #[doc(hidden)]
    pub fn set_local_plan(&mut self, slots: u32, tiles: u32) {
        assert!(slots == 0 || (slots.is_power_of_two() && tiles > 0));
        let plan = (slots > 0).then_some(LocalPlan { slots, tiles });
        if let Some(plan) = plan {
            let limit = self.client.properties().hardware.max_shared_memory_size as u64;
            assert!(
                plan.shared_bytes(self.layout.stride) <= limit,
                "local table exceeds the device's shared memory"
            );
        }
        self.local = plan;
        self.stats.local_slots = slots;
    }

    /// Accumulate every logical row of a resident batch. Nothing is read back.
    pub fn accumulate(
        &mut self,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        self.accumulate_impl(batch, None, parameters)
    }

    /// Accumulate only the selected original rows. No count is read.
    pub fn accumulate_selected(
        &mut self,
        batch: &DeviceBatch,
        selection: &DeviceSelection,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        self.accumulate_impl(batch, Some(selection), parameters)
    }

    fn programs(&self) -> Vec<&KernelProgram> {
        std::iter::once(&self.key).chain(&self.arguments).collect()
    }

    fn accumulate_impl(
        &mut self,
        batch: &DeviceBatch,
        selection: Option<&DeviceSelection>,
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        let executor = &self.executor;
        batch.validate_client(&self.client)?;
        if selection.is_some_and(|s| !s.belongs_to(batch)) {
            return Err(ExecutionError::SelectionSourceMismatch);
        }
        let rows = batch.row_count();
        let input_rows = self.stats.input_rows + u64::from(rows);
        if input_rows > MAX_GROUP_INPUT_ROWS {
            return Err(ExecutionError::InvalidAggregation {
                reason: "group table input exceeds 2^32 - 1 rows",
            });
        }
        let owned: Vec<KernelProgram> = self.programs().into_iter().cloned().collect();
        let programs: Vec<&KernelProgram> = owned.iter().collect();
        for program in &programs {
            let layout = batch.layout(program);
            batch.validate(&self.client, &layout, parameters)?;
            executor.preflight_expression(&layout, u64::from(rows))?;
        }
        executor.enforce(executor.expression_estimate(batch, selection, &programs)?)?;
        self.stats.batches += 1;
        self.stats.input_rows = input_rows;
        if rows == 0 {
            return Ok(());
        }
        let engine = executor.without_budget();

        // (values, validity) per evaluated program: key first, then arguments.
        let mut planes = Vec::with_capacity(programs.len());
        let mut dependencies = Vec::new();
        match selection {
            None => {
                for program in &programs {
                    let input = engine.submit_resident_expression(program, batch, parameters)?;
                    self.retained.extend(input.retained.iter().cloned());
                    planes.push((input.values.clone(), input.validity.clone()));
                    dependencies.push(Dependency::Dense(input));
                }
            }
            Some(selection) => {
                let names: Vec<String> = (0..programs.len()).map(|i| format!("p{i}")).collect();
                let named: Vec<(&str, &KernelProgram)> = names
                    .iter()
                    .map(String::as_str)
                    .zip(programs.iter().copied())
                    .collect();
                let projection = engine.project_selected(batch, selection, &named, parameters)?;
                for output in projection.outputs.iter() {
                    self.retained
                        .extend(output.submitted.retained.iter().cloned());
                    planes.push((
                        output.submitted.values.clone(),
                        output.submitted.validity.clone(),
                    ));
                }
                self.retained.extend(selection.handles());
                dependencies.push(Dependency::Selected(projection));
            }
        }
        let missing = ExecutionError::InvalidAggregation {
            reason: "group input plane missing",
        };
        let (key_values, key_validity) = planes[0].clone();
        let key_values = key_values.ok_or(missing)?;
        let dummy = key_values.clone();
        let key_validity = match (self.key.output_nullable(), key_validity) {
            (true, Some(validity)) => validity,
            (true, None) => {
                return Err(ExecutionError::InvalidAggregation {
                    reason: "group input plane missing",
                });
            }
            (false, _) => dummy.clone(),
        };
        let mut buffers = vec![
            key_values,
            key_validity,
            selection
                .map(DeviceSelection::count_handle)
                .unwrap_or_else(|| dummy.clone()),
            self.control.clone(),
            self.keys.clone(),
            self.states.clone(),
        ];
        for (argument, (values, validity)) in self.layout.arguments.iter().zip(&planes[1..]) {
            if argument.reads_values() {
                buffers.push(values.clone().ok_or(ExecutionError::InvalidAggregation {
                    reason: "group input plane missing",
                })?);
            }
            if argument.reads_validity() {
                buffers.push(validity.clone().ok_or(ExecutionError::InvalidAggregation {
                    reason: "group input plane missing",
                })?);
            }
        }
        let settings = executor.settings();
        // Row indices of the local path must not wrap past U32.
        let local = self.local.filter(|plan| {
            u64::from(rows) + u64::from(plan.rows_per_cube(settings.cube_dim.x))
                <= u64::from(u32::MAX)
        });
        GroupAccumulateKernel::new(
            self.layout.clone(),
            self.key.output_nullable(),
            selection.is_some(),
            local,
            self.client.clone(),
            settings,
            executor.define_count.clone(),
        )
        .launch(rows, self.capacity, &buffers);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        self.pending.push(dependencies);
        Ok(())
    }

    fn table_handles(&self) -> Vec<Handle> {
        vec![self.control.clone(), self.keys.clone(), self.states.clone()]
    }

    /// Block, then check every accumulated batch's key/argument errors and the
    /// group limit. Releases the per-batch expression planes on success.
    pub fn complete(&mut self) -> Result<(), ExecutionError> {
        if self.poisoned {
            return Err(POISONED);
        }
        let result = self.complete_impl();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn complete_impl(&mut self) -> Result<(), ExecutionError> {
        let mut handles = self.table_handles();
        handles.extend(self.retained.iter().cloned());
        synchronize(&self.client, &handles)?;
        let mut exit = ExitContext::default();
        for batch in &self.pending {
            check_all(batch.iter().map(|dependency| match dependency {
                Dependency::Dense(input) => input.check_errors(&self.client, &self.counters),
                Dependency::Selected(projection) => projection.complete_in(&mut exit).map(|_| ()),
            }))?;
        }
        let control = self
            .counters
            .read(&self.client, self.control.clone(), CONTROL_WORDS * 4)?;
        let words: Vec<u32> = control
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_ne_bytes(*w))
            .collect();
        // Claimed hash slots plus the two fixed slots bound the groups seen.
        let claimed = u64::from(words[CONTROL_GROUPS]);
        if words[CONTROL_OVERFLOW] != 0 || claimed > u64::from(self.max_groups) {
            return Err(ExecutionError::GroupLimitExceeded {
                max_groups: self.max_groups,
            });
        }
        self.claimed = words[CONTROL_GROUPS];
        self.pending.clear();
        self.retained.clear();
        Ok(())
    }

    /// Complete, then compact the present groups on the device (one small
    /// kernel) and read back only those rows, then decode every group.
    pub fn materialize(&mut self) -> Result<GroupedResult, ExecutionError> {
        self.complete()?;
        let capacity = self.capacity as usize;
        let width = compact_row_words(&self.layout) as usize;
        // Claimed hash slots plus the fixed slots bound the present groups.
        let bound = self.claimed + 2;
        let executor = &self.executor;
        let count = executor.allocate(4);
        let rows = executor.allocate(bound as usize * width * 4);
        GroupInitKernel::new(
            vec![vec![0]],
            self.client.clone(),
            executor.settings(),
            executor.define_count.clone(),
        )
        .launch(&[(count.clone(), 1)]);
        GroupCompactKernel {
            layout: self.layout.clone(),
            client: self.client.clone(),
            settings: executor.settings(),
            definitions: executor.define_count.clone(),
        }
        .launch(
            self.capacity,
            bound,
            [
                self.keys.clone(),
                self.states.clone(),
                count.clone(),
                rows.clone(),
            ],
        );
        self.counters.launches.fetch_add(2, Ordering::Relaxed);
        let planes = self.counters.read_planes(
            &self.client,
            vec![(count, 4), (rows, bound as usize * width * 4)],
        )?;
        let _decode = crate::profiling::scope!(crate::profiling::Metric::ScalarDecodeNs);
        let present = u32::from_ne_bytes(planes[0][..4].try_into().expect("count word"));
        if present > bound {
            return Err(ExecutionError::InvalidAggregation {
                reason: "group compaction found more groups than claimed",
            });
        }
        if present > self.max_groups {
            return Err(ExecutionError::GroupLimitExceeded {
                max_groups: self.max_groups,
            });
        }
        let data: &[u8] = &planes[1];
        let word = |index: usize| {
            u32::from_ne_bytes(data[index * 4..index * 4 + 4].try_into().expect("word"))
        };
        let slots = 0..present as usize;
        let mut out_keys = Vec::with_capacity(slots.len());
        let mut columns: Vec<Vec<AggregateValue>> = self
            .entries
            .iter()
            .map(|_| Vec::with_capacity(slots.len()))
            .collect();
        for row in slots.clone() {
            let base = row * width;
            let slot = word(base) as usize;
            out_keys.push(match slot {
                s if s == capacity + 1 => None,
                s if s == capacity => Some(EMPTY as i32),
                _ => Some(word(base + 1) as i32),
            });
            // Every aggregate of this group reads the same slot words.
            let w = |offset: u32| word(base + 2 + offset as usize);
            for (entry, column) in self.entries.iter().zip(&mut columns) {
                column.push(match entry.decode {
                    Decode::Count { count } => AggregateValue::Count(u64::from(w(count))),
                    Decode::Sum { count, low } => AggregateValue::I64(
                        (w(count) != 0)
                            .then(|| ((u64::from(w(low + 1)) << 32) | u64::from(w(low))) as i64),
                    ),
                    Decode::Min { count, word } | Decode::Max { count, word } => {
                        AggregateValue::I32((w(count) != 0).then(|| (w(word) ^ SIGN) as i32))
                    }
                });
            }
        }
        let columns = self
            .entries
            .iter()
            .map(|entry| entry.name.clone())
            .zip(columns)
            .collect();
        Ok(GroupedResult {
            keys: out_keys,
            columns,
        })
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "group_tests.rs"]
mod tests;
