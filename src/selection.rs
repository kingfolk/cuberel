//! Stable row selection with an explicit device-to-host completion boundary.

use std::sync::Arc;

use crate::completion::{ExitContext, synchronized};
use cubecl::{
    future::block_on,
    prelude::{Client, CubeKernel},
    server::Handle,
};

use crate::{
    Batch, DataType, DeviceBatch, ExecutionError, Executor, KernelProgram, Parameters,
    abi::{BindingError, BindingLayout},
    executor::SubmittedExpression,
    resident::ExecutionCounters,
    selection_kernel::{SelectionKernel, Stage},
};

/// Logical allocation costs, excluding runtime metadata, allocator caches and
/// expression inputs/outputs. Not a driver memory-peak measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectionStats {
    pub scan_levels: usize,
    /// Scan, offset propagation and scatter launches; excludes the predicate.
    pub kernel_launches: usize,
    pub workspace_bytes: u64,
    pub indices_capacity_bytes: u64,
}

/// Logical allocations kept by a selection, deduplicated across its completion
/// history. Excludes runtime in-flight pins, allocator caches and external owners.
/// Mask/validity outputs and scan workspace have no selection-owned references.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectionResidency {
    pub stages: usize,
    pub indices_bytes: u64,
    pub count_bytes: u64,
    pub error_bytes: u64,
    /// Source buffers and independent completion witnesses, not temporary masks.
    pub dependency_bytes: u64,
}
impl SelectionResidency {
    pub fn total_bytes(&self) -> u64 {
        self.indices_bytes + self.count_bytes + self.error_bytes + self.dependency_bytes
    }
}

// Completion history owns counts and error checks, never ancestor selections or
// predicate value/validity outputs. A flat vector avoids recursive ancestor drop.
struct SelectionCheck {
    capacity: u32,
    count: Option<Handle>,
    predicate: Option<SubmittedExpression>,
    selected: bool,
    retained: Vec<Handle>,
}

/// Owned, pending stable selection. Capacity is the source row count, not the
/// selected length. Only [`Self::materialize`] exposes completed host indices.
/// Clones share immutable buffers and the same source identity.
/// No raw handles or uninitialized capacity tail are exposed by the safe API.
#[derive(Clone)]
pub struct DeviceSelection {
    client: Client,
    counters: Arc<ExecutionCounters>,
    capacity: u32,
    source: Arc<crate::backing::BatchSource>,
    indices: Option<Handle>,
    // Current outputs and independent completion witnesses. Queued bindings and
    // ordered backend resources protect temporary use after our references drop.
    retained: Vec<Handle>,
    checks: Arc<Vec<Arc<SelectionCheck>>>,
    stats: SelectionStats,
}

impl DeviceSelection {
    pub(crate) fn indices_handle(&self) -> Handle {
        self.indices.clone().expect("nonempty selection")
    }
    pub(crate) fn count_handle(&self) -> Handle {
        self.checks
            .last()
            .expect("selection check")
            .count
            .clone()
            .expect("nonempty selection")
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn stats(&self) -> SelectionStats {
        self.stats
    }

    /// Selections from the same resident snapshot (and selection clones) share
    /// a source. Separate host select/compact calls and uploads have fresh identities.
    pub fn same_source(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.source, &other.source)
    }

    /// Whether this selection uses the original row coordinates of this batch.
    pub fn belongs_to(&self, batch: &DeviceBatch) -> bool {
        Arc::ptr_eq(&self.source, &batch.source)
    }

    /// Complete all stages and predicate error checks, then read the device
    /// count. This is an explicit blocking boundary, without reading indices.
    /// Each call repeats synchronization/count/error readback.
    pub fn selected_count(&self) -> Result<u32, ExecutionError> {
        block_on(self.selected_count_async())
    }
    /// [`Self::selected_count`] without blocking the thread.
    pub(crate) async fn selected_count_async(&self) -> Result<u32, ExecutionError> {
        synchronized(&self.client, &self.handles()).await?;
        ExitContext::default().count(self).await
    }
    pub(crate) fn handles(&self) -> Vec<Handle> {
        let mut handles = self.retained.clone();
        for check in self.checks.iter() {
            handles.extend(check.count.iter().cloned());
            handles.extend(check.retained.iter().cloned());
            if let Some(predicate) = &check.predicate {
                handles.extend(predicate.retained.iter().cloned());
            }
        }
        handles
    }
    /// Inspect Cuberel-owned residency without synchronizing or reading device data.
    pub fn residency(&self) -> SelectionResidency {
        let id = |h: &Handle| h.memory.clone().binding().id().value;
        let mut unique = self.source.allocations(self.handles());
        let mut take = |h: &Handle| unique.remove(&id(h)).unwrap_or(0);
        let indices_bytes = self.indices.as_ref().map_or(0, &mut take);
        let count_bytes = self
            .checks
            .iter()
            .filter_map(|c| c.count.as_ref())
            .map(&mut take)
            .sum();
        let error_bytes = self
            .checks
            .iter()
            .filter_map(|c| c.predicate.as_ref().and_then(|p| p.error.as_ref()))
            .map(&mut take)
            .sum();
        SelectionResidency {
            stages: self.checks.len(),
            indices_bytes,
            count_bytes,
            error_bytes,
            dependency_bytes: unique.values().sum(),
        }
    }
    pub(crate) async fn count_in(&self, exit: &mut ExitContext) -> Result<u32, ExecutionError> {
        let mut previous = 0;
        for check in self.checks.iter() {
            let key = Arc::as_ptr(check) as usize;
            if let Some((_, count)) = exit.counts.iter().find(|(id, _)| *id == key) {
                previous = *count;
                continue;
            }
            let count = if check.capacity == 0 {
                0
            } else {
                if let Some(predicate) = &check.predicate {
                    if check.selected {
                        predicate
                            .check_selected_errors(&self.client, &self.counters, previous)
                            .await?;
                    } else {
                        predicate.check_errors(&self.client, &self.counters).await?;
                    }
                }
                self.counters
                    .count_reads
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let bytes = self
                    .counters
                    .read_async(
                        &self.client,
                        check.count.clone().expect("nonempty count"),
                        4,
                    )
                    .await?;
                let count = u32::from_ne_bytes(bytes.as_chunks::<4>().0[0]);
                if count > check.capacity {
                    return Err(ExecutionError::InvalidSelectionCount {
                        count,
                        capacity: check.capacity,
                    });
                }
                count
            };
            exit.counts.push((key, count));
            previous = count;
        }
        Ok(previous)
    }

    /// Wait for every stage (including predicate error/validity planes), check
    /// checked-I32 errors, then read count and only the initialized index prefix.
    /// Repeated calls are valid but repeat synchronization and readback.
    /// CubeCL allocation/transport APIs may panic, as in the existing executor.
    pub fn materialize(&self) -> Result<Vec<u32>, ExecutionError> {
        let count = self.selected_count()?;
        block_on(self.read_indices(count))
    }
    /// The first `count` selected row IDs, for a selection already completed
    /// and counted (one count read per request, G8).
    pub(crate) async fn read_indices(&self, count: u32) -> Result<Vec<u32>, ExecutionError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let handle = self.indices.clone().expect("nonempty indices");
        // Narrow the logical handle, never read the uninitialized capacity tail.
        let handle = handle.offset_end(u64::from(self.capacity - count) * 4);
        let bytes = self
            .counters
            .read_async(&self.client, handle, count as usize * 4)
            .await?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_ne_bytes(*b))
            .collect())
    }
}

fn completion_predicate(
    mut predicate: SubmittedExpression,
    selected: Option<&DeviceSelection>,
) -> SubmittedExpression {
    let mut retired: Vec<_> = predicate
        .values
        .iter()
        .chain(&predicate.validity)
        .map(crate::backing::view_key)
        .collect();
    if let Some(selected) = selected {
        retired.extend(selected.indices.iter().map(crate::backing::view_key));
        retired.extend(
            selected
                .checks
                .last()
                .and_then(|c| c.count.as_ref())
                .map(crate::backing::view_key),
        );
    }
    #[cfg(all(
        test,
        any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
    ))]
    retirement_tests::validity(predicate.validity.as_ref());
    predicate
        .retained
        .retain(|h| !retired.contains(&crate::backing::view_key(h)));
    predicate.values = None;
    predicate.validity = None;
    predicate
}

impl Executor {
    /// Execute a Bool predicate with WHERE semantics and compact it on device.
    /// NULL/false are discarded; selected original row IDs are strictly ordered.
    /// Submission does not read predicate values, indices or count to the host.
    /// I32 predicate overflow and backend failures surface at materialize().
    pub fn select(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<DeviceSelection, ExecutionError> {
        self.require_output_type(program, DataType::Bool)?;
        let layout = BindingLayout::new(program);
        let host = layout.validate_host_inputs(batch, parameters)?;
        let plan = SelectionPlan::new(&self.client, host.extent().row_count(), self.cube_size())?;
        let mut active = Batch::new(batch.row_count());
        for slot in layout.buffers() {
            if matches!(slot.source(), crate::abi::BufferSource::Column(_)) {
                active = active
                    .with_existing_column(slot.name(), batch)
                    .map_err(BindingError::from)?;
            }
        }
        self.enforce(self.select_estimate(
            plan.rows,
            self.input_bytes_batch(&active)?,
            Some(program),
            plan.stats,
        )?)?;
        let (predicate, source) = self
            .without_budget()
            .submit_expression(program, batch, parameters)?;
        self.selection_from_predicate(plan, predicate, source)
    }

    /// Select from an existing immutable snapshot without uploading columns or
    /// reading predicate values/count. Selections preserve the batch identity.
    pub fn select_resident(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<DeviceSelection, ExecutionError> {
        self.require_output_type(program, DataType::Bool)?;
        batch.validate(&self.client, &batch.layout(program), parameters)?;
        let plan = SelectionPlan::new(&self.client, batch.row_count(), self.cube_size())?;
        self.enforce(self.select_estimate(
            plan.rows,
            crate::budget::inputs(batch, None)?,
            Some(program),
            plan.stats,
        )?)?;
        let predicate = self.submit_resident_expression(program, batch, parameters)?;
        self.selection_from_predicate(plan, predicate, batch.source.clone())
    }

    fn selection_from_predicate(
        &self,
        plan: SelectionPlan,
        predicate: SubmittedExpression,
        source: Arc<crate::backing::BatchSource>,
    ) -> Result<DeviceSelection, ExecutionError> {
        // The expression emitter canonicalizes invalid Bool payload to false,
        // so its value plane is already exactly the WHERE mask.
        let mut selection = self.submit_selection(
            plan,
            predicate.values.clone(),
            Some(completion_predicate(predicate, None)),
            None,
        )?;
        selection.source = source;
        Ok(selection)
    }

    /// Upload a validated 0/1 mask and produce a pending device selection.
    /// Invalid input is rejected before any allocation or launch.
    pub fn compact_mask(&self, mask: &[u32]) -> Result<DeviceSelection, ExecutionError> {
        let rows = checked_rows(mask.len() as u64)?;
        let plan = SelectionPlan::new(&self.client, rows, self.cube_size())?;
        for (index, &value) in mask.iter().enumerate() {
            if value > 1 {
                return Err(ExecutionError::InvalidMaskValue { index, value });
            }
        }
        self.enforce(self.select_estimate(rows, u64::from(rows) * 4, None, plan.stats)?)?;
        let handle = (rows != 0).then(|| {
            let bytes = crate::input_bytes::words(mask);
            self.upload_owned_bytes(bytes)
        });
        self.submit_selection(plan, handle, None, None)
    }

    /// Apply another WHERE only to currently selected rows. Results keep stable
    /// original batch row IDs; parent predicate/backend failures remain observable.
    pub fn filter_selected(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
        selected: &DeviceSelection,
        parameters: &Parameters,
    ) -> Result<DeviceSelection, ExecutionError> {
        self.require_output_type(program, DataType::Bool)?;
        let plan = SelectionPlan::new(&self.client, batch.row_count(), self.cube_size())?;
        if batch.row_count() != 0 && self.client.properties().hardware.max_bindings < 7 {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "nested selection needs 7 buffer bindings including metadata",
            });
        }
        if !selected.belongs_to(batch) {
            return Err(ExecutionError::SelectionSourceMismatch);
        }
        self.preflight_projection(batch, true, &[("_predicate", program)], parameters)?;
        self.enforce(self.select_estimate(
            plan.rows,
            crate::budget::inputs(batch, Some(selected))?,
            Some(program),
            plan.stats,
        )?)?;
        let predicate = self.submit_selected_expression(program, batch, parameters, selected)?;
        let mask = predicate.values.clone();
        let mut selection = self.submit_selection(
            plan,
            mask,
            Some(completion_predicate(predicate, Some(selected))),
            Some(selected),
        )?;
        selection.source = batch.source.clone();
        Ok(selection)
    }

    pub(crate) fn selected_pair_estimate(
        &self,
        parent: &DeviceSelection,
        table: u64,
    ) -> Result<crate::ResourceEstimate, ExecutionError> {
        let plan = SelectionPlan::new(&self.client, parent.capacity, self.cube_size())?;
        let rows = u64::from(plan.rows);
        let input = parent
            .source
            .input_bytes
            .checked_add(parent.residency().total_bytes())
            .and_then(|n| n.checked_add(table))
            .and_then(|n| n.checked_add(rows * 8 + 4096))
            .ok_or(ExecutionError::InvalidJoin {
                reason: "selected pair extent overflow",
            })?;
        let mut estimate = self.select_estimate(plan.rows, input, None, plan.stats)?;
        estimate.device_bytes =
            estimate
                .device_bytes
                .checked_add(rows * 8)
                .ok_or(ExecutionError::InvalidJoin {
                    reason: "selected pair extent overflow",
                })?;
        estimate.partial_bytes =
            estimate
                .partial_bytes
                .checked_add(rows * 16)
                .ok_or(ExecutionError::InvalidJoin {
                    reason: "selected pair extent overflow",
                })?;
        estimate.stages += 2; // match mask and final pair gather
        Ok(estimate)
    }

    pub(crate) fn compact_join_slots(
        &self,
        parent: &DeviceSelection,
        first: Option<Handle>,
    ) -> Result<DeviceSelection, ExecutionError> {
        self.compact_join(parent, first, false)
    }

    pub(crate) fn compact_join_matches(
        &self,
        parent: &DeviceSelection,
        first: Option<Handle>,
    ) -> Result<DeviceSelection, ExecutionError> {
        self.compact_join(parent, first, true)
    }

    fn compact_join(
        &self,
        parent: &DeviceSelection,
        first: Option<Handle>,
        original_rows: bool,
    ) -> Result<DeviceSelection, ExecutionError> {
        let plan = SelectionPlan::new(&self.client, parent.capacity, self.cube_size())?;
        if plan.rows != 0 && self.client.properties().hardware.max_bindings < 7 {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "matched selection needs 7 buffer bindings",
            });
        }
        let input_bytes = parent
            .source
            .input_bytes
            .checked_add(parent.residency().total_bytes())
            .and_then(|n| n.checked_add(u64::from(plan.rows) * 8))
            .ok_or(ExecutionError::InvalidJoin {
                reason: "matched selection extent overflow",
            })?;
        let mut estimate = self.select_estimate(plan.rows, input_bytes, None, plan.stats)?;
        estimate.stages += 1;
        self.enforce(estimate)?;
        let mask = if plan.rows == 0 {
            None
        } else {
            let mask = self.allocate(plan.rows as usize * 4);
            let first = first.ok_or(ExecutionError::InvalidJoin {
                reason: "missing selected join result",
            })?;
            let buffers = [first, parent.count_handle(), mask.clone()];
            let buffers: Vec<_> = buffers
                .into_iter()
                .enumerate()
                .map(|(i, h)| {
                    (
                        h,
                        if i == 2 {
                            cubecl::prelude::BufferIOAttr::WriteOnly
                        } else {
                            cubecl::prelude::BufferIOAttr::ReadOnly
                        },
                    )
                })
                .collect();
            self.join_kernel(
                crate::join_kernel::JoinStage::MatchMask,
                &crate::join_kernel::JoinKeyLayout { widths: vec![] },
                false,
            )
            .launch(&buffers, plan.rows, 0);
            self.counters
                .launches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(mask)
        };
        let mut selected =
            self.submit_selection(plan, mask, None, original_rows.then_some(parent))?;
        if original_rows {
            selected.source = parent.source.clone();
        } else {
            // Slot IDs are internal, while the original predicate/error checks
            // still precede every exported result.
            let mut checks = parent.checks.as_ref().clone();
            checks.extend(selected.checks.iter().cloned());
            selected.checks = Arc::new(checks);
        }
        Ok(selected)
    }

    fn submit_selection(
        &self,
        plan: SelectionPlan,
        mask: Option<Handle>,
        predicate: Option<SubmittedExpression>,
        selected: Option<&DeviceSelection>,
    ) -> Result<DeviceSelection, ExecutionError> {
        let mut checks = selected
            .map(|s| s.checks.as_ref().clone())
            .unwrap_or_default();
        // Preserve independent witnesses on a parent without keeping its indices.
        let retained = selected
            .map(|s| {
                s.retained
                    .iter()
                    .filter(|h| {
                        let key = crate::backing::view_key(h);
                        !s.indices
                            .iter()
                            .chain(s.checks.last().and_then(|c| c.count.as_ref()))
                            .any(|output| crate::backing::view_key(output) == key)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let mut check = SelectionCheck {
            capacity: plan.rows,
            count: None,
            predicate,
            selected: selected.is_some(),
            retained,
        };
        let mut selection = DeviceSelection {
            client: self.client.clone(),
            counters: self.counters.clone(),
            capacity: plan.rows,
            source: Arc::default(),
            indices: None,
            retained: Vec::new(),
            checks: Arc::new(Vec::new()),
            stats: plan.stats,
        };
        if plan.rows == 0 {
            checks.push(Arc::new(check));
            selection.checks = Arc::new(checks);
            return Ok(selection);
        }
        let mask = mask.expect("validated nonempty mask");
        let mut levels: Vec<(Handle, Handle)> = Vec::with_capacity(plan.levels.len());
        let mut input = mask.clone();
        for (level, &len) in plan.levels.iter().enumerate() {
            let ranks = self.allocate(len as usize * 4);
            let totals = self.allocate(len.div_ceil(self.cube_size()) as usize * 4);
            #[cfg(all(
                test,
                any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
            ))]
            retirement_tests::workspace(&ranks, &totals, len.div_ceil(self.cube_size()) == 1);
            if level == 0
                && let Some(selected) = selected
            {
                self.selection_launch(
                    Stage::ScanSelected,
                    len,
                    &[
                        input,
                        ranks.clone(),
                        totals.clone(),
                        selected.count_handle(),
                    ],
                );
            } else {
                self.selection_launch(Stage::Scan, len, &[input, ranks.clone(), totals.clone()]);
            }
            input = totals.clone();
            levels.push((ranks, totals));
        }
        // Each parent rank becomes global before its child consumes it.
        for level in (0..levels.len() - 1).rev() {
            self.selection_launch(
                Stage::AddOffsets,
                plan.levels[level],
                &[levels[level + 1].0.clone(), levels[level].0.clone()],
            );
        }
        let count = levels.last().expect("scan levels").1.clone();
        let indices = self.allocate(plan.rows as usize * 4);
        // Scatter is a device consumer of count: no host count read is needed
        // to schedule it or to bounds-check its selected output positions.
        #[cfg(all(
            test,
            any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
        ))]
        retirement_tests::mask(&self.client, self.settings(), &mask);
        if let Some(selected) = selected {
            self.selection_launch(
                Stage::ScatterSelected,
                plan.rows,
                &[
                    mask,
                    levels[0].0.clone(),
                    count.clone(),
                    indices.clone(),
                    selected.indices_handle(),
                    selected.count_handle(),
                ],
            );
        } else {
            self.selection_launch(
                Stage::Scatter,
                plan.rows,
                &[mask, levels[0].0.clone(), count.clone(), indices.clone()],
            );
        }
        // All consumers are now enqueued. Dropping local mask/validity/workspace
        // references delegates in-flight use and ordered reuse to CubeCL.
        // Every scan/rank path feeds count or indices, so backend taint travels
        // to retained outputs; checked predicate errors have independent planes.
        check.count = Some(count.clone());
        checks.push(Arc::new(check));
        selection.retained = vec![indices.clone(), count];
        selection.indices = Some(indices);
        selection.checks = Arc::new(checks);
        Ok(selection)
    }

    /// The stage kernels `submit_selection` launches for a first (unselected)
    /// WHERE over `rows`, in launch order. Empty for zero rows.
    pub(crate) fn selection_kernels(
        &self,
        rows: u32,
    ) -> Result<Vec<Box<dyn CubeKernel>>, ExecutionError> {
        let plan = SelectionPlan::new(&self.client, rows, self.cube_size())?;
        if plan.rows == 0 {
            return Ok(Vec::new());
        }
        let mut stages = vec![Stage::Scan];
        if plan.levels.len() > 1 {
            stages.push(Stage::AddOffsets);
        }
        stages.push(Stage::Scatter);
        Ok(stages
            .into_iter()
            .map(|stage| {
                Box::new(SelectionKernel::new(
                    stage,
                    self.client.clone(),
                    self.settings(),
                    self.define_count.clone(),
                )) as Box<dyn CubeKernel>
            })
            .collect())
    }

    pub(crate) fn selection_plan(&self, rows: u32) -> Result<SelectionStats, ExecutionError> {
        Ok(SelectionPlan::new(&self.client, rows, self.cube_size())?.stats)
    }
    fn selection_launch(&self, stage: Stage, rows: u32, buffers: &[Handle]) {
        let kernel = SelectionKernel::new(
            stage,
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        );
        // All layouts, grids and capabilities were preflighted before upload.
        // Handles are private, initialized inputs/fresh outputs, same service,
        // with exact lengths prescribed by the stage layout.
        kernel.launch(rows, buffers);
        self.counters
            .launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

struct SelectionPlan {
    rows: u32,
    levels: Vec<u32>,
    stats: SelectionStats,
}

impl SelectionPlan {
    fn new(client: &Client, rows: u32, tile: u32) -> Result<Self, ExecutionError> {
        checked_rows(u64::from(rows))?;
        let mut levels = Vec::new();
        let mut stats = SelectionStats::default();
        if rows != 0 {
            let hw = &client.properties().hardware;
            if tile < 2 || tile as usize * 4 > hw.max_shared_memory_size || hw.max_bindings < 5 {
                return Err(ExecutionError::UnsupportedDevice {
                    reason: "selection needs >=2 lanes, tile*4 shared bytes and 5 buffer bindings",
                });
            }
            let mut len = rows;
            loop {
                let blocks = len.div_ceil(tile);
                if blocks > hw.max_cube_count.0
                    || hw.max_cube_count.1 == 0
                    || hw.max_cube_count.2 == 0
                {
                    return Err(ExecutionError::GridTooLarge {
                        required: blocks,
                        max: hw.max_cube_count.0,
                    });
                }
                levels.push(len);
                stats.workspace_bytes += (u64::from(len) + u64::from(blocks)) * 4;
                if blocks == 1 {
                    break;
                }
                len = blocks;
            }
            stats.scan_levels = levels.len();
            stats.kernel_launches = levels.len() * 2;
            stats.indices_capacity_bytes = u64::from(rows) * 4;
        }
        Ok(Self {
            rows,
            levels,
            stats,
        })
    }
}

fn checked_rows(rows: u64) -> Result<u32, ExecutionError> {
    if rows > u64::from(u32::MAX) / 4 {
        return Err(BindingError::AddressOverflow {
            field: "selection_byte_length",
            value: rows.saturating_mul(4),
        }
        .into());
    }
    Ok(rows as u32)
}

#[cfg(test)]
mod tests {
    use super::checked_rows;

    #[test]
    fn selection_extent_is_checked_without_large_allocations() {
        let max = u64::from(u32::MAX) / 4;
        assert_eq!(checked_rows(max).unwrap(), max as u32);
        assert!(checked_rows(max + 1).is_err());
        assert!(checked_rows(u64::MAX).is_err());
    }
}

// Backend failure fixture is intentionally rejected before lowering. It never
// runs malformed instructions or reads uninitialized/OOB device memory.
#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
pub(crate) mod completion_tests {
    use crate::kernel_key::WithSettings;
    use crate::{ExecutionError, Executor, cubecl_abi::LauncherGuard};
    use cubecl::{
        Device,
        ir::{UIntKind, dialect::branch::ReturnOp},
        prelude::{
            BufferArg, BufferIOAttr, Client, CubeCount, CubeKernel, ElemType, KernelBuilder,
            KernelDefinition, KernelId, KernelLauncher, KernelMetadata, KernelSettings,
        },
    };

    struct RejectedOutput {
        client: Client,
        settings: KernelSettings,
    }
    impl KernelMetadata for RejectedOutput {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>().with_settings(&self.settings)
        }
        fn address_type(&self) -> ElemType {
            self.settings.address_type.unsigned_type()
        }
    }
    impl CubeKernel for RejectedOutput {
        fn define(&self) -> KernelDefinition {
            let mut builder = KernelBuilder::new(self.settings.clone());
            builder.runtime_properties(self.client.target_properties().clone());
            builder.device_properties(self.client.properties_shared());
            let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
            builder.buffer(ty);
            builder
                .scope
                .push_error("intentional selection completion fixture");
            builder
                .scope
                .register(&ReturnOp::new(builder.scope.ctx_mut()));
            builder.build()
        }
    }
    pub(crate) fn rejected_handle(
        client: &Client,
        settings: KernelSettings,
    ) -> cubecl::server::Handle {
        let marker = client.empty(4);
        reject_output(client, settings, marker.clone());
        marker
    }
    pub(crate) fn reject_output(
        client: &Client,
        settings: KernelSettings,
        marker: cubecl::server::Handle,
    ) {
        let kernel = RejectedOutput {
            client: client.clone(),
            settings: settings.clone(),
        };
        let mut guard = LauncherGuard(Some(KernelLauncher::new(settings)));
        let launcher = guard.0.as_mut().unwrap();
        launcher.declare_io(BufferIOAttr::WriteOnly);
        // SAFETY: fresh write-only U32 allocation of exactly one element.
        launcher.register_buffer(
            unsafe { BufferArg::from_raw_parts(marker.clone(), 1) },
            4,
            1,
        );
        guard
            .0
            .take()
            .unwrap()
            .launch(CubeCount::Static(1, 1, 1), kernel, client);
    }
    fn exercise(device: Device) {
        let client = device.client();
        let executor = Executor::new(client.clone()).unwrap();
        let mut selection = executor.compact_mask(&[1, 0, 1]).unwrap();
        // Both count and indices really succeeded. A different retained output
        // then fails, so observing just count cannot establish overall success.
        assert_eq!(selection.materialize().unwrap(), [0, 2]);
        let mut bad_count = selection.clone();
        let counter = client.create_from_slice(&4_u32.to_ne_bytes());
        bad_count.checks = std::sync::Arc::new(vec![std::sync::Arc::new(super::SelectionCheck {
            capacity: 3,
            count: Some(counter.clone()),
            predicate: None,
            selected: false,
            retained: Vec::new(),
        })]);
        bad_count.retained.push(counter);
        assert!(matches!(
            bad_count.materialize(),
            Err(ExecutionError::InvalidSelectionCount {
                count: 4,
                capacity: 3
            })
        ));
        let marker = rejected_handle(&client, executor.settings());
        selection.retained.push(marker);
        assert!(matches!(
            selection.selected_count(),
            Err(ExecutionError::Backend(_))
        ));
        assert!(matches!(
            selection.materialize(),
            Err(ExecutionError::Backend(_))
        ));
        assert_eq!(
            executor
                .compact_mask(&[0, 1])
                .unwrap()
                .materialize()
                .unwrap(),
            [1]
        );
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_retained_failure_blocks_success() {
        exercise(Device::cpu().expect("CPU required"));
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_retained_failure_blocks_success() {
        exercise(Device::metal(Default::default()).expect("native Metal required"));
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "selection/retirement_tests.rs"]
mod retirement_tests;
