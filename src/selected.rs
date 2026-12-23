//! Count-guarded selected projection and compact, owned host columns.
use crate::completion::{ExitContext, Overflows, synchronized};
use crate::{
    DeviceBatch, DeviceSelection, ExecutionError, Executor, Field, HostColumn, KernelProgram,
    Parameters,
    executor::{OutputBytes, SubmittedExpression},
    resident::{ExecutionCounters, decode_host_column},
};
use cubecl::{bytes::Bytes, future::block_on, prelude::Client, server::Handle};
use std::{collections::BTreeSet, sync::Arc};

/// A compact completed column with its output name, type and nullability.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedColumn {
    pub(crate) field: Field,
    pub(crate) data: HostColumn,
}
impl SelectedColumn {
    pub fn field(&self) -> &Field {
        &self.field
    }
    pub fn data(&self) -> &HostColumn {
        &self.data
    }
    pub fn into_data(self) -> HostColumn {
        self.data
    }
}

pub(crate) struct ProjectionOutput {
    pub(crate) field: Field,
    pub(crate) submitted: SubmittedExpression,
}

/// Pending selected expressions. Allocations use source capacity; only device
/// count rows are initialized. No count or payload is read during submission.
/// Clones share immutable outputs and all selection/error dependencies.
#[derive(Clone)]
pub struct DeviceProjection {
    client: Client,
    counters: Arc<ExecutionCounters>,
    pub(crate) selection: DeviceSelection,
    pub(crate) outputs: Arc<Vec<ProjectionOutput>>,
}
impl DeviceProjection {
    pub fn capacity(&self) -> u32 {
        self.selection.capacity()
    }
    pub fn fields(&self) -> impl ExactSizeIterator<Item = &Field> {
        self.outputs.iter().map(|o| &o.field)
    }
    /// Block, check all dependencies, read device count and initialized error
    /// prefixes. Returns the logical row count, never allocation capacity.
    /// Overflow diagnostics use the smallest original row across all outputs.
    pub fn complete(&self) -> Result<u32, ExecutionError> {
        block_on(self.completed())
    }
    async fn completed(&self) -> Result<u32, ExecutionError> {
        synchronized(&self.client, &self.handles()).await?;
        self.complete_in(&mut ExitContext::default()).await
    }
    pub(crate) fn handles(&self) -> Vec<Handle> {
        let mut handles = self.selection.handles();
        handles.extend(
            self.outputs
                .iter()
                .flat_map(|o| o.submitted.retained.iter().cloned()),
        );
        handles
    }
    pub(crate) async fn complete_in(&self, exit: &mut ExitContext) -> Result<u32, ExecutionError> {
        let count = exit.count(&self.selection).await?;
        let mut overflows = Overflows::default();
        for output in self.outputs.iter() {
            overflows.check(
                output
                    .submitted
                    .check_selected_errors(&self.client, &self.counters, count)
                    .await,
            )?;
        }
        overflows.finish()?;
        Ok(count)
    }
    /// Export only initialized count prefixes. Values and validity are packed
    /// into owned host columns only after every dependency/error check succeeds.
    pub fn materialize(&self) -> Result<Vec<SelectedColumn>, ExecutionError> {
        block_on(async { self.read_columns(self.completed().await?).await })
    }
    /// Read every output's initialized prefix in one runtime call, then decode
    /// in output order. A zero count reads nothing.
    pub(crate) async fn read_columns(
        &self,
        count: u32,
    ) -> Result<Vec<SelectedColumn>, ExecutionError> {
        let len = count as usize * 4;
        let planes = if count == 0 {
            Vec::new()
        } else {
            self.outputs
                .iter()
                .flat_map(|output| {
                    std::iter::once(&output.submitted.values)
                        .chain(
                            output
                                .field
                                .is_nullable()
                                .then_some(&output.submitted.validity),
                        )
                        .map(|handle| {
                            let handle = handle.as_ref().expect("nonempty projection plane");
                            (self.prefix(handle, count), len)
                        })
                })
                .collect()
        };
        let mut bytes = self
            .counters
            .read_planes_async(&self.client, planes)
            .await?
            .into_iter();
        let mut next = || {
            bytes
                .next()
                .unwrap_or_else(|| Bytes::from_bytes_vec(Vec::new()))
        };
        self.outputs
            .iter()
            .map(|output| {
                let values = next();
                let validity = output.field.is_nullable().then(&mut next);
                let data = decode_host_column(
                    output.field.data_type(),
                    OutputBytes { values, validity },
                    count as usize,
                )?;
                Ok(SelectedColumn {
                    field: output.field.clone(),
                    data,
                })
            })
            .collect()
    }
    fn prefix(&self, handle: &Handle, count: u32) -> Handle {
        handle
            .clone()
            .offset_end(u64::from(self.capacity() - count) * 4)
    }
}

impl Executor {
    pub(crate) fn preflight_projection(
        &self,
        batch: &DeviceBatch,
        selected: bool,
        programs: &[(&str, &KernelProgram)],
        parameters: &Parameters,
    ) -> Result<(), ExecutionError> {
        if programs.is_empty() {
            return Err(ExecutionError::EmptyProjection);
        }
        let mut names = BTreeSet::new();
        for &(name, program) in programs {
            if name.is_empty() || !names.insert(name) {
                return Err(ExecutionError::InvalidProjectionName);
            }
            let layout = batch.layout(program);
            batch.validate(&self.client, &layout, parameters)?;
            self.preflight_expression(&layout, u64::from(batch.row_count()))?;
            if batch.row_count() != 0
                && layout.buffers().len() as u64 + (if selected { 3 } else { 1 })
                    > u64::from(self.client.properties().hardware.max_bindings)
            {
                return Err(ExecutionError::UnsupportedDevice {
                    reason: "projection expression exceeds buffer binding limit",
                });
            }
        }
        Ok(())
    }
    /// Compute named expressions only on selected original rows. All bindings,
    /// names, device/source identity and launch limits validate before submission.
    /// Each expression has an independent kernel, sharing the input selection.
    pub fn project_selected(
        &self,
        batch: &DeviceBatch,
        selection: &DeviceSelection,
        programs: &[(&str, &KernelProgram)],
        parameters: &Parameters,
    ) -> Result<DeviceProjection, ExecutionError> {
        if !selection.belongs_to(batch) {
            return Err(ExecutionError::SelectionSourceMismatch);
        }
        self.preflight_projection(batch, true, programs, parameters)?;
        self.enforce(self.expression_estimate(
            batch,
            Some(selection),
            &programs.iter().map(|(_, p)| *p).collect::<Vec<_>>(),
        )?)?;
        let mut outputs = Vec::with_capacity(programs.len());
        for &(name, program) in programs {
            outputs.push(ProjectionOutput {
                field: Field::new(name, program.output_type())
                    .with_nullable(program.output_nullable()),
                submitted: self
                    .submit_selected_expression(program, batch, parameters, selection)?,
            });
        }
        Ok(DeviceProjection {
            client: self.client.clone(),
            counters: self.counters.clone(),
            selection: selection.clone(),
            outputs: Arc::new(outputs),
        })
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
mod tests {
    use crate::{
        Batch, ColumnData, DataType, ExecutionError, Executor, Parameters, Schema, col,
        emitter::ExpressionKernel, param, prepare,
    };
    use cubecl::{Device, prelude::KernelMetadata};
    use std::sync::Arc;
    fn completion(device: Device) {
        let client = device.client();
        let e = Executor::new(client.clone()).unwrap();
        let schema = Schema::new(&[("x", DataType::F32)], &[("limit", DataType::F32)]).unwrap();
        let copy = prepare(&col("x"), &schema).unwrap();
        let predicate = prepare(&col("x").gt(param("limit")), &schema).unwrap();
        let plain = ExpressionKernel::new(
            copy.clone(),
            client.clone(),
            e.settings(),
            e.define_count.clone(),
        );
        let selected = ExpressionKernel::selected(
            copy.clone(),
            client.clone(),
            e.settings(),
            e.define_count.clone(),
        );
        assert_ne!(plain.id(), selected.id());
        let batch = e
            .upload(
                &Batch::new(3)
                    .with_column("x", ColumnData::F32(&[1.0, 2.0, 3.0]))
                    .unwrap(),
            )
            .unwrap();
        let s = e
            .select_resident(
                &predicate,
                &batch,
                &Parameters::new().with("limit", 1.0_f32).unwrap(),
            )
            .unwrap();
        let mut out = e
            .project_selected(
                &batch,
                &s,
                &[("first", &copy), ("second", &copy)],
                &Parameters::new(),
            )
            .unwrap();
        assert_eq!(out.complete().unwrap(), 2);
        // Successful value planes do not make an independently failed retained
        // resource successful. The fixture is rejected before device lowering.
        let marker = crate::selection::completion_tests::rejected_handle(&client, e.settings());
        Arc::get_mut(&mut out.outputs).unwrap()[1]
            .submitted
            .retained
            .push(marker);
        let before = e.stats();
        assert!(matches!(out.materialize(), Err(ExecutionError::Backend(_))));
        assert_eq!(e.stats(), before);
        assert_eq!(
            e.project_selected(&batch, &s, &[("fresh", &copy)], &Parameters::new())
                .unwrap()
                .complete()
                .unwrap(),
            2
        );
    }
    /// All output planes of a selected projection are read in one runtime call
    /// after the count; values and NULLs match an independent oracle.
    fn batched_readback(device: Device) {
        use crate::{Field, HostColumn};
        let e = Executor::new(device.client()).unwrap();
        let schema = Schema::from_fields(
            &[
                Field::new("x", DataType::I32).with_nullable(true),
                Field::new("y", DataType::I32),
            ],
            &[Field::new("limit", DataType::I32)],
        )
        .unwrap();
        let x = prepare(&col("x"), &schema).unwrap();
        let y = prepare(&col("y"), &schema).unwrap();
        let gt = prepare(&col("x").gt(param("limit")), &schema).unwrap();
        let keep = prepare(&col("y").gt(param("limit")), &schema).unwrap();
        let rows = 300;
        let values: Vec<i32> = (0..rows).collect();
        let validity: Vec<u32> = (0..rows).map(|i| u32::from(i % 3 != 0)).collect();
        let batch = e
            .upload(
                &Batch::new(rows as usize)
                    .with_column(
                        "x",
                        ColumnData::NullableI32 {
                            values: &values,
                            validity: &validity,
                        },
                    )
                    .unwrap()
                    .with_column("y", ColumnData::I32(&values))
                    .unwrap(),
            )
            .unwrap();
        let params = Parameters::new().with("limit", 149_i32).unwrap();
        let s = e.select_resident(&keep, &batch, &params).unwrap();
        let out = e
            .project_selected(&batch, &s, &[("x", &x), ("gt", &gt), ("y", &y)], &params)
            .unwrap();
        assert_eq!(out.complete().unwrap(), 150);
        let (calls, buffers) = (e.stats().readback_calls, e.readback_buffers());
        out.complete().unwrap();
        let complete = (
            e.stats().readback_calls - calls,
            e.readback_buffers() - buffers,
        );
        let (calls, buffers) = (e.stats().readback_calls, e.readback_buffers());
        let columns = out.materialize().unwrap();
        // x and gt: value + validity; y: value only.
        assert_eq!(e.stats().readback_calls - calls, complete.0 + 1);
        assert_eq!(e.readback_buffers() - buffers, complete.1 + 5);
        let kept = 150..rows;
        let valid: Vec<u32> = kept.clone().map(|i| u32::from(i % 3 != 0)).collect();
        match columns[0].data() {
            HostColumn::I32(c) => {
                assert_eq!(c.values().len(), 150);
                assert_eq!(c.validity(), valid);
                for (i, (&v, &ok)) in kept.clone().zip(c.values().iter().zip(c.validity())) {
                    if ok == 1 {
                        assert_eq!(v, i);
                    }
                }
            }
            other => panic!("{other:?}"),
        }
        match columns[1].data() {
            HostColumn::Bool(c) => {
                assert_eq!(c.validity(), valid);
                assert!(
                    c.values()
                        .iter()
                        .zip(&valid)
                        .all(|(&v, &ok)| ok == 0 || v == 1)
                );
            }
            other => panic!("{other:?}"),
        }
        match columns[2].data() {
            HostColumn::I32(c) => {
                assert_eq!(c.values(), kept.collect::<Vec<_>>());
                assert!(c.validity().iter().all(|&v| v == 1));
            }
            other => panic!("{other:?}"),
        }
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_selected_projection_reads_planes_once() {
        batched_readback(Device::cpu().expect("CPU required"));
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_selected_projection_reads_planes_once() {
        batched_readback(Device::metal(Default::default()).expect("Metal required"));
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn cpu_selected_completion_checks_all_resources() {
        completion(Device::cpu().expect("CPU required"));
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_selected_completion_checks_all_resources() {
        completion(Device::metal(Default::default()).expect("Metal required"));
    }
}
