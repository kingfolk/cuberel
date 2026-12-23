//! Synchronous execution of prepared arithmetic and predicate programs on a selected CubeCL client.

use std::{
    collections::HashSet,
    error::Error as StdError,
    fmt,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use cubecl::{
    bytes::Bytes,
    future::block_on,
    prelude::{
        AddressType, Client, CubeCount, CubeDim, CubeKernel, ExecutionMode, KernelId,
        KernelMetadata, KernelSettings,
    },
    server::{Handle, ServerError},
};

use crate::{
    Batch, DataType, DeviceBatch, DeviceSelection, KernelProgram, Parameters,
    abi::{BindingError, BindingLayout, BufferSource, PhysicalType},
    completion::synchronized,
    cubecl_abi::DeviceBuffer,
    emitter::{ExpressionIdentity, ExpressionKernel},
    resident::ExecutionCounters,
};

/// The largest default workgroup on CubeCL's CPU runtime. Every unit has a thread
/// there, and they all meet after each workgroup: one unit per core loses most of
/// its time waiting for the units that other threads keep from running.
const CPU_CUBE_SIZE: u32 = 4;

/// A selected device and a fixed one-dimensional workgroup size. No CPU fallback.
/// Programs remain independent of the executor and can be reused with new inputs.
#[derive(Clone)]
pub struct Executor {
    pub(crate) client: Client,
    cube_size: u32,
    pub(crate) budget: crate::ResourceBudget,
    pub(crate) aggregate_readback: crate::AggregateReadbackMode,
    pub(crate) aggregate_reduction: crate::AggregateReductionMode,
    pub(crate) input_upload: crate::InputUploadMode,
    pub(crate) input_validity: crate::InputValidityMode,
    pub(crate) counters: Arc<ExecutionCounters>,
    pub(crate) define_count: Arc<AtomicUsize>,
    /// Kernels this executor and its clones already asked to compile together.
    queued_kernels: Arc<Mutex<HashSet<KernelId>>>,
}

impl Executor {
    pub fn new(client: Client) -> Result<Self, ExecutionError> {
        let hw = &client.properties().hardware;
        // Only the CPU runtime reports its cores.
        let preferred = if hw.num_cpu_cores.is_some() {
            CPU_CUBE_SIZE
        } else {
            64
        };
        let size = preferred.min(hw.max_units_per_cube).min(hw.max_cube_dim.0);
        Self::with_cube_size(client, size)
    }

    pub fn with_cube_size(client: Client, cube_size: u32) -> Result<Self, ExecutionError> {
        let hw = &client.properties().hardware;
        if cube_size == 0
            || cube_size > hw.max_units_per_cube
            || cube_size > hw.max_cube_dim.0
            || hw.max_cube_dim.1 == 0
            || hw.max_cube_dim.2 == 0
        {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "cube size must be positive and fit the device limits",
            });
        }
        Ok(Self {
            client,
            cube_size,
            budget: crate::ResourceBudget::UNLIMITED,
            aggregate_readback: crate::AggregateReadbackMode::Scalar,
            aggregate_reduction: crate::AggregateReductionMode::Pairwise,
            input_upload: crate::InputUploadMode::Separate,
            input_validity: crate::InputValidityMode::Dense,
            counters: Arc::new(ExecutionCounters::default()),
            define_count: Arc::new(AtomicUsize::new(0)),
            queued_kernels: Arc::new(Mutex::new(HashSet::new())),
        })
    }

    /// Queue the kernels one submission is about to launch so its first launch
    /// compiles them in one parallel batch instead of one launch after another.
    ///
    /// `first` is the submission's first kernel: once this executor has queued
    /// it, later submissions stop here, after one id lookup, without building
    /// `rest`. Only kernels not queued before are queued, and only when at least
    /// two are new: a lone kernel compiles at its launch either way. Nothing runs;
    /// a kernel that fails to compile still reports at its own launch.
    pub(crate) fn queue_compile(
        &self,
        first: Box<dyn CubeKernel>,
        rest: impl FnOnce() -> Vec<Box<dyn CubeKernel>>,
    ) {
        // A browser has no threads to compile on, and CubeCL queues kernels for
        // WebGPU without their metadata binding, which the browser rejects.
        if cfg!(target_arch = "wasm32") {
            return;
        }
        let fresh: Vec<_> = {
            let mut queued = self
                .queued_kernels
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !queued.insert(first.id()) {
                return;
            }
            std::iter::once(first)
                .chain(
                    rest()
                        .into_iter()
                        .filter(|kernel| queued.insert(kernel.id())),
                )
                .collect()
        };
        if fresh.len() > 1 {
            for kernel in fresh {
                self.client.queue_compile(kernel);
            }
        }
    }

    /// Kernels this executor and its clones have queued or registered to queue.
    #[cfg(test)]
    pub(crate) fn queued_kernel_count(&self) -> usize {
        self.queued_kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    pub fn cube_size(&self) -> u32 {
        self.cube_size
    }

    /// IR definition attempts for kernels submitted by this executor and its
    /// clones. Counts failed definitions too; not driver compilations or disk hits.
    /// Observe after checked readback. Other executors have independent counters,
    /// but can share CubeCL cache entries and therefore define nothing themselves.
    pub fn define_count(&self) -> usize {
        self.define_count.load(Ordering::Relaxed)
    }

    /// Return the dense reference `KernelId` for this device/settings. Compact
    /// snapshots use a representation-specific identity; see resident_kernel_identity().
    pub fn kernel_id(&self, program: &KernelProgram) -> KernelId {
        let kernel = ExpressionKernel::new(
            program.clone(),
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        );
        kernel.id()
    }

    /// Return the dense reference compilation identity for this program.
    /// Compact snapshot identities additionally encode each input representation.
    pub fn kernel_identity(&self, program: &KernelProgram) -> ExpressionIdentity {
        let kernel = ExpressionKernel::new(
            program.clone(),
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        );
        kernel.identity()
    }

    /// Identity for the concrete snapshot layout, independent of its rows/values.
    pub fn resident_kernel_identity(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
    ) -> Result<ExpressionIdentity, ExecutionError> {
        batch.validate_client(&self.client)?;
        Ok(ExpressionKernel::new(
            program.clone(),
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        )
        .with_layout(batch.layout(program))
        .identity())
    }
    /// Settings of every kernel the executor builds.
    ///
    /// Float contraction is off: SQL comparisons and sums need IEEE results,
    /// and on Metal a kernel that allows contraction compiles with fast math,
    /// which assumes no NaN (`x = x` folds to true).
    pub(crate) fn settings(&self) -> KernelSettings {
        KernelSettings::new(
            CubeDim::new_1d(self.cube_size).into(),
            ExecutionMode::Checked,
            AddressType::U32,
        )
        .no_contraction()
    }

    /// Validate before uploading; return output only after a checked device read.
    /// Zero rows validate bindings and return without allocation, definition or launch.
    /// CubeCL allocation and transport APIs may panic; backend read/compile failures
    /// reported by CubeCL are preserved in ExecutionError::Backend.
    pub fn execute(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<Vec<f32>, ExecutionError> {
        self.require_output_type(program, DataType::F32)?;
        self.require_non_nullable(program)?;
        let bytes = self.execute_bytes(program, batch, parameters)?.values;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect())
    }

    /// Execute a Bool predicate with WHERE semantics as a dense row-aligned mask.
    /// Only valid true keeps a row (1); false and NULL produce 0. No compaction.
    pub fn execute_mask(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<Vec<u32>, ExecutionError> {
        self.require_output_type(program, DataType::Bool)?;
        let output = self.execute_bytes(program, batch, parameters)?;
        // Unknown Bool payloads are already false on device. Check both output
        // encodings without a host truth-table evaluation or another kernel.
        if let Some(validity) = output.validity {
            decode_validity(&validity)?;
        }
        decode_validity(&output.values)
    }

    /// Execute an F32 projection with dense 0/1 validity. Non-nullable
    /// programs are accepted and return all-valid flags.
    pub fn execute_nullable(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<NullableF32, ExecutionError> {
        self.require_output_type(program, DataType::F32)?;
        let output = self.execute_bytes(program, batch, parameters)?;
        let values: Vec<_> = output
            .values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        let validity = match output.validity {
            Some(bytes) => decode_validity(&bytes)?,
            None => vec![1; values.len()],
        };
        Ok(NullableF32 { values, validity })
    }

    /// Execute a Bool projection, preserving true/false/NULL as value/validity.
    /// Non-nullable Bool programs are accepted and return all-valid flags.
    pub fn execute_predicate(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<NullableBool, ExecutionError> {
        self.require_output_type(program, DataType::Bool)?;
        let output = self.execute_bytes(program, batch, parameters)?;
        let values = decode_validity(&output.values)?;
        let validity = match output.validity {
            Some(bytes) => decode_validity(&bytes)?,
            None => vec![1; values.len()],
        };
        Ok(NullableBool { values, validity })
    }

    /// Execute a non-nullable checked I32 expression.
    pub fn execute_i32(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<Vec<i32>, ExecutionError> {
        self.require_output_type(program, DataType::I32)?;
        self.require_non_nullable(program)?;
        let output = self.execute_bytes(program, batch, parameters)?;
        Ok(output
            .values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_ne_bytes(*b))
            .collect())
    }
    /// Execute a checked I32 projection, retaining NULL validity.
    pub fn execute_nullable_i32(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<NullableI32, ExecutionError> {
        self.require_output_type(program, DataType::I32)?;
        let output = self.execute_bytes(program, batch, parameters)?;
        let values: Vec<_> = output
            .values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_ne_bytes(*b))
            .collect();
        let validity = match output.validity {
            Some(bytes) => decode_validity(&bytes)?,
            None => vec![1; values.len()],
        };
        Ok(NullableI32 { values, validity })
    }

    fn require_non_nullable(&self, program: &KernelProgram) -> Result<(), ExecutionError> {
        if program.output_nullable() {
            return Err(ExecutionError::NullableOutput);
        }
        Ok(())
    }

    /// The most buffers a kernel may use besides its metadata, which CubeCL
    /// leaves out of a WebGPU device's limit.
    pub(crate) fn max_buffers(&self) -> usize {
        let limit = self.client.properties().hardware.max_bindings as usize;
        if cfg!(target_arch = "wasm32") {
            limit
        } else {
            limit.saturating_sub(1)
        }
    }

    #[cfg(feature = "datafusion")]
    pub(crate) fn has_type(&self, ty: DataType) -> bool {
        let ty = PhysicalType::for_numeric(ty).elem_type();
        self.client.properties().supports_type(ty)
    }

    /// A type that `program` needs and this device lacks. WebGPU has only 32-bit
    /// integers.
    #[cfg(feature = "datafusion")]
    pub(crate) fn missing_type(&self, program: &KernelProgram) -> Option<DataType> {
        program.nodes().iter().find_map(|node| {
            let ty = match (node.op(), node.data_type()) {
                // Without I64, CubeCL takes the upper half of an unsigned
                // product here, which reports overflows that are none.
                (crate::ScalarOp::Mul(..), DataType::I32) => DataType::I64,
                (_, DataType::Bool) => return None,
                (_, ty) => ty,
            };
            (!self.has_type(ty)).then_some(ty)
        })
    }
    pub(crate) fn require_output_type(
        &self,
        program: &KernelProgram,
        expected: DataType,
    ) -> Result<(), ExecutionError> {
        let actual = program.output_type();
        if actual != expected {
            return Err(ExecutionError::OutputType { expected, actual });
        }
        Ok(())
    }

    fn execute_bytes(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<OutputBytes, ExecutionError> {
        let (output, _) = self.submit_expression(program, batch, parameters)?;
        output.materialize_bytes(&self.client, &self.counters)
    }

    // Submission owns all inputs/outputs until the caller observes completion.
    // Selection consumes the predicate values without a host readback.
    pub(crate) fn submit_expression(
        &self,
        program: &KernelProgram,
        batch: &Batch<'_>,
        parameters: &Parameters,
    ) -> Result<(SubmittedExpression, Arc<crate::backing::BatchSource>), ExecutionError> {
        let layout = BindingLayout::new(program);
        layout.validate_host_inputs(batch, parameters)?;
        self.preflight_expression(&layout, batch.row_count() as u64)?;
        // Preserve the convenience API's upload-only-referenced-columns behavior.
        let mut active = Batch::new(batch.row_count());
        for slot in layout.buffers() {
            if let BufferSource::Column(_) = slot.source() {
                active = active
                    .with_existing_column(slot.name(), batch)
                    .map_err(BindingError::from)?;
            }
        }
        let input = self.input_bytes_batch(&active)?;
        let mut account =
            crate::budget::Account::new(batch.row_count() as u64, input, batch.row_count() as u64);
        account.expression(program, true)?;
        self.enforce(account.finish()?)?;
        let engine = self.without_budget();
        let device = engine.upload(&active)?;
        let submitted = engine.submit_resident_expression(program, &device, parameters)?;
        Ok((submitted, device.source.clone()))
    }

    pub(crate) fn preflight_expression(
        &self,
        layout: &BindingLayout,
        rows: u64,
    ) -> Result<(), ExecutionError> {
        let rows = layout.extent(rows)?.row_count();
        // I64 is an input and intermediate type; no output plane exports it yet.
        if let Some(slot) = layout
            .buffers()
            .iter()
            .find(|s| s.source() == BufferSource::Output)
            && slot.element_type() == PhysicalType::I64
        {
            return Err(ExecutionError::OutputType {
                expected: DataType::I32,
                actual: DataType::I64,
            });
        }
        if rows == 0 {
            return Ok(());
        }
        let hw = &self.client.properties().hardware;
        if layout.buffers().len() > self.max_buffers() {
            return Err(ExecutionError::UnsupportedDevice {
                reason: "program exceeds the device buffer binding limit",
            });
        }
        let cubes = rows.div_ceil(self.cube_size);
        if cubes > hw.max_cube_count.0 || hw.max_cube_count.1 == 0 || hw.max_cube_count.2 == 0 {
            return Err(ExecutionError::GridTooLarge {
                required: cubes,
                max: hw.max_cube_count.0,
            });
        }
        Ok(())
    }

    /// The kernel `submit_expression_impl` launches for `program` over `layout`.
    pub(crate) fn expression_kernel(
        &self,
        program: &KernelProgram,
        layout: BindingLayout,
        selected: bool,
    ) -> ExpressionKernel {
        let constructor = if selected {
            ExpressionKernel::selected
        } else {
            ExpressionKernel::new
        };
        constructor(
            program.clone(),
            self.client.clone(),
            self.settings(),
            self.define_count.clone(),
        )
        .with_layout(layout)
    }
    pub(crate) fn submit_resident_expression(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
        parameters: &Parameters,
    ) -> Result<SubmittedExpression, ExecutionError> {
        self.submit_expression_impl(program, batch, parameters, None)
    }
    pub(crate) fn submit_selected_expression(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
        parameters: &Parameters,
        selection: &DeviceSelection,
    ) -> Result<SubmittedExpression, ExecutionError> {
        self.submit_expression_impl(program, batch, parameters, Some(selection))
    }
    fn submit_expression_impl(
        &self,
        program: &KernelProgram,
        batch: &DeviceBatch,
        parameters: &Parameters,
        selection: Option<&DeviceSelection>,
    ) -> Result<SubmittedExpression, ExecutionError> {
        let layout = batch.layout(program);
        batch.validate(&self.client, &layout, parameters)?;
        self.preflight_expression(&layout, u64::from(batch.row_count()))?;
        let rows = batch.row_count();
        if rows == 0 {
            return Ok(SubmittedExpression {
                rows,
                values: None,
                validity: None,
                error: None,
                retained: Vec::new(),
            });
        }
        let byte_len = layout.extent(u64::from(rows))?.byte_len();
        let cubes = rows.div_ceil(self.cube_size);
        let mut buffers = Vec::with_capacity(layout.buffers().len());
        let mut retained = Vec::with_capacity(layout.buffers().len());
        let mut output = None;
        let mut output_validity = None;
        let mut output_error = None;
        for slot in layout.buffers() {
            let handle = match slot.source() {
                BufferSource::Column(_) => batch.value_handle(slot.name()),
                BufferSource::ColumnValidity(_) => batch.validity_handle(slot.name()),
                BufferSource::Output => {
                    let handle = self.allocate(byte_len);
                    output = Some(handle.clone());
                    handle
                }
                BufferSource::OutputError => {
                    let handle = self.allocate(byte_len);
                    output_error = Some(handle.clone());
                    handle
                }
                BufferSource::OutputValidity => {
                    let handle = self.allocate(byte_len);
                    output_validity = Some(handle.clone());
                    handle
                }
            };
            retained.push(handle.clone());
            // SAFETY: input bytes come from initialized typed slices and checked
            // validity. Outputs are distinct fresh write-only allocations. The
            // ordinary emitter initializes every row; selected outputs initialize
            // only the count prefix, which the selected materializer alone reads.
            buffers.push(unsafe {
                DeviceBuffer::from_raw_parts(
                    handle,
                    slot.element_type(),
                    layout.buffer_len(slot, u64::from(rows)),
                )
            });
        }
        let bound = layout.bind_device(&self.client, u64::from(rows), &buffers, parameters)?;
        let settings = self.settings();
        let kernel = self.expression_kernel(program, layout.clone(), selection.is_some());
        // SAFETY: this private emitter uses the same immutable layout/settings,
        // guards every load/store by row_count (and device count for selected
        // inputs), with no barriers or output aliasing.
        unsafe {
            if let Some(selection) = selection {
                let selected = (selection.indices_handle(), selection.count_handle());
                retained.extend([selected.0.clone(), selected.1.clone()]);
                bound.launch_selected(
                    &self.client,
                    settings,
                    kernel,
                    CubeCount::Static(cubes, 1, 1),
                    selected,
                )?;
            } else {
                bound.launch(
                    &self.client,
                    settings,
                    kernel,
                    CubeCount::Static(cubes, 1, 1),
                )?;
            }
        }
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        Ok(SubmittedExpression {
            rows,
            values: output,
            validity: output_validity,
            error: output_error,
            retained,
        })
    }
}

pub(crate) struct SubmittedExpression {
    pub(crate) rows: u32,
    pub(crate) values: Option<Handle>,
    pub(crate) validity: Option<Handle>,
    pub(crate) error: Option<Handle>,
    pub(crate) retained: Vec<Handle>,
}

impl SubmittedExpression {
    pub(crate) async fn complete(
        &self,
        client: &Client,
        counters: &ExecutionCounters,
    ) -> Result<(), ExecutionError> {
        if self.rows != 0 {
            synchronized(client, &self.retained).await?;
        }
        self.check_errors(client, counters).await
    }
    pub(crate) fn materialize_bytes(
        &self,
        client: &Client,
        counters: &ExecutionCounters,
    ) -> Result<OutputBytes, ExecutionError> {
        block_on(async {
            self.complete(client, counters).await?;
            self.read_bytes(client, counters).await
        })
    }
    /// Value then validity plane, each with its full dense byte length.
    pub(crate) fn planes(&self) -> impl Iterator<Item = (Handle, usize)> + '_ {
        let len = self.rows as usize * 4;
        self.values
            .iter()
            .chain(&self.validity)
            .map(move |handle| (handle.clone(), len))
    }
    /// Take this output's planes, in [`Self::planes`] order, from a batched read.
    pub(crate) fn take_bytes(&self, bytes: &mut impl Iterator<Item = Bytes>) -> OutputBytes {
        let values = match &self.values {
            Some(_) => bytes.next().expect("value plane read"),
            None => Bytes::from_bytes_vec(Vec::new()),
        };
        let validity = self
            .validity
            .as_ref()
            .map(|_| bytes.next().expect("validity plane read"));
        OutputBytes { values, validity }
    }
    async fn read_bytes(
        &self,
        client: &Client,
        counters: &ExecutionCounters,
    ) -> Result<OutputBytes, ExecutionError> {
        let mut bytes = counters
            .read_planes_async(client, self.planes().collect())
            .await?
            .into_iter();
        Ok(self.take_bytes(&mut bytes))
    }

    /// Selected error words encode original row + 1; only the active prefix is initialized.
    pub(crate) async fn check_selected_errors(
        &self,
        client: &Client,
        counters: &ExecutionCounters,
        count: u32,
    ) -> Result<(), ExecutionError> {
        if count > self.rows {
            return Err(ExecutionError::InvalidSelectionCount {
                count,
                capacity: self.rows,
            });
        }
        if count != 0
            && let Some(error) = &self.error
        {
            let handle = error.clone().offset_end(u64::from(self.rows - count) * 4);
            let flags = counters
                .read_async(client, handle, count as usize * 4)
                .await?;
            let first = flags
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_ne_bytes(*b))
                .filter(|&v| v != 0)
                .min();
            if let Some(row) = first {
                return Err(ExecutionError::IntegerOverflow {
                    row: (row - 1) as usize,
                });
            }
        }
        Ok(())
    }
    pub(crate) async fn check_errors(
        &self,
        client: &Client,
        counters: &ExecutionCounters,
    ) -> Result<(), ExecutionError> {
        if let Some(handle) = &self.error {
            let flags = counters
                .read_async(client, handle.clone(), self.rows as usize * 4)
                .await?;
            for (row, chunk) in flags.as_chunks::<4>().0.iter().enumerate() {
                match u32::from_ne_bytes(*chunk) {
                    0 => {}
                    1 => return Err(ExecutionError::IntegerOverflow { row }),
                    value => return Err(ExecutionError::InvalidMaskValue { index: row, value }),
                }
            }
        }
        Ok(())
    }
}

pub(crate) async fn read_plane(
    client: &Client,
    handle: Handle,
    expected: usize,
) -> Result<Bytes, ExecutionError> {
    let bytes = {
        let _profile = crate::profiling::scope!(crate::profiling::Metric::ReadbackApiNs);
        let mut planes = client
            .read_async(vec![handle])
            .await
            .map_err(ExecutionError::Backend)?;
        planes.pop().expect("one plane for one handle")
    };
    if bytes.len() != expected {
        return Err(ExecutionError::OutputLength {
            expected,
            actual: bytes.len(),
        });
    }
    Ok(bytes)
}

#[derive(Debug)]
pub enum ExecutionError {
    Binding(BindingError),
    Budget(crate::BudgetError),
    NullableOutput,
    ForeignDeviceBatch,
    SelectionSourceMismatch,
    InvalidProjectionName,
    EmptyProjection,
    InvalidPipeline {
        reason: &'static str,
    },
    InvalidAggregation {
        reason: &'static str,
    },
    /// Invalid join keys or a join beyond the device table's limits.
    InvalidJoin {
        reason: &'static str,
    },
    IntegerOverflow {
        row: usize,
    },
    OutputType {
        expected: DataType,
        actual: DataType,
    },
    InvalidMaskValue {
        index: usize,
        value: u32,
    },
    UnsupportedDevice {
        reason: &'static str,
    },
    GridTooLarge {
        required: u32,
        max: u32,
    },
    InputBackingTooLarge {
        required: u64,
        max: u64,
    },
    InvalidAggregateCount {
        count: u32,
        rows: u32,
    },
    InvalidSelectionCount {
        count: u32,
        capacity: u32,
    },
    /// A device group table saw more distinct keys than it was created for.
    GroupLimitExceeded {
        max_groups: u32,
    },
    Backend(ServerError),
    OutputLength {
        expected: usize,
        actual: usize,
    },
}

impl From<BindingError> for ExecutionError {
    fn from(value: BindingError) -> Self {
        Self::Binding(value)
    }
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Budget(error) => error.fmt(f),
            Self::InvalidPipeline { reason } => write!(f, "invalid pipeline: {reason}"),
            Self::InvalidAggregation { reason } => write!(f, "invalid aggregation: {reason}"),
            Self::InvalidJoin { reason } => write!(f, "invalid join: {reason}"),
            Self::EmptyProjection => {
                f.write_str("selected projection needs at least one named expression")
            }
            Self::SelectionSourceMismatch => {
                f.write_str("selection belongs to a different batch snapshot")
            }
            Self::InvalidProjectionName => {
                f.write_str("projection names must be nonempty and unique")
            }
            Self::ForeignDeviceBatch => {
                f.write_str("device batch belongs to a different runtime service")
            }
            Self::NullableOutput => {
                f.write_str("nullable numeric output requires its matching nullable execution API")
            }
            Self::IntegerOverflow { row } => {
                write!(f, "checked I32 arithmetic overflow at row {row}")
            }
            Self::OutputType { expected, actual } => {
                write!(f, "expected {expected} output, program produces {actual}")
            }
            Self::InvalidMaskValue { index, value } => {
                write!(f, "mask row {index}: expected 0 or 1, got {value}")
            }
            Self::Binding(error) => write!(f, "invalid query binding: {error}"),
            Self::UnsupportedDevice { reason } => {
                write!(f, "unsupported execution settings: {reason}")
            }
            Self::InputBackingTooLarge { required, max } => write!(
                f,
                "batched input backing needs {required} bytes; allocation limit is {max}"
            ),
            Self::GridTooLarge { required, max } => write!(
                f,
                "query needs {required} cubes on x; device limit is {max}"
            ),
            Self::GroupLimitExceeded { max_groups } => {
                write!(
                    f,
                    "group table exceeded its limit of {max_groups} distinct keys"
                )
            }
            Self::InvalidAggregateCount { count, rows } => {
                write!(f, "aggregate valid count {count} exceeds input rows {rows}")
            }
            Self::InvalidSelectionCount { count, capacity } => {
                write!(
                    f,
                    "device selection count {count} exceeds capacity {capacity}"
                )
            }
            Self::Backend(error) => write!(f, "device execution failed: {error}"),
            Self::OutputLength { expected, actual } => {
                write!(f, "device returned {actual} bytes; expected {expected}")
            }
        }
    }
}

pub(crate) struct OutputBytes {
    pub(crate) values: Bytes,
    pub(crate) validity: Option<Bytes>,
}

/// Owned F32 projection with one 0/1 validity flag per row.
/// Invalid payloads are canonical +0; use iter() to observe SQL NULLs.
#[derive(Clone, Debug, PartialEq)]
pub struct NullableF32 {
    values: Vec<f32>,
    validity: Vec<u32>,
}
impl NullableF32 {
    pub(crate) fn new(values: Vec<f32>, validity: Vec<u32>) -> Self {
        Self { values, validity }
    }
    #[cfg(feature = "arrow")]
    pub(crate) fn into_parts(self) -> (Vec<f32>, Vec<u32>) {
        (self.values, self.validity)
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
    pub fn validity(&self) -> &[u32] {
        &self.validity
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<f32>> + '_ {
        self.values
            .iter()
            .zip(&self.validity)
            .map(|(&value, &valid)| (valid == 1).then_some(value))
    }
}

/// Owned Bool projection. Unknown payloads are canonical 0 (false).
/// iter() preserves SQL unknown as None; execute_mask() applies WHERE semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NullableBool {
    values: Vec<u32>,
    validity: Vec<u32>,
}
impl NullableBool {
    pub(crate) fn new(values: Vec<u32>, validity: Vec<u32>) -> Self {
        Self { values, validity }
    }
    #[cfg(feature = "arrow")]
    pub(crate) fn into_parts(self) -> (Vec<u32>, Vec<u32>) {
        (self.values, self.validity)
    }

    pub fn values(&self) -> &[u32] {
        &self.values
    }
    pub fn validity(&self) -> &[u32] {
        &self.validity
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<bool>> + '_ {
        self.values
            .iter()
            .zip(&self.validity)
            .map(|(&value, &valid)| (valid == 1).then_some(value == 1))
    }
}

/// Owned checked I32 projection with canonical zero payloads for NULL rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NullableI32 {
    values: Vec<i32>,
    validity: Vec<u32>,
}
impl NullableI32 {
    pub(crate) fn new(values: Vec<i32>, validity: Vec<u32>) -> Self {
        Self { values, validity }
    }
    #[cfg(feature = "arrow")]
    pub(crate) fn into_parts(self) -> (Vec<i32>, Vec<u32>) {
        (self.values, self.validity)
    }
    pub fn values(&self) -> &[i32] {
        &self.values
    }
    pub fn validity(&self) -> &[u32] {
        &self.validity
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<i32>> + '_ {
        self.values
            .iter()
            .zip(&self.validity)
            .map(|(&value, &valid)| (valid == 1).then_some(value))
    }
}

pub(crate) fn decode_validity(bytes: &[u8]) -> Result<Vec<u32>, ExecutionError> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(index, b)| {
            let value = u32::from_ne_bytes(*b);
            if value > 1 {
                Err(ExecutionError::InvalidMaskValue { index, value })
            } else {
                Ok(value)
            }
        })
        .collect()
}

impl StdError for ExecutionError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Binding(error) => Some(error),
            Self::Budget(error) => Some(error),
            Self::Backend(error) => Some(error),
            _ => None,
        }
    }
}
