//! CubeCL adapter for the versioned layout. This module declares and binds
//! arguments, but does not lower query expressions or cache query kernels.

use cubecl::{
    ir::{
        FloatKind, IntKind, UIntKind,
        dialect::general::{CastOp, ReadScalarOp},
        pliron::value::Value,
    },
    prelude::{
        BufferArg, BufferIOAttr, Client, CubeCount, CubeKernel, ElemType, KernelBuilder,
        KernelDefinition, KernelLauncher, KernelSettings, Scope,
    },
    server::Handle,
};

use crate::{
    ColumnId, ParameterId, Parameters,
    abi::{
        BindingError, BindingLayout, BufferAccess, BufferDescriptor, BufferExtent, BufferSource,
        PhysicalType, ScalarArgument, ScalarSource,
    },
    wide::Words,
};
use std::sync::LazyLock;

impl PhysicalType {
    pub(crate) fn elem_type(self) -> ElemType {
        match self {
            Self::F32 => FloatKind::F32.into(),
            Self::U32 => UIntKind::U32.into(),
            Self::I32 => IntKind::I32.into(),
            Self::I64 => IntKind::I64.into(),
            Self::U8 => UIntKind::U8.into(),
            Self::U16 => UIntKind::U16.into(),
        }
    }
}

#[cfg(all(test, feature = "cpu"))]
std::thread_local! {
    static WORDS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Runs `f` as on a device with 32-bit numbers only, or with all of them. Of
/// this thread only.
#[cfg(all(test, feature = "cpu"))]
pub(crate) fn with_words<T>(words: bool, f: impl FnOnce() -> T) -> T {
    let before = WORDS.replace(Some(words));
    let result = f();
    WORDS.set(before);
    result
}

/// Whether kernels read a `ty` from the U32 words it is in, because the device
/// lacks the type: WGSL has 32-bit numbers only.
pub(crate) fn in_words(client: &Client, ty: PhysicalType) -> bool {
    /// Every device can do it, so that tests need no browser.
    static FORCED: LazyLock<bool> = LazyLock::new(|| {
        cfg!(feature = "cpu") && std::env::var_os("CUBEREL_TEST_INPUT_WORDS").is_some()
    });
    #[cfg(all(test, feature = "cpu"))]
    if let Some(words) = WORDS.get() {
        return words && matches!(ty, PhysicalType::I64 | PhysicalType::U8 | PhysicalType::U16);
    }
    matches!(ty, PhysicalType::I64 | PhysicalType::U8 | PhysicalType::U16)
        && (*FORCED || !client.properties().supports_type(ty.elem_type()))
}

impl ScalarArgument {
    /// Pass it to a kernel in the form that [`KernelDeclaration`] expects.
    pub(crate) fn register(self, launcher: &mut KernelLauncher, client: &Client) {
        match self {
            Self::U32(value) => launcher.register_scalar(value),
            Self::F32(value) => launcher.register_scalar(value),
            Self::I32(value) => launcher.register_scalar(value),
            Self::I64(value) if in_words(client, PhysicalType::I64) => {
                launcher.register_scalar(value as u32);
                launcher.register_scalar((value >> 32) as u32);
            }
            Self::I64(value) => launcher.register_scalar(value),
        }
    }
}

/// Context-local declaration. Do not store its values in a persistent program.
pub struct KernelDeclaration {
    layout: BindingLayout,
    builder: KernelBuilder,
    buffers: Vec<Value>,
    parameters: Vec<(ParameterId, Value)>,
    /// The I64 ones, on a device without I64.
    long_parameters: Vec<(ParameterId, Words)>,
    parameter_validities: Vec<(ParameterId, Value)>,
    client: Client,
    selected: Option<(Value, Value)>,
    row_count_raw: Value,
    row_count: Value,
}

impl KernelDeclaration {
    pub(crate) fn selected(&self) -> Option<(Value, Value)> {
        self.selected
    }
    /// See [`in_words`]. The buffer of such a column has U32 elements.
    pub(crate) fn in_words(&self, ty: PhysicalType) -> bool {
        in_words(&self.client, ty)
    }
    pub(crate) fn long_parameter(&self, id: ParameterId) -> Option<Words> {
        self.long_parameters
            .iter()
            .find(|(parameter, _)| *parameter == id)
            .map(|(_, words)| *words)
    }
    pub fn layout(&self) -> &BindingLayout {
        &self.layout
    }
    pub fn scope(&self) -> &Scope {
        &self.builder.scope
    }
    pub fn column(&self, id: ColumnId) -> Option<Value> {
        self.layout
            .buffers()
            .iter()
            .zip(&self.buffers)
            .find(|(slot, _)| slot.source() == BufferSource::Column(id))
            .map(|(_, value)| *value)
    }
    pub fn parameter(&self, id: ParameterId) -> Option<Value> {
        self.parameters
            .iter()
            .find(|(parameter, _)| *parameter == id)
            .map(|(_, value)| *value)
    }
    fn buffer(&self, source: BufferSource) -> Option<Value> {
        self.layout
            .buffers()
            .iter()
            .zip(&self.buffers)
            .find(|(slot, _)| slot.source() == source)
            .map(|(_, value)| *value)
    }
    pub fn column_validity(&self, id: ColumnId) -> Option<Value> {
        self.buffer(BufferSource::ColumnValidity(id))
    }
    pub fn parameter_validity(&self, id: ParameterId) -> Option<Value> {
        self.parameter_validities
            .iter()
            .find(|(parameter, _)| *parameter == id)
            .map(|(_, value)| *value)
    }
    pub fn output(&self) -> Value {
        self.buffer(BufferSource::Output).expect("layout output")
    }
    pub fn output_error(&self) -> Option<Value> {
        self.buffer(BufferSource::OutputError)
    }
    pub fn output_validity(&self) -> Option<Value> {
        self.buffer(BufferSource::OutputValidity)
    }
    /// Abstract IndexType value, suitable for index comparisons and memory operations.
    pub fn row_count(&self) -> Value {
        self.row_count
    }
    /// Physical U32 read; its explicit conversion produces row_count().
    pub fn row_count_raw(&self) -> Value {
        self.row_count_raw
    }
    pub(crate) fn append_buffer(&mut self, ty: ElemType) -> Value {
        let ty = ty.to_type(self.builder.scope.ctx());
        self.builder.buffer(ty)
    }
    /// Declare extra buffers or scalars after the layout's own. Scalars
    /// declared here must be registered after the layout's bound scalars.
    pub(crate) fn builder_mut(&mut self) -> &mut KernelBuilder {
        &mut self.builder
    }
    pub fn build(self) -> KernelDefinition {
        self.builder.build()
    }
}

/// A typed view of an opaque device allocation. The raw import is unsafe because
/// handles do not encode the actual contents' element type or initialization.
#[derive(Clone, Debug)]
pub struct DeviceBuffer {
    handle: Handle,
    element_type: PhysicalType,
    logical_len: u64,
}

impl DeviceBuffer {
    /// Import a runtime-owned allocation/view. Range/alignment/device checks are
    /// performed by bind_device, not assumed from these raw parts.
    ///
    /// # Safety
    /// The handle must represent real live runtime memory with an appropriately
    /// aligned allocation base. Its readable elements must be initialized and
    /// represented by element_type. For a write-only output, initialization is
    /// not required. Dense validity must contain 0/1; packed input validity must
    /// contain initialized native U32 bitmap words with unused tail bits zero.
    /// NULL payloads must still be initialized numeric values. Metadata cannot prove these conditions.
    pub unsafe fn from_raw_parts(
        handle: Handle,
        element_type: PhysicalType,
        logical_len: u64,
    ) -> Self {
        Self {
            handle,
            element_type,
            logical_len,
        }
    }
    pub fn descriptor(&self) -> BufferDescriptor {
        BufferDescriptor {
            element_type: self.element_type,
            logical_len: self.logical_len,
            allocation_bytes: self.handle.size(),
            byte_offset: self.handle.offset_start.unwrap_or(0),
            end_padding_bytes: self.handle.offset_end.unwrap_or(0),
        }
    }
}

impl BindingLayout {
    /// Build in a fresh context; callers cannot accidentally reuse scalar counters
    /// from a builder containing a different ABI. Values remain context-local.
    pub fn declare(
        &self,
        client: &Client,
        settings: KernelSettings,
    ) -> Result<KernelDeclaration, BindingError> {
        self.declare_impl(client, settings, false, false)
    }
    pub(crate) fn declare_selected(
        &self,
        client: &Client,
        settings: KernelSettings,
    ) -> Result<KernelDeclaration, BindingError> {
        self.declare_impl(client, settings, true, false)
    }
    pub(crate) fn declare_inputs(
        &self,
        client: &Client,
        settings: KernelSettings,
    ) -> Result<KernelDeclaration, BindingError> {
        self.declare_impl(client, settings, false, true)
    }
    fn declare_impl(
        &self,
        client: &Client,
        settings: KernelSettings,
        selected: bool,
        inputs_only: bool,
    ) -> Result<KernelDeclaration, BindingError> {
        validate_settings(self, &settings)?;
        let mut builder = KernelBuilder::new(settings);
        builder.runtime_properties(client.target_properties().clone());
        builder.device_properties(client.properties_shared());
        let mut buffers = Vec::new();
        for slot in self
            .buffers()
            .iter()
            .filter(|s| !inputs_only || s.access() == BufferAccess::ReadOnly)
        {
            let ty = if in_words(client, slot.element_type()) {
                UIntKind::U32.into()
            } else {
                slot.element_type().elem_type()
            };
            let ty = ty.to_type(builder.scope.ctx());
            buffers.push(builder.buffer(ty));
        }
        let selected = selected.then(|| {
            let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
            (builder.buffer(ty), builder.buffer(ty))
        });
        let mut parameters = Vec::new();
        let mut long_parameters = Vec::new();
        let mut parameter_validities = Vec::new();
        let mut raw_count = None;
        for slot in self.scalars() {
            let mut read = |elem: ElemType| {
                let id = builder.scalar(elem);
                let scope = &builder.scope;
                let ty = elem.to_type(scope.ctx());
                let read = ReadScalarOp::new(scope.ctx_mut(), ty, id);
                (id, scope.register_with_result(&read))
            };
            if in_words(client, slot.element_type())
                && let ScalarSource::Parameter(id) = slot.source()
            {
                let word = UIntKind::U32.into();
                let ((_, low), (_, high)) = (read(word), read(word));
                long_parameters.push((id, Words { low, high }));
                continue;
            }
            let (ordinal, value) = read(slot.element_type().elem_type());
            // Words take ordinals of U32 that the layout does not count.
            assert!(
                ordinal == slot.ordinal_within_type() || !long_parameters.is_empty(),
                "fresh builder scalar ordinal"
            );
            match slot.source() {
                ScalarSource::RowCount => raw_count = Some(value),
                ScalarSource::Parameter(id) => parameters.push((id, value)),
                ScalarSource::ParameterValidity(id) => parameter_validities.push((id, value)),
            }
        }
        let raw_count = raw_count.expect("layout always declares row_count");
        let scope = &builder.scope;
        let index_ty = ElemType::Index.to_type(scope.ctx());
        let count = scope.register_with_result(&CastOp::new(scope.ctx_mut(), index_ty, raw_count));
        Ok(KernelDeclaration {
            layout: self.clone(),
            builder,
            buffers,
            parameters,
            long_parameters,
            parameter_validities,
            client: client.clone(),
            selected,
            row_count_raw: raw_count,
            row_count: count,
        })
    }

    /// Fully validate before any thread-local launcher state is touched. Buffers
    /// follow layout order, including all write-only output slots.
    pub fn bind_device(
        &self,
        client: &Client,
        row_count: u64,
        buffers: &[DeviceBuffer],
        parameters: &Parameters,
    ) -> Result<ValidatedBindings, BindingError> {
        let descriptors: Vec<_> = buffers.iter().map(DeviceBuffer::descriptor).collect();
        let extent = self.validate_buffers(row_count, &descriptors)?;
        let scalars = self.bind_scalars(extent, parameters)?;
        for (index, buffer) in buffers.iter().enumerate() {
            if buffer.handle.service != client.service_id() {
                return Err(BindingError::ForeignDeviceBuffer { index });
            }
        }
        // Every output must have its own allocation, separate from all inputs
        // and all other outputs, including disjoint views of the same allocation.
        for slot in self
            .buffers()
            .iter()
            .filter(|slot| slot.access() == BufferAccess::WriteOnly)
        {
            let output_index = slot.index();
            let output_id = buffers[output_index].handle.memory.clone().binding().id();
            for (index, buffer) in buffers.iter().enumerate() {
                if index == output_index {
                    continue;
                }
                if buffer.handle.memory.clone().binding().id() == output_id {
                    return Err(
                        if self.buffers()[index].access() == BufferAccess::ReadOnly {
                            BindingError::AliasedOutput { input_index: index }
                        } else {
                            BindingError::AliasedOutputs {
                                first: output_index.min(index),
                                second: output_index.max(index),
                            }
                        },
                    );
                }
            }
        }
        let handles = buffers
            .iter()
            .zip(self.buffers())
            .map(|(buffer, slot)| {
                let mut handle = buffer.handle.clone();
                // Validation proved this subtraction is in range. CubeCL derives
                // metadata length from this view's bytes, not BufferArg's len field.
                handle.offset_end = Some(
                    handle.size()
                        - handle.offset_start.unwrap_or(0)
                        - self.buffer_len(slot, row_count) * slot.element_type().size_bytes(),
                );
                handle
            })
            .collect();
        Ok(ValidatedBindings {
            layout: self.clone(),
            extent,
            handles,
            scalars,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Submission {
    Empty,
    Enqueued,
}

/// Owned, normalized buffers and scalar snapshots. Registration is only exposed
/// through a consuming launch, never a partially populated KernelLauncher.
#[derive(Debug)]
pub struct ValidatedBindings {
    layout: BindingLayout,
    extent: BufferExtent,
    handles: Vec<Handle>,
    scalars: Vec<ScalarArgument>,
}

impl ValidatedBindings {
    pub fn layout(&self) -> &BindingLayout {
        &self.layout
    }
    pub fn extent(&self) -> BufferExtent {
        self.extent
    }
    pub fn scalars(&self) -> &[ScalarArgument] {
        &self.scalars
    }

    /// Register all arguments contiguously and submit. Enqueued is not successful
    /// execution: callers must check read_one/sync_buffers at completion.
    ///
    /// # Safety
    /// The kernel must implement exactly this layout, use the same settings and
    /// honor buffer access, logical lengths and synchronization rules. Metadata
    /// checks cannot prove that an arbitrary CubeKernel body obeys its ABI.
    /// Do not interleave another CubeCL launcher's registration on this thread.
    pub unsafe fn launch<K: CubeKernel>(
        self,
        client: &Client,
        settings: KernelSettings,
        kernel: K,
        count: CubeCount,
    ) -> Result<Submission, BindingError> {
        // SAFETY: forwarded caller contract; the ordinary ABI has no selection.
        unsafe { self.launch_impl(client, settings, kernel, count, None) }
    }
    /// Private selected ABI appends source indices and count. Their initialized
    /// prefix is proven by DeviceSelection, not by DeviceBuffer metadata.
    pub(crate) unsafe fn launch_selected<K: CubeKernel>(
        self,
        client: &Client,
        settings: KernelSettings,
        kernel: K,
        count: CubeCount,
        selected: (Handle, Handle),
    ) -> Result<Submission, BindingError> {
        // SAFETY: private selected emitter guards count before loading indices.
        unsafe { self.launch_impl(client, settings, kernel, count, Some(selected)) }
    }
    unsafe fn launch_impl<K: CubeKernel>(
        self,
        client: &Client,
        settings: KernelSettings,
        kernel: K,
        count: CubeCount,
        selected: Option<(Handle, Handle)>,
    ) -> Result<Submission, BindingError> {
        validate_settings(&self.layout, &settings)?;
        if let Some((indices, selected_count)) = &selected
            && (indices.service != client.service_id()
                || selected_count.service != client.service_id()
                || indices.size_in_used() != self.extent.byte_len() as u64
                || selected_count.size_in_used() != 4)
        {
            return Err(BindingError::SettingsMismatch {
                field: "selection service/range",
            });
        }
        let id = kernel.id();
        if id.address_type() != settings.address_type
            || kernel.address_type() != settings.address_type.unsigned_type()
        {
            return Err(BindingError::SettingsMismatch {
                field: "kernel address_type",
            });
        }
        if id.cube_dim() != settings.cube_dim || id.mode() != settings.execution_mode {
            return Err(BindingError::SettingsMismatch {
                field: "kernel dimensions/execution_mode",
            });
        }
        for (index, handle) in self.handles.iter().enumerate() {
            if handle.service != client.service_id() {
                return Err(BindingError::ForeignDeviceBuffer { index });
            }
        }
        if self.extent.row_count() == 0 {
            return Ok(Submission::Empty);
        }
        if !matches!(&count, CubeCount::Static(x, y, z) if *x > 0 && *y > 0 && *z > 0) {
            return Err(BindingError::SettingsMismatch {
                field: "nonempty static cube count",
            });
        }
        let mut guard = LauncherGuard(Some(KernelLauncher::new(settings)));
        let launcher = guard.0.as_mut().expect("fresh launcher");
        for (slot, handle) in self.layout.buffers().iter().zip(self.handles) {
            launcher.declare_io(match slot.access() {
                BufferAccess::ReadOnly => BufferIOAttr::ReadOnly,
                BufferAccess::WriteOnly => BufferIOAttr::WriteOnly,
            });
            // SAFETY: bind_device checked and narrowed the handle to exactly the
            // logical extent. ABI v4 has scalar F32/U32 buffers, not vector lanes.
            let len = self
                .layout
                .buffer_len(slot, u64::from(self.extent.row_count()));
            let mut size = slot.element_type().size_bytes();
            let mut len = len as usize;
            if in_words(client, slot.element_type()) {
                // The allocation holds the rest of a last word.
                len = len * size as usize / 4;
                size = 4;
            }
            let buffer = unsafe { BufferArg::from_raw_parts(handle, len) };
            launcher.register_buffer(buffer, size as usize, 1);
        }
        if let Some((indices, selected_count)) = selected {
            for (handle, len) in [
                (indices, self.extent.row_count() as usize),
                (selected_count, 1),
            ] {
                launcher.declare_io(BufferIOAttr::ReadOnly);
                // SAFETY: private initialized count and count-guarded index prefix.
                launcher.register_buffer(unsafe { BufferArg::from_raw_parts(handle, len) }, 4, 1);
            }
        }
        for scalar in self.scalars {
            scalar.register(launcher, client);
        }
        guard
            .0
            .take()
            .expect("registered launcher")
            .launch(count, kernel, client);
        Ok(Submission::Enqueued)
    }
}

pub(crate) struct LauncherGuard(pub(crate) Option<KernelLauncher>);
impl Drop for LauncherGuard {
    fn drop(&mut self) {
        if let Some(launcher) = self.0.take() {
            launcher.discard();
        }
    }
}

fn validate_settings(
    layout: &BindingLayout,
    settings: &KernelSettings,
) -> Result<(), BindingError> {
    if settings.address_type != layout.address_type() {
        return Err(BindingError::SettingsMismatch {
            field: "address_type",
        });
    }
    let dim = settings.cube_dim;
    if dim.x == 0
        || dim.y == 0
        || dim.z == 0
        || dim
            .x
            .checked_mul(dim.y)
            .and_then(|xy| xy.checked_mul(dim.z))
            .is_none()
    {
        return Err(BindingError::SettingsMismatch { field: "cube_dim" });
    }
    Ok(())
}
