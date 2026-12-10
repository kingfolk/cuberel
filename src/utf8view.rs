//! Bounded native Arrow Utf8View equality against a UTF-8 literal.
//! Upload once, reuse descriptors and payloads. SQL placement is unchanged.
use crate::{
    ExecutionError, Executor, NullableBool, ResourceEstimate,
    cubecl_abi::LauncherGuard,
    input_bytes,
    ir_support::{branch, builtin, load, store, uint, while_loop},
    kernel_key::WithSettings,
};
use arrow_array::{Array, StringViewArray};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            bitwise::{BitwiseAndOp, ShiftRightOp},
            branch::ReturnOp,
            cmp::{IEqualOp, ULessThanOp},
            general::{BoolAndOp, CastOp, ReadScalarOp},
            math::{IAddOp, IMulOp},
            memory::{LoadOp, StoreOp},
        },
        pliron::{op::Op, operation::verify_operation, value::Value},
    },
    prelude::{
        BufferArg, BufferIOAttr, Client, CubeCount, CubeKernel, ElemType, KernelBuilder,
        KernelDefinition, KernelId, KernelLauncher, KernelMetadata, KernelSettings, Scope,
    },
    server::Handle,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Immutable device snapshot, owned independently of the Arrow source.
/// At most eight data buffers; unsupported layouts fail before any upload.
#[derive(Clone)]
pub struct DeviceUtf8ViewColumn {
    client: Client,
    rows: u32,
    bytes: u64,
    views: Option<Handle>,
    validity: Option<Handle>,
    data: Vec<Handle>,
}
impl DeviceUtf8ViewColumn {
    pub fn len(&self) -> usize {
        self.rows as usize
    }
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }
    pub fn device_bytes(&self) -> u64 {
        self.bytes
    }
}
fn unsupported(reason: &'static str) -> ExecutionError {
    ExecutionError::UnsupportedDevice { reason }
}
fn padded_len(n: usize) -> Result<usize, ExecutionError> {
    n.max(1)
        .checked_next_multiple_of(4)
        .ok_or_else(|| unsupported("Utf8View buffer size overflow"))
}
fn payload(bytes: &[u8]) -> cubecl::bytes::Bytes {
    let mut padded = vec![0u8; padded_len(bytes.len()).expect("validated payload")];
    padded[..bytes.len()].copy_from_slice(bytes);
    let words: Vec<u32> = padded
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    input_bytes::words(&words)
}
impl Executor {
    /// Upload Arrow's 16-byte descriptors, dense NULL flags and data buffers.
    /// Long data stays in its original buffer/offset coordinate space. No host
    /// pointers cross the device boundary; padding only makes byte loads bounded.
    pub fn upload_utf8_view(
        &self,
        input: &StringViewArray,
    ) -> Result<DeviceUtf8ViewColumn, ExecutionError> {
        let rows = u32::try_from(input.len()).map_err(|_| unsupported("too many Utf8View rows"))?;
        if rows > u32::MAX / 4 {
            return Err(unsupported("Utf8View descriptor index overflow"));
        }
        if input.data_buffers().len() > 8
            || input.data_buffers().len() as u64 + 5
                > u64::from(self.client.properties().hardware.max_bindings)
        {
            return Err(unsupported(
                "Utf8View equality exceeds data buffer bindings",
            ));
        }
        let blocks = rows.div_ceil(self.cube_size());
        if blocks > self.client.properties().hardware.max_cube_count.0 {
            return Err(unsupported("Utf8View grid exceeds device limit"));
        }
        let mut sizes = vec![input.len() * 16, input.len() * 4];
        for b in input.data_buffers() {
            if b.len() > u32::MAX as usize {
                return Err(unsupported("Utf8View data buffer exceeds U32 offsets"));
            }
            sizes.push(padded_len(b.len())?);
        }
        let bytes = if rows == 0 {
            0
        } else {
            sizes.iter().try_fold(0u64, |sum, &size| {
                if size as u64 > self.client.properties().memory.max_page_size {
                    return Err(unsupported("Utf8View plane exceeds device page"));
                }
                sum.checked_add(size as u64)
                    .ok_or_else(|| unsupported("Utf8View byte estimate overflow"))
            })?
        };
        self.enforce(ResourceEstimate {
            input_bytes: bytes,
            device_bytes: bytes,
            retained_bytes: bytes,
            output_rows: u64::from(rows),
            stages: u64::from(rows != 0),
            ..ResourceEstimate::default()
        })?;
        if rows == 0 {
            return Ok(DeviceUtf8ViewColumn {
                client: self.client.clone(),
                rows,
                bytes,
                views: None,
                validity: None,
                data: vec![],
            });
        }
        let descriptors: Vec<u32> = input
            .views()
            .iter()
            .flat_map(|&v| {
                [
                    v as u32,
                    (v >> 32) as u32,
                    (v >> 64) as u32,
                    (v >> 96) as u32,
                ]
            })
            .collect();
        let flags: Vec<u32> = (0..input.len())
            .map(|i| u32::from(input.is_valid(i)))
            .collect();
        Ok(DeviceUtf8ViewColumn {
            client: self.client.clone(),
            rows,
            bytes,
            views: Some(self.upload_owned_bytes(input_bytes::words(&descriptors))),
            validity: Some(self.upload_owned_bytes(input_bytes::words(&flags))),
            data: input
                .data_buffers()
                .iter()
                .map(|b| self.upload_owned_bytes(payload(b.as_slice())))
                .collect(),
        })
    }
    /// Exact byte equality (no collation), preserving SQL NULL. This completes
    /// and reads the two output planes; repeated calls reuse the uploaded input.
    /// Length and prefix reject long rows before payload loads. Short literals
    /// compare three masked inline words without any payload binding or access.
    pub fn equal_utf8_view(
        &self,
        input: &DeviceUtf8ViewColumn,
        literal: &str,
    ) -> Result<NullableBool, ExecutionError> {
        if input.client.service_id() != self.client.service_id() {
            return Err(ExecutionError::ForeignDeviceBatch);
        }
        let len = u32::try_from(literal.len())
            .map_err(|_| unsupported("Utf8View literal exceeds U32 length"))?;
        if len > u32::MAX - 4 {
            return Err(unsupported("Utf8View literal byte index overflow"));
        }
        if input.rows == 0 {
            return Ok(NullableBool::new(vec![], vec![]));
        }
        if input.rows.div_ceil(self.cube_size())
            > self.client.properties().hardware.max_cube_count.0
        {
            return Err(unsupported("Utf8View equality grid exceeds device limit"));
        }
        let short = len <= 12;
        let literal_size = if short {
            28
        } else {
            padded_len(literal.len())?
                .checked_add(4)
                .ok_or_else(|| unsupported("Utf8View literal size overflow"))?
        };
        if literal_size as u64 > self.client.properties().memory.max_page_size {
            return Err(unsupported("Utf8View literal exceeds device page"));
        }
        let scratch = self.scratch_layout(&[input.rows as usize * 4; 2])?;
        let bytes = crate::budget::add(input.bytes, scratch.bytes, "Utf8View equality")?;
        let bytes = crate::budget::add(bytes, literal_size as u64, "Utf8View literal")?;
        self.enforce(ResourceEstimate {
            input_bytes: input.bytes,
            device_bytes: bytes,
            retained_bytes: bytes,
            output_rows: u64::from(input.rows),
            stages: 1,
            ..ResourceEstimate::default()
        })?;
        let mut words = vec![0u32; literal_size / 4];
        words[0] = len;
        for (i, &b) in literal.as_bytes().iter().enumerate() {
            words[1 + i / 4] |= u32::from(b) << (8 * (i % 4));
        }
        if short {
            for i in 0..12 {
                if i < literal.len() {
                    words[4 + i / 4] |= 255 << (8 * (i % 4));
                }
            }
        }
        let literal = self.upload_owned_bytes(input_bytes::words(&words));
        let [values, valid]: [Handle; 2] =
            scratch.allocate(self).try_into().expect("two bool planes");
        let mut buffers = vec![
            input.views.clone().expect("nonempty"),
            input.validity.clone().expect("nonempty"),
            literal,
        ];
        if !short {
            buffers.extend(input.data.iter().cloned());
        }
        let mut bindings: Vec<_> = buffers
            .into_iter()
            .map(|h| (h, BufferIOAttr::ReadOnly))
            .collect();
        bindings.extend([
            (values.clone(), BufferIOAttr::WriteOnly),
            (valid.clone(), BufferIOAttr::WriteOnly),
        ]);
        StringEqualKernel {
            short,
            buffers: if short { 0 } else { input.data.len() },
            client: self.client.clone(),
            settings: self.settings(),
            definitions: self.define_count.clone(),
        }
        .launch(&bindings, input.rows);
        self.counters.launches.fetch_add(1, Ordering::Relaxed);
        // Retain inputs and both output siblings through checked completion/readback.
        crate::completion::synchronize(&self.client, &[values.clone(), valid.clone()])?;
        let values = self
            .counters
            .read(&self.client, values, input.rows as usize * 4)?;
        let valid = self
            .counters
            .read(&self.client, valid, input.rows as usize * 4)?;
        let decode = |b: &[u8]| {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_ne_bytes(*w))
                .collect()
        };
        Ok(NullableBool::new(decode(&values), decode(&valid)))
    }
}
struct StringEqualKernel {
    short: bool,
    buffers: usize,
    client: Client,
    settings: KernelSettings,
    definitions: Arc<AtomicUsize>,
}
impl StringEqualKernel {
    fn launch(self, buffers: &[(Handle, BufferIOAttr)], rows: u32) {
        let client = self.client.clone();
        let settings = self.settings.clone();
        let mut guard = LauncherGuard(Some(KernelLauncher::new(settings.clone())));
        let launcher = guard.0.as_mut().expect("launcher");
        for (handle, attr) in buffers {
            assert_eq!(handle.service, client.service_id());
            launcher.declare_io(*attr);
            // SAFETY: descriptors/validity have `rows`, payloads are padded to
            // U32 words. Safe Arrow views prove every referenced byte's bounds.
            launcher.register_buffer(
                unsafe {
                    BufferArg::from_raw_parts(handle.clone(), handle.size_in_used() as usize / 4)
                },
                4,
                1,
            );
        }
        launcher.register_scalar(rows);
        guard.0.take().expect("launcher").launch(
            CubeCount::Static(rows.div_ceil(settings.cube_dim.x), 1, 1),
            self,
            &client,
        );
    }
}
impl KernelMetadata for StringEqualKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "arrow-utf8-view-eq",
                self.short,
                self.buffers,
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .with_settings(&self.settings)
    }
    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}
fn add(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IAddOp::new(s.ctx_mut(), a, b))
}
fn mul(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IMulOp::new(s.ctx_mut(), a, b))
}
fn eq(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IEqualOp::new(s.ctx_mut(), a, b))
}
fn and(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&BoolAndOp::new(s.ctx_mut(), a, b))
}
fn bits(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), a, b))
}
fn get(s: &Scope, v: Value) -> Value {
    s.register_with_result(&LoadOp::new(s.ctx_mut(), v))
}
fn set(s: &Scope, v: Value, x: Value) {
    s.register(&StoreOp::new(s.ctx_mut(), v, x));
}
fn local(s: &Scope, x: Value) -> Value {
    let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    let v = s.create_local_mut(ty, None);
    set(s, v, x);
    v
}
fn byte(s: &Scope, buffer: Value, at: Value) -> Value {
    let two = uint(s, 2);
    let index = s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), at, two));
    let word = load(s, buffer, index);
    let three = uint(s, 3);
    let shift = bits(s, at, three);
    let eight = uint(s, 8);
    let shift = mul(s, shift, eight);
    let b = s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), word, shift));
    let mask = uint(s, 255);
    bits(s, b, mask)
}
impl CubeKernel for StringEqualKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut b = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_utf8_view_eq")),
        );
        b.runtime_properties(self.client.target_properties().clone());
        b.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(b.scope.ctx());
        let views = b.buffer(ty);
        let flags = b.buffer(ty);
        let literal = b.buffer(ty);
        let data: Vec<_> = (0..self.buffers).map(|_| b.buffer(ty)).collect();
        let out = b.buffer(ty);
        let validity = b.buffer(ty);
        let rows = b.scalar(UIntKind::U32.into());
        let s = &b.scope;
        let rows = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, rows));
        let r = builtin(s, Builtin::AbsolutePos);
        let inside = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), r, rows));
        branch(s, inside, |s| {
            let zero = uint(s, 0);
            let one = uint(s, 1);
            store(s, out, r, zero);
            let valid = load(s, flags, r);
            store(s, validity, r, valid);
            let valid = eq(s, valid, one);
            branch(s, valid, |s| {
                let four = uint(s, 4);
                let base = mul(s, r, four);
                let n = load(s, views, base);
                let len = load(s, literal, zero);
                let same = eq(s, n, len);
                branch(s, same, |s| {
                    if self.short {
                        let mut same = eq(s, zero, zero);
                        for k in 1..=3 {
                            let k = uint(s, k);
                            let index = add(s, base, k);
                            let v = load(s, views, index);
                            let l = load(s, literal, k);
                            let three = uint(s, 3);
                            let m = add(s, k, three);
                            let mask = load(s, literal, m);
                            let v = bits(s, v, mask);
                            same = and(s, same, eq(s, v, l));
                        }
                        let result = s.register_with_result(&CastOp::new(s.ctx_mut(), ty, same));
                        store(s, out, r, result);
                    } else {
                        let at = add(s, base, one);
                        let prefix = load(s, views, at);
                        let expected = load(s, literal, one);
                        let same = eq(s, prefix, expected);
                        branch(s, same, |s| {
                            let two = uint(s, 2);
                            let three = uint(s, 3);
                            let a = add(s, base, two);
                            let buffer = load(s, views, a);
                            let a = add(s, base, three);
                            let offset = load(s, views, a);
                            for (index, &plane) in data.iter().enumerate() {
                                let index = uint(s, index as u32);
                                let chosen = eq(s, buffer, index);
                                branch(s, chosen, |s| {
                                    let same = local(s, one);
                                    let cursor = local(s, four);
                                    while_loop(
                                        s,
                                        |s| {
                                            let k = get(s, cursor);
                                            let more = s.register_with_result(&ULessThanOp::new(
                                                s.ctx_mut(),
                                                k,
                                                len,
                                            ));
                                            let equal = eq(s, get(s, same), one);
                                            and(s, more, equal)
                                        },
                                        |s| {
                                            let k = get(s, cursor);
                                            let at = add(s, offset, k);
                                            let x = byte(s, plane, at);
                                            let at = add(s, k, four);
                                            let y = byte(s, literal, at);
                                            let equal = eq(s, x, y);
                                            let value = s.register_with_result(&CastOp::new(
                                                s.ctx_mut(),
                                                ty,
                                                equal,
                                            ));
                                            set(s, same, value);
                                            let next = add(s, k, one);
                                            set(s, cursor, next);
                                        },
                                    );
                                    let result = get(s, same);
                                    store(s, out, r, result);
                                });
                            }
                        });
                    }
                });
            });
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("valid string equality IR");
        b.build()
    }
}
