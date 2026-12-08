//! Device hash-table kernels for grouped aggregation.
//!
//! The table is open addressing with linear probing over `capacity` (a power
//! of two) key slots. Every key word starts as [`EMPTY`]; a row claims a slot
//! with one compare-exchange and never waits on another lane, because a key,
//! once written, never changes. The key whose bits equal `EMPTY` (-1) and the
//! NULL key bypass probing and use the fixed slots `capacity` and
//! `capacity + 1`.
//!
//! Group states are stored slot-major: slot `s` owns `stride` consecutive
//! words starting at `s * stride`, so one row's updates touch one or two cache
//! lines. Word 0 is the slot's row count (COUNT(*)); see [`GroupLayout`] for
//! the rest. MIN/MAX words hold the I32 bits with the sign bit flipped, which
//! makes unsigned atomic min/max order them as signed values.
use crate::{
    cubecl_abi::LauncherGuard,
    ir_support::{branch, builtin, load, ptr, uint, while_loop},
};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            atomic::{AtomicCompareExchangeWeakOp, AtomicIAddOp, AtomicUMaxOp, AtomicUMinOp},
            bitwise::{BitwiseAndOp, BitwiseXorOp, ShiftRightOp},
            branch::ReturnOp,
            cmp::{IEqualOp, INotEqualOp, UGreaterThanOp, ULessThanOp},
            general::{BoolAndOp, BoolOrOp, CastOp, ReadScalarOp, SelectOp},
            math::{IAddOp, IMulOp, ISubOp, URemOp},
            memory::{LoadOp, StoreOp},
        },
        pliron::{op::Op, operation::verify_operation, value::Value},
        types::AtomicType,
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

/// Unclaimed key word. Also the bit pattern of I32 -1, which uses its own slot.
pub(crate) const EMPTY: u32 = u32::MAX;
/// Signed-to-unsigned order flip for MIN/MAX words.
pub(crate) const SIGN: u32 = 0x8000_0000;
/// Control words: claimed hash slots, probe overflow flag.
pub(crate) const CONTROL_WORDS: usize = 4;
pub(crate) const CONTROL_GROUPS: usize = 0;
pub(crate) const CONTROL_OVERFLOW: usize = 1;

/// One state update applied to valid argument values; offsets are words
/// within a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GroupOp {
    /// Two words, low then high, of an exact wrapping I64 sum.
    SumI64 {
        low: u32,
    },
    MinI32 {
        word: u32,
    },
    MaxI32 {
        word: u32,
    },
}
impl GroupOp {
    pub(crate) fn words(self) -> u32 {
        match self {
            Self::SumI64 { .. } => 2,
            Self::MinI32 { .. } | Self::MaxI32 { .. } => 1,
        }
    }
}

/// One distinct evaluated argument expression and the state it feeds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GroupArgument {
    pub(crate) nullable: bool,
    /// Valid-row count word, present when some aggregate needs it and the
    /// argument is nullable (otherwise the count is the row count, word 0).
    pub(crate) count: Option<u32>,
    pub(crate) ops: Vec<GroupOp>,
}
impl GroupArgument {
    pub(crate) fn reads_values(&self) -> bool {
        !self.ops.is_empty()
    }
    pub(crate) fn reads_validity(&self) -> bool {
        self.nullable && (self.count.is_some() || self.reads_values())
    }
    pub(crate) fn input_planes(&self) -> usize {
        usize::from(self.reads_values()) + usize::from(self.reads_validity())
    }
}

/// Words per slot and the arguments that update them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GroupLayout {
    pub(crate) stride: u32,
    pub(crate) arguments: Vec<GroupArgument>,
}
impl GroupLayout {
    /// Initial value of each word in a slot.
    pub(crate) fn init(&self) -> Vec<u32> {
        let mut words = vec![0; self.stride as usize];
        for argument in &self.arguments {
            for op in &argument.ops {
                match *op {
                    GroupOp::MinI32 { word } => words[word as usize] = i32::MAX as u32 ^ SIGN,
                    GroupOp::MaxI32 { word } => words[word as usize] = i32::MIN as u32 ^ SIGN,
                    GroupOp::SumI64 { .. } => {}
                }
            }
        }
        words
    }
    /// Kernel buffers: key values, key validity, selected count, control,
    /// keys, states, then every argument's inputs.
    pub(crate) fn buffer_count(&self) -> usize {
        6 + self
            .arguments
            .iter()
            .map(GroupArgument::input_planes)
            .sum::<usize>()
    }
}

/// Fills each buffer's first `len` words with a repeating pattern: word `i`
/// receives `pattern[i % pattern.len()]`.
pub(crate) struct GroupInitKernel {
    patterns: Vec<Vec<u32>>,
    client: Client,
    settings: KernelSettings,
    definitions: Arc<AtomicUsize>,
}
impl GroupInitKernel {
    pub(crate) fn new(
        patterns: Vec<Vec<u32>>,
        client: Client,
        settings: KernelSettings,
        definitions: Arc<AtomicUsize>,
    ) -> Self {
        assert!(patterns.iter().all(|p| !p.is_empty()));
        Self {
            patterns,
            client,
            settings,
            definitions,
        }
    }
    /// `planes` pairs each output plane with its word length.
    pub(crate) fn launch(self, planes: &[(Handle, u32)]) {
        assert_eq!(planes.len(), self.patterns.len());
        let longest = planes.iter().map(|&(_, len)| len).max().unwrap_or(0);
        let mut guard = LauncherGuard(Some(KernelLauncher::new(self.settings.clone())));
        let launcher = guard.0.as_mut().expect("fresh launcher");
        for (handle, _) in planes {
            assert_eq!(handle.service, self.client.service_id());
            launcher.declare_io(BufferIOAttr::WriteOnly);
            // SAFETY: the planner allocates every plane with at least `len` U32 words.
            launcher.register_buffer(
                unsafe {
                    BufferArg::from_raw_parts(handle.clone(), handle.size_in_used() as usize / 4)
                },
                4,
            );
        }
        for &(_, len) in planes {
            launcher.register_scalar(len);
        }
        let client = self.client.clone();
        let blocks = longest.div_ceil(self.settings.cube_dim.x).max(1);
        guard.0.take().expect("registered launcher").launch(
            CubeCount::Static(blocks, 1, 1),
            self,
            &client,
        );
    }
}
impl KernelMetadata for GroupInitKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info((
                2u32,
                self.patterns.clone(),
                self.settings.clone(),
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .cube_dim(self.settings.cube_dim)
            .address_type(self.settings.address_type)
            .mode(self.settings.execution_mode)
    }
    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}
impl CubeKernel for GroupInitKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_init")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let buffers: Vec<_> = self.patterns.iter().map(|_| builder.buffer(ty)).collect();
        let lengths: Vec<_> = self
            .patterns
            .iter()
            .map(|_| builder.scalar(UIntKind::U32.into()))
            .collect();
        let s = &builder.scope;
        let gid = builtin(s, Builtin::AbsolutePos);
        for ((&buffer, &ordinal), pattern) in buffers.iter().zip(&lengths).zip(&self.patterns) {
            let len = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, ordinal));
            let inside = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), gid, len));
            branch(s, inside, |body| {
                let mut value = uint(body, pattern[0]);
                if pattern.len() > 1 {
                    let period = uint(body, pattern.len() as u32);
                    let phase =
                        body.register_with_result(&URemOp::new(body.ctx_mut(), gid, period));
                    for (i, &word) in pattern.iter().enumerate().skip(1) {
                        if word == pattern[0] {
                            continue;
                        }
                        let at = uint(body, i as u32);
                        let here =
                            body.register_with_result(&IEqualOp::new(body.ctx_mut(), phase, at));
                        let word = uint(body, word);
                        value = body.register_with_result(&SelectOp::new(
                            body.ctx_mut(),
                            here,
                            word,
                            value,
                        ));
                    }
                }
                let p = ptr(body, buffer, gid);
                body.register(&StoreOp::new(body.ctx_mut(), p, value));
            });
        }
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx()).expect("invalid group init IR");
        builder.build()
    }
}

/// One lane per input row: find or claim the row's group slot, then update
/// the slot's state words with relaxed atomics.
///
/// Private ABI, in order: key values, key validity (or a read-only dummy),
/// selected count (or a dummy), control, keys, states; then per argument its
/// values (if read) and validity (if read). Scalars: logical input rows,
/// capacity.
pub(crate) struct GroupAccumulateKernel {
    layout: GroupLayout,
    key_nullable: bool,
    selected: bool,
    client: Client,
    settings: KernelSettings,
    definitions: Arc<AtomicUsize>,
}
impl GroupAccumulateKernel {
    pub(crate) fn new(
        layout: GroupLayout,
        key_nullable: bool,
        selected: bool,
        client: Client,
        settings: KernelSettings,
        definitions: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            layout,
            key_nullable,
            selected,
            client,
            settings,
            definitions,
        }
    }
    fn io(&self) -> Vec<BufferIOAttr> {
        let mut io = vec![BufferIOAttr::ReadOnly; 3];
        io.extend([BufferIOAttr::ReadWrite; 3]);
        io.resize(self.layout.buffer_count(), BufferIOAttr::ReadOnly);
        io
    }
    pub(crate) fn launch(self, rows: u32, capacity: u32, buffers: &[Handle]) {
        let io = self.io();
        assert_eq!(buffers.len(), io.len());
        assert!(capacity.is_power_of_two());
        let mut guard = LauncherGuard(Some(KernelLauncher::new(self.settings.clone())));
        let launcher = guard.0.as_mut().expect("fresh launcher");
        for (handle, &attr) in buffers.iter().zip(&io) {
            assert_eq!(handle.service, self.client.service_id());
            launcher.declare_io(attr);
            // SAFETY: inputs hold `rows` initialized words (selected reads are
            // count-guarded); keys hold `capacity` and states
            // `(capacity + 2) * stride` words initialized by the init kernel;
            // control holds CONTROL_WORDS.
            launcher.register_buffer(
                unsafe {
                    BufferArg::from_raw_parts(handle.clone(), handle.size_in_used() as usize / 4)
                },
                4,
            );
        }
        launcher.register_scalar(rows);
        launcher.register_scalar(capacity);
        let client = self.client.clone();
        let blocks = rows.div_ceil(self.settings.cube_dim.x);
        guard.0.take().expect("registered launcher").launch(
            CubeCount::Static(blocks, 1, 1),
            self,
            &client,
        );
    }
}
impl KernelMetadata for GroupAccumulateKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info((
                2u32,
                "open-addressing-linear-probe-fmix32;slot-major;sum-i64-carry-words-v2",
                self.layout.clone(),
                self.key_nullable,
                self.selected,
                self.settings.clone(),
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .cube_dim(self.settings.cube_dim)
            .address_type(self.settings.address_type)
            .mode(self.settings.execution_mode)
    }
    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}

fn atomic_add(s: &Scope, buffer: Value, index: Value, value: Value) -> Value {
    let p = ptr(s, buffer, index);
    s.register_with_result(&AtomicIAddOp::new(s.ctx_mut(), p, value))
}

fn add(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IAddOp::new(s.ctx_mut(), a, b))
}

/// murmur3 fmix32: a cheap full-avalanche 32-bit mix.
fn fmix32(s: &Scope, key: Value) -> Value {
    let mut h = key;
    for (shift, multiply) in [(16, Some(0x85eb_ca6b)), (13, Some(0xc2b2_ae35)), (16, None)] {
        let k = uint(s, shift);
        let shifted = s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), h, k));
        h = s.register_with_result(&BitwiseXorOp::new(s.ctx_mut(), h, shifted));
        if let Some(m) = multiply {
            let m = uint(s, m);
            h = s.register_with_result(&IMulOp::new(s.ctx_mut(), h, m));
        }
    }
    h
}

impl GroupAccumulateKernel {
    /// Leaves the row's slot in `slot_var`, or `EMPTY` when the probe found no
    /// room (the table is full).
    fn find_slot(
        &self,
        s: &Scope,
        (keys, control): (Value, Value),
        key: Value,
        valid_key: Option<Value>,
        capacity: Value,
        slot_var: Value,
    ) {
        let u32_ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
        let one = uint(s, 1);
        let null_slot = add(s, capacity, one);
        let empty = uint(s, EMPTY);
        let is_empty_key = s.register_with_result(&IEqualOp::new(s.ctx_mut(), key, empty));
        // NULL keys (any value bits) take `capacity + 1`; a valid -1 takes
        // `capacity`. Hashed keys overwrite this below.
        let special = match valid_key {
            Some(valid_key) => {
                let valid_empty =
                    s.register_with_result(&BoolAndOp::new(s.ctx_mut(), valid_key, is_empty_key));
                s.register_with_result(&SelectOp::new(
                    s.ctx_mut(),
                    valid_empty,
                    capacity,
                    null_slot,
                ))
            }
            None => capacity,
        };
        s.register(&StoreOp::new(s.ctx_mut(), slot_var, special));
        let not_empty_key = s.register_with_result(&INotEqualOp::new(s.ctx_mut(), key, empty));
        let hashed = match valid_key {
            Some(valid_key) => {
                s.register_with_result(&BoolAndOp::new(s.ctx_mut(), valid_key, not_empty_key))
            }
            None => not_empty_key,
        };
        branch(s, hashed, |probe| {
            let none = uint(probe, EMPTY);
            probe.register(&StoreOp::new(probe.ctx_mut(), slot_var, none));
            let one = uint(probe, 1);
            let mask = probe.register_with_result(&ISubOp::new(probe.ctx_mut(), capacity, one));
            let start = fmix32(probe, key);
            let start =
                probe.register_with_result(&BitwiseAndOp::new(probe.ctx_mut(), start, mask));
            let h_var = probe.create_local_mut(u32_ty, None);
            probe.register(&StoreOp::new(probe.ctx_mut(), h_var, start));
            let n_var = probe.create_local_mut(u32_ty, None);
            let z = uint(probe, 0);
            probe.register(&StoreOp::new(probe.ctx_mut(), n_var, z));
            while_loop(
                probe,
                |head| {
                    let slot = head.register_with_result(&LoadOp::new(head.ctx_mut(), slot_var));
                    let none = uint(head, EMPTY);
                    let missing =
                        head.register_with_result(&IEqualOp::new(head.ctx_mut(), slot, none));
                    let n = head.register_with_result(&LoadOp::new(head.ctx_mut(), n_var));
                    let more =
                        head.register_with_result(&ULessThanOp::new(head.ctx_mut(), n, capacity));
                    head.register_with_result(&BoolAndOp::new(head.ctx_mut(), missing, more))
                },
                |step| {
                    let h = step.register_with_result(&LoadOp::new(step.ctx_mut(), h_var));
                    let empty = uint(step, EMPTY);
                    let p = ptr(step, keys, h);
                    let old = step.register_with_result(&AtomicCompareExchangeWeakOp::new(
                        step.ctx_mut(),
                        p,
                        empty,
                        key,
                    ));
                    let claimed =
                        step.register_with_result(&IEqualOp::new(step.ctx_mut(), old, empty));
                    let same = step.register_with_result(&IEqualOp::new(step.ctx_mut(), old, key));
                    let found =
                        step.register_with_result(&BoolOrOp::new(step.ctx_mut(), claimed, same));
                    branch(step, claimed, |claim| {
                        let index = uint(claim, CONTROL_GROUPS as u32);
                        let one = uint(claim, 1);
                        atomic_add(claim, control, index, one);
                    });
                    let none = uint(step, EMPTY);
                    let slot =
                        step.register_with_result(&SelectOp::new(step.ctx_mut(), found, h, none));
                    step.register(&StoreOp::new(step.ctx_mut(), slot_var, slot));
                    let one = uint(step, 1);
                    let next = add(step, h, one);
                    let next =
                        step.register_with_result(&BitwiseAndOp::new(step.ctx_mut(), next, mask));
                    step.register(&StoreOp::new(step.ctx_mut(), h_var, next));
                    let n = step.register_with_result(&LoadOp::new(step.ctx_mut(), n_var));
                    let n = add(step, n, one);
                    step.register(&StoreOp::new(step.ctx_mut(), n_var, n));
                },
            );
        });
    }

    fn apply(s: &Scope, states: Value, base: Value, op: GroupOp, value: Value) {
        match op {
            GroupOp::SumI64 { low } => {
                let low_index = uint(s, low);
                let low_index = add(s, base, low_index);
                let old = atomic_add(s, states, low_index, value);
                let sum = add(s, old, value);
                let carry = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), sum, old));
                let u32_ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
                let carry = s.register_with_result(&CastOp::new(s.ctx_mut(), u32_ty, carry));
                let sign = uint(s, 0x7fff_ffff);
                let negative =
                    s.register_with_result(&UGreaterThanOp::new(s.ctx_mut(), value, sign));
                let ones = uint(s, u32::MAX);
                let z = uint(s, 0);
                let extension =
                    s.register_with_result(&SelectOp::new(s.ctx_mut(), negative, ones, z));
                let high = add(s, extension, carry);
                let high_index = uint(s, low + 1);
                let high_index = add(s, base, high_index);
                atomic_add(s, states, high_index, high);
            }
            GroupOp::MinI32 { word } | GroupOp::MaxI32 { word } => {
                let flip = uint(s, SIGN);
                let ordered = s.register_with_result(&BitwiseXorOp::new(s.ctx_mut(), value, flip));
                let index = uint(s, word);
                let index = add(s, base, index);
                let p = ptr(s, states, index);
                if matches!(op, GroupOp::MinI32 { .. }) {
                    s.register_with_result(&AtomicUMinOp::new(s.ctx_mut(), p, ordered));
                } else {
                    s.register_with_result(&AtomicUMaxOp::new(s.ctx_mut(), p, ordered));
                }
            }
        }
    }
}

impl CubeKernel for GroupAccumulateKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_accumulate")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let atomic = AtomicType::get(builder.scope.ctx_mut(), ty).into();
        let key_values = builder.buffer(ty);
        let key_validity = builder.buffer(ty);
        let selected_count = builder.buffer(ty);
        let control = builder.buffer(atomic);
        let keys = builder.buffer(atomic);
        let states = builder.buffer(atomic);
        let inputs: Vec<(Option<Value>, Option<Value>)> = self
            .layout
            .arguments
            .iter()
            .map(|argument| {
                (
                    argument.reads_values().then(|| builder.buffer(ty)),
                    argument.reads_validity().then(|| builder.buffer(ty)),
                )
            })
            .collect();
        let rows_ordinal = builder.scalar(UIntKind::U32.into());
        let capacity_ordinal = builder.scalar(UIntKind::U32.into());
        let s = &builder.scope;
        let rows = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, rows_ordinal));
        let capacity =
            s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, capacity_ordinal));
        let gid = builtin(s, Builtin::AbsolutePos);
        let zero = uint(s, 0);
        let in_range = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), gid, rows));
        let slot_var = s.create_local_mut(ty, None);
        let none = uint(s, EMPTY);
        s.register(&StoreOp::new(s.ctx_mut(), slot_var, none));
        // Lanes past the logical rows (or the selected count) touch nothing.
        let body = |active: &Scope| {
            let key = load(active, key_values, gid);
            let valid_key = self.key_nullable.then(|| {
                let v = load(active, key_validity, gid);
                let z = uint(active, 0);
                active.register_with_result(&INotEqualOp::new(active.ctx_mut(), v, z))
            });
            self.find_slot(active, (keys, control), key, valid_key, capacity, slot_var);
            let slot = active.register_with_result(&LoadOp::new(active.ctx_mut(), slot_var));
            let none = uint(active, EMPTY);
            let lost = active.register_with_result(&IEqualOp::new(active.ctx_mut(), slot, none));
            branch(active, lost, |lost| {
                let index = uint(lost, CONTROL_OVERFLOW as u32);
                let one = uint(lost, 1);
                atomic_add(lost, control, index, one);
            });
            let placed =
                active.register_with_result(&INotEqualOp::new(active.ctx_mut(), slot, none));
            branch(active, placed, |row| {
                let stride = uint(row, self.layout.stride);
                let base = row.register_with_result(&IMulOp::new(row.ctx_mut(), slot, stride));
                let one = uint(row, 1);
                atomic_add(row, states, base, one);
                for (argument, &(values, validity)) in self.layout.arguments.iter().zip(&inputs) {
                    let update = |update: &Scope| {
                        if let Some(count) = argument.count {
                            let index = uint(update, count);
                            let index = add(update, base, index);
                            let one = uint(update, 1);
                            atomic_add(update, states, index, one);
                        }
                        if let Some(values) = values {
                            let value = load(update, values, gid);
                            for &op in &argument.ops {
                                Self::apply(update, states, base, op, value);
                            }
                        }
                    };
                    match validity {
                        Some(validity) => {
                            let v = load(row, validity, gid);
                            let z = uint(row, 0);
                            let valid =
                                row.register_with_result(&INotEqualOp::new(row.ctx_mut(), v, z));
                            branch(row, valid, update);
                        }
                        None => update(row),
                    }
                }
            });
        };
        if self.selected {
            branch(s, in_range, |s| {
                let count = load(s, selected_count, zero);
                let active = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), gid, count));
                branch(s, active, body);
            });
        } else {
            branch(s, in_range, body);
        }
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid group accumulate IR");
        builder.build()
    }
}
