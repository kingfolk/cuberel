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
use crate::kernel_key::WithSettings;
use crate::{
    ExprId, KernelProgram,
    abi::{BindingLayout, BufferAccess, ScalarArgument},
    cubecl_abi::{KernelDeclaration, LauncherGuard},
    emitter::{ExpressionKernel, emit_scalar},
    ir_support::{barrier, branch, builtin, load, ptr, range_loop, store, uint, while_loop},
};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            atomic::{
                AtomicCompareExchangeWeakOp, AtomicIAddOp, AtomicLoadOp, AtomicStoreOp,
                AtomicUMaxOp, AtomicUMinOp,
            },
            bitwise::{BitwiseAndOp, BitwiseXorOp, ShiftRightOp},
            branch::ReturnOp,
            cmp::{IEqualOp, INotEqualOp, UGreaterThanOp, ULessThanOp},
            general::{BoolAndOp, BoolOrOp, CastOp, ReadScalarOp, ReinterpretCastOp, SelectOp},
            math::{IAddOp, IMulOp, ISubOp, URemOp},
            memory::{LoadOp, StoreOp},
        },
        pliron::{op::Op, operation::verify_operation, value::Value},
        types::{ArrayType, AtomicType},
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
                1,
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
            .with_info((
                2u32,
                self.patterns.clone(),
                self.settings.clone(),
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .with_settings(&self.settings)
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
        builder.device_properties(self.client.properties_shared());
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

/// Threadgroup pre-aggregation (GB3). Each cube owns `tiles` consecutive row
/// tiles of `cube_dim` rows and accumulates them into a private shared-memory
/// table of `slots` hashed slots plus the two fixed slots, then merges every
/// non-empty local slot into the global table once. A row whose key finds no
/// local room within [`LOCAL_PROBES`] probes updates the global table
/// directly, so the local table only changes how many global atomics run,
/// never the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LocalPlan {
    /// Hashed local slots, a power of two.
    pub(crate) slots: u32,
    /// Row tiles per cube.
    pub(crate) tiles: u32,
}
impl LocalPlan {
    /// Shared memory of the local keys and states.
    pub(crate) fn shared_bytes(self, stride: u32) -> u64 {
        (u64::from(self.slots) + u64::from(self.slots + 2) * u64::from(stride)) * 4
    }
    pub(crate) fn rows_per_cube(self, cube: u32) -> u32 {
        cube * self.tiles
    }
}

/// Local probe bound: past it a row goes to the global table.
pub(crate) const LOCAL_PROBES: u32 = 32;

/// Where a row's key and arguments come from.
#[derive(Clone)]
pub(crate) enum GroupSource {
    /// Evaluated key/argument planes (one expression kernel each, or one
    /// selected projection). Selected reads are guarded by the device count.
    Planes { key_nullable: bool, selected: bool },
    /// E3: the key, the arguments and every predicate are evaluated in the
    /// accumulate kernel from the batch columns; nothing is written per row.
    Fused(Arc<FusedSource>),
}

/// Programs of a fused accumulate kernel, all bound to `layout`'s schema.
pub(crate) struct FusedSource {
    /// Input ABI of the union of every program (columns and parameters).
    pub(crate) layout: BindingLayout,
    /// The key and the distinct arguments, merged.
    pub(crate) values: KernelProgram,
    /// Roots in `values`: the key, then one per [`GroupLayout`] argument.
    pub(crate) roots: Vec<ExprId>,
    pub(crate) key_nullable: bool,
    /// Conjuncts in order. A row is accumulated when each is TRUE (not NULL).
    pub(crate) predicates: Vec<KernelProgram>,
}
impl FusedSource {
    /// Error words: one per predicate, then one for the key and arguments.
    /// Each holds the smallest overflowing row, or [`EMPTY`].
    pub(crate) fn error_words(&self) -> usize {
        self.predicates.len() + 1
    }
}

/// Accumulates one batch: one lane per input row finds or claims the row's
/// group slot, then updates the slot's state words with relaxed atomics. With
/// a [`LocalPlan`] the rows go through a threadgroup table first.
///
/// Planes ABI, in order: key values, key validity (or a read-only dummy),
/// selected count (or a dummy), control, keys, states; then per argument its
/// values (if read) and validity (if read). Scalars: logical input rows,
/// capacity.
///
/// Fused ABI: the union layout's read-only inputs, then control, keys,
/// states and the error words. Scalars: the layout's scalars, then capacity.
pub(crate) struct GroupAccumulateKernel {
    layout: GroupLayout,
    source: GroupSource,
    local: Option<LocalPlan>,
    client: Client,
    settings: KernelSettings,
    definitions: Arc<AtomicUsize>,
}
impl GroupAccumulateKernel {
    pub(crate) fn new(
        layout: GroupLayout,
        source: GroupSource,
        local: Option<LocalPlan>,
        client: Client,
        settings: KernelSettings,
        definitions: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            layout,
            source,
            local,
            client,
            settings,
            definitions,
        }
    }
    fn io(&self) -> Vec<BufferIOAttr> {
        match &self.source {
            GroupSource::Planes { .. } => {
                let mut io = vec![BufferIOAttr::ReadOnly; 3];
                io.extend([BufferIOAttr::ReadWrite; 3]);
                io.resize(self.layout.buffer_count(), BufferIOAttr::ReadOnly);
                io
            }
            GroupSource::Fused(fused) => {
                let inputs = fused
                    .layout
                    .buffers()
                    .iter()
                    .filter(|s| s.access() == BufferAccess::ReadOnly)
                    .count();
                let mut io = vec![BufferIOAttr::ReadOnly; inputs];
                io.extend([BufferIOAttr::ReadWrite; 4]);
                io
            }
        }
    }
    /// Launch over `rows` logical rows. `scalars` are the fused layout's
    /// bound scalars (empty for planes).
    pub(crate) fn launch(
        self,
        rows: u32,
        capacity: u32,
        buffers: &[Handle],
        scalars: &[ScalarArgument],
    ) {
        let io = self.io();
        assert_eq!(buffers.len(), io.len());
        assert!(capacity.is_power_of_two());
        let per_cube = match self.local {
            Some(plan) => {
                assert!(plan.slots.is_power_of_two() && plan.tiles > 0);
                // Row indices `first + t * cube + lid` must not wrap.
                let per_cube = plan.rows_per_cube(self.settings.cube_dim.x);
                assert!(u64::from(rows) + u64::from(per_cube) <= u64::from(u32::MAX));
                per_cube
            }
            None => self.settings.cube_dim.x,
        };
        let mut guard = LauncherGuard(Some(KernelLauncher::new(self.settings.clone())));
        let launcher = guard.0.as_mut().expect("fresh launcher");
        for (handle, &attr) in buffers.iter().zip(&io) {
            assert_eq!(handle.service, self.client.service_id());
            launcher.declare_io(attr);
            // SAFETY: inputs hold `rows` initialized words (selected reads are
            // count-guarded; fused inputs are validated batch columns); keys
            // hold `capacity` and states `(capacity + 2) * stride` words
            // initialized by the init kernel; control holds CONTROL_WORDS and
            // the error words are initialized by the caller.
            launcher.register_buffer(
                unsafe {
                    BufferArg::from_raw_parts(handle.clone(), handle.size_in_used() as usize / 4)
                },
                4,
                1,
            );
        }
        match &self.source {
            GroupSource::Planes { .. } => {
                assert!(scalars.is_empty());
                launcher.register_scalar(rows);
            }
            GroupSource::Fused(_) => {
                for scalar in scalars {
                    match *scalar {
                        ScalarArgument::U32(v) => launcher.register_scalar(v),
                        ScalarArgument::F32(v) => launcher.register_scalar(v),
                        ScalarArgument::I32(v) => launcher.register_scalar(v),
                        ScalarArgument::I64(v) => launcher.register_scalar(v),
                    }
                }
            }
        }
        launcher.register_scalar(capacity);
        let client = self.client.clone();
        let blocks = rows.div_ceil(per_cube);
        guard.0.take().expect("registered launcher").launch(
            CubeCount::Static(blocks, 1, 1),
            self,
            &client,
        );
    }
}
impl KernelMetadata for GroupAccumulateKernel {
    fn id(&self) -> KernelId {
        let source = match &self.source {
            GroupSource::Planes {
                key_nullable,
                selected,
            } => (Some((*key_nullable, *selected)), None),
            GroupSource::Fused(fused) => {
                let identity = |p: &KernelProgram| {
                    ExpressionKernel::new(
                        p.clone(),
                        self.client.clone(),
                        self.settings.clone(),
                        self.definitions.clone(),
                    )
                    .identity()
                };
                (
                    None,
                    Some((
                        "fused-v1",
                        fused.layout.clone(),
                        identity(&fused.values),
                        fused.roots.clone(),
                        fused.key_nullable,
                        fused.predicates.iter().map(identity).collect::<Vec<_>>(),
                    )),
                )
            }
        };
        KernelId::new::<Self>()
            .with_info((
                4u32,
                "open-addressing-linear-probe-fmix32;load-then-cas;slot-major;sum-i64-carry-words-v2;local-v1",
                self.layout.clone(),
                source,
                self.local,
                self.settings.clone(),
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .with_settings(&self.settings)
    }
    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}

fn atomic_add(s: &Scope, buffer: Value, index: Value, value: Value) -> Value {
    let p = ptr(s, buffer, index);
    s.register_with_result(&AtomicIAddOp::new(s.ctx_mut(), p, value))
}

fn atomic_load(s: &Scope, buffer: Value, index: Value) -> Value {
    let p = ptr(s, buffer, index);
    s.register_with_result(&AtomicLoadOp::new(s.ctx_mut(), p))
}

fn atomic_store(s: &Scope, buffer: Value, index: Value, value: Value) {
    let p = ptr(s, buffer, index);
    s.register(&AtomicStoreOp::new(s.ctx_mut(), p, value));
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

fn ne(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&INotEqualOp::new(s.ctx_mut(), a, b))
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
            h = mul(s, h, m);
        }
    }
    h
}

/// Leaves the key's slot in `slot_var`: `capacity` for a valid -1,
/// `capacity + 1` for NULL, else the probed slot, or `EMPTY` when `limit`
/// probes found no room. A key word is read before any compare-exchange, so
/// rows of an existing group never write it. A claim bumps
/// `claims[CONTROL_GROUPS]` when given.
#[allow(clippy::too_many_arguments)]
fn find_slot(
    s: &Scope,
    keys: Value,
    claims: Option<Value>,
    key: Value,
    valid_key: Option<Value>,
    capacity: Value,
    limit: Value,
    slot_var: Value,
) {
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    let one = uint(s, 1);
    let null_slot = add(s, capacity, one);
    let empty = uint(s, EMPTY);
    let is_empty_key = eq(s, key, empty);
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
    let not_empty_key = ne(s, key, empty);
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
        let start = probe.register_with_result(&BitwiseAndOp::new(probe.ctx_mut(), start, mask));
        let h_var = probe.create_local_mut(u32_ty, None);
        probe.register(&StoreOp::new(probe.ctx_mut(), h_var, start));
        let n_var = probe.create_local_mut(u32_ty, None);
        let z = uint(probe, 0);
        probe.register(&StoreOp::new(probe.ctx_mut(), n_var, z));
        let old_var = probe.create_local_mut(u32_ty, None);
        while_loop(
            probe,
            |head| {
                let slot = head.register_with_result(&LoadOp::new(head.ctx_mut(), slot_var));
                let none = uint(head, EMPTY);
                let missing = eq(head, slot, none);
                let n = head.register_with_result(&LoadOp::new(head.ctx_mut(), n_var));
                let more = head.register_with_result(&ULessThanOp::new(head.ctx_mut(), n, limit));
                head.register_with_result(&BoolAndOp::new(head.ctx_mut(), missing, more))
            },
            |step| {
                let h = step.register_with_result(&LoadOp::new(step.ctx_mut(), h_var));
                let empty = uint(step, EMPTY);
                let seen = atomic_load(step, keys, h);
                step.register(&StoreOp::new(step.ctx_mut(), old_var, seen));
                let vacant = eq(step, seen, empty);
                branch(step, vacant, |claim| {
                    let empty = uint(claim, EMPTY);
                    let p = ptr(claim, keys, h);
                    let old = claim.register_with_result(&AtomicCompareExchangeWeakOp::new(
                        claim.ctx_mut(),
                        p,
                        empty,
                        key,
                    ));
                    claim.register(&StoreOp::new(claim.ctx_mut(), old_var, old));
                    if let Some(control) = claims {
                        let claimed = eq(claim, old, empty);
                        branch(claim, claimed, |claimed| {
                            let index = uint(claimed, CONTROL_GROUPS as u32);
                            let one = uint(claimed, 1);
                            atomic_add(claimed, control, index, one);
                        });
                    }
                });
                // EMPTY only when this lane's compare-exchange claimed it.
                let old = step.register_with_result(&LoadOp::new(step.ctx_mut(), old_var));
                let claimed = eq(step, old, empty);
                let same = eq(step, old, key);
                let found =
                    step.register_with_result(&BoolOrOp::new(step.ctx_mut(), claimed, same));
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

/// The global table's buffers and capacity.
#[derive(Clone, Copy)]
struct Tables {
    control: Value,
    keys: Value,
    states: Value,
    capacity: Value,
}

/// One live row: the key bits, its validity (Bool) when nullable, and per
/// argument its value bits (if read) and validity (Bool, if read).
struct RowValues {
    key: Value,
    valid_key: Option<Value>,
    arguments: Vec<(Option<Value>, Option<Value>)>,
}

/// Where one kernel definition reads rows from.
enum Env<'a> {
    Planes {
        rows: Value,
        selected_count: Value,
        key_planes: (Value, Value),
        /// Per argument: its values and validity planes, if read.
        inputs: Vec<(Option<Value>, Option<Value>)>,
    },
    Fused {
        declaration: &'a KernelDeclaration,
        source: &'a FusedSource,
        errors: Value,
    },
}

impl GroupAccumulateKernel {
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
                Self::extreme(s, states, base, op, word, ordered);
            }
        }
    }

    fn extreme(s: &Scope, states: Value, base: Value, op: GroupOp, word: u32, ordered: Value) {
        let index = uint(s, word);
        let index = add(s, base, index);
        let p = ptr(s, states, index);
        if matches!(op, GroupOp::MinI32 { .. }) {
            s.register_with_result(&AtomicUMinOp::new(s.ctx_mut(), p, ordered));
        } else {
            s.register_with_result(&AtomicUMaxOp::new(s.ctx_mut(), p, ordered));
        }
    }

    /// Adds one row to the slot whose words start at `base`.
    fn update_row(&self, s: &Scope, states: Value, base: Value, row: &RowValues) {
        let one = uint(s, 1);
        atomic_add(s, states, base, one);
        for (argument, &(value, valid)) in self.layout.arguments.iter().zip(&row.arguments) {
            let update = |update: &Scope| {
                if let Some(count) = argument.count {
                    let index = uint(update, count);
                    let index = add(update, base, index);
                    let one = uint(update, 1);
                    atomic_add(update, states, index, one);
                }
                if let Some(value) = value {
                    for &op in &argument.ops {
                        Self::apply(update, states, base, op, value);
                    }
                }
            };
            match valid {
                Some(valid) => branch(s, valid, update),
                None => update(s),
            }
        }
    }

    /// Folds the local slot at `local_base` (holding `rows` > 0 rows) into
    /// the global slot at `base`.
    pub(crate) fn merge_slot(
        layout: &GroupLayout,
        s: &Scope,
        (states, base): (Value, Value),
        (local, local_base): (Value, Value),
        rows: Value,
    ) {
        atomic_add(s, states, base, rows);
        let word = |s: &Scope, offset: u32| {
            let offset = uint(s, offset);
            let index = add(s, local_base, offset);
            atomic_load(s, local, index)
        };
        let at = |s: &Scope, offset: u32| {
            let offset = uint(s, offset);
            add(s, base, offset)
        };
        for argument in &layout.arguments {
            if let Some(count) = argument.count {
                let value = word(s, count);
                let index = at(s, count);
                atomic_add(s, states, index, value);
            }
            for &op in &argument.ops {
                match op {
                    GroupOp::SumI64 { low } => {
                        let lo = word(s, low);
                        let hi = word(s, low + 1);
                        let index = at(s, low);
                        let old = atomic_add(s, states, index, lo);
                        let sum = add(s, old, lo);
                        let carry =
                            s.register_with_result(&ULessThanOp::new(s.ctx_mut(), sum, old));
                        let u32_ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
                        let carry =
                            s.register_with_result(&CastOp::new(s.ctx_mut(), u32_ty, carry));
                        let high = add(s, hi, carry);
                        let index = at(s, low + 1);
                        atomic_add(s, states, index, high);
                    }
                    GroupOp::MinI32 { word: w } | GroupOp::MaxI32 { word: w } => {
                        // Already order-flipped; an untouched local word is
                        // the identity.
                        let value = word(s, w);
                        Self::extreme(s, states, base, op, w, value);
                    }
                }
            }
        }
    }

    /// The GB1 path: find or claim the global slot and update it, flagging
    /// overflow when the table has no room.
    fn global_row(&self, s: &Scope, tables: Tables, row: &RowValues, slot_var: Value) {
        find_slot(
            s,
            tables.keys,
            Some(tables.control),
            row.key,
            row.valid_key,
            tables.capacity,
            tables.capacity,
            slot_var,
        );
        let slot = s.register_with_result(&LoadOp::new(s.ctx_mut(), slot_var));
        Self::place(&self.layout, s, tables, slot, |row_scope, base| {
            self.update_row(row_scope, tables.states, base, row);
        });
    }

    /// Runs `f` with the slot's word base, or flags overflow for `EMPTY`.
    fn place(
        layout: &GroupLayout,
        s: &Scope,
        tables: Tables,
        slot: Value,
        f: impl FnOnce(&Scope, Value),
    ) {
        let none = uint(s, EMPTY);
        let lost = eq(s, slot, none);
        branch(s, lost, |lost| {
            let index = uint(lost, CONTROL_OVERFLOW as u32);
            let one = uint(lost, 1);
            atomic_add(lost, tables.control, index, one);
        });
        let placed = ne(s, slot, none);
        branch(s, placed, |placed| {
            let stride = uint(placed, layout.stride);
            let base = mul(placed, slot, stride);
            f(placed, base);
        });
    }

    /// Runs `f` with `row`'s values when it is a live input row: below the
    /// logical rows and, when selected, below the device selection count; or,
    /// fused, accepted by every predicate. Fused overflow is recorded as the
    /// smallest row per predicate (each evaluated only where the earlier ones
    /// hold), then for the key and arguments of accepted rows.
    fn with_row(&self, s: &Scope, env: &Env, row: Value, f: impl FnOnce(&Scope, &RowValues)) {
        match env {
            Env::Planes {
                rows,
                selected_count,
                key_planes: (key_values, key_validity),
                inputs,
            } => {
                let GroupSource::Planes {
                    key_nullable,
                    selected,
                } = self.source
                else {
                    unreachable!("planes environment");
                };
                let load_row = |s: &Scope| {
                    let valid = |s: &Scope, plane: Value| {
                        let v = load(s, plane, row);
                        let z = uint(s, 0);
                        ne(s, v, z)
                    };
                    let values = RowValues {
                        key: load(s, *key_values, row),
                        valid_key: key_nullable.then(|| valid(s, *key_validity)),
                        arguments: inputs
                            .iter()
                            .map(|&(values, validity)| {
                                (
                                    values.map(|plane| load(s, plane, row)),
                                    validity.map(|plane| valid(s, plane)),
                                )
                            })
                            .collect(),
                    };
                    f(s, &values);
                };
                let in_range = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), row, *rows));
                if selected {
                    branch(s, in_range, |s| {
                        let zero = uint(s, 0);
                        let count = load(s, *selected_count, zero);
                        let active =
                            s.register_with_result(&ULessThanOp::new(s.ctx_mut(), row, count));
                        branch(s, active, load_row);
                    });
                } else {
                    branch(s, in_range, load_row);
                }
            }
            Env::Fused {
                declaration,
                source,
                errors,
            } => {
                let rows = declaration.row_count_raw();
                let in_range = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), row, rows));
                branch(s, in_range, |body| {
                    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
                    let index_ty = ElemType::Index.to_type(body.ctx());
                    let index =
                        body.register_with_result(&CastOp::new(body.ctx_mut(), index_ty, row));
                    let record = |s: &Scope, flag: Value, word: usize| {
                        branch(s, flag, |b| {
                            let word = uint(b, word as u32);
                            let p = ptr(b, *errors, word);
                            b.register_with_result(&AtomicUMinOp::new(b.ctx_mut(), p, row));
                        });
                    };
                    let mut active: Option<Value> = None;
                    for (i, predicate) in source.predicates.iter().enumerate() {
                        let emitted = emit_scalar(predicate, declaration, body, index);
                        let flag = match active {
                            Some(active) => body.register_with_result(&BoolAndOp::new(
                                body.ctx_mut(),
                                active,
                                emitted.overflow,
                            )),
                            None => emitted.overflow,
                        };
                        record(body, flag, i);
                        let root = predicate.root().index();
                        let accepted = body.register_with_result(&BoolAndOp::new(
                            body.ctx_mut(),
                            emitted.values[root],
                            emitted.validities[root],
                        ));
                        active = Some(match active {
                            Some(active) => body.register_with_result(&BoolAndOp::new(
                                body.ctx_mut(),
                                active,
                                accepted,
                            )),
                            None => accepted,
                        });
                    }
                    let evaluate = |s: &Scope| {
                        let emitted = emit_scalar(&source.values, declaration, s, index);
                        record(s, emitted.overflow, source.predicates.len());
                        let bits = |s: &Scope, root: ExprId| {
                            s.register_with_result(&ReinterpretCastOp::new(
                                s.ctx_mut(),
                                u32_ty,
                                emitted.values[root.index()],
                            ))
                        };
                        let key_root = source.roots[0];
                        let values = RowValues {
                            key: bits(s, key_root),
                            valid_key: source
                                .key_nullable
                                .then(|| emitted.validities[key_root.index()]),
                            arguments: self
                                .layout
                                .arguments
                                .iter()
                                .zip(&source.roots[1..])
                                .map(|(argument, &root)| {
                                    (
                                        argument.reads_values().then(|| bits(s, root)),
                                        argument
                                            .reads_validity()
                                            .then(|| emitted.validities[root.index()]),
                                    )
                                })
                                .collect(),
                        };
                        f(s, &values);
                    };
                    match active {
                        Some(active) => branch(body, active, evaluate),
                        None => evaluate(body),
                    }
                });
            }
        }
    }

    /// Shared table, tile loop, then merge; every lane reaches both barriers.
    fn define_local(&self, s: &Scope, plan: LocalPlan, tables: Tables, env: &Env, slot_var: Value) {
        let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
        let atomic: cubecl::ir::pliron::r#type::TypeHandle =
            AtomicType::get(s.ctx_mut(), ty).into();
        let stride = self.layout.stride;
        let cube = self.settings.cube_dim.x;
        let key_array = ArrayType::get(s.ctx(), atomic, plan.slots as usize);
        let state_array = ArrayType::get(s.ctx(), atomic, ((plan.slots + 2) * stride) as usize);
        let local_keys = s.create_shared(key_array, None);
        let local_states = s.create_shared(state_array, None);
        let lid = builtin(s, Builtin::UnitPos);
        let block = builtin(s, Builtin::CubePos);
        let step = uint(s, cube);
        let slots = uint(s, plan.slots);
        let all_slots = uint(s, plan.slots + 2);
        range_loop(s, lid, slots, step, |b, i| {
            let empty = uint(b, EMPTY);
            atomic_store(b, local_keys, i, empty);
        });
        let init = self.layout.init();
        range_loop(s, lid, all_slots, step, |b, j| {
            let stride = uint(b, stride);
            let base = mul(b, j, stride);
            for (offset, &value) in init.iter().enumerate() {
                let offset = uint(b, offset as u32);
                let index = add(b, base, offset);
                let value = uint(b, value);
                atomic_store(b, local_states, index, value);
            }
        });
        barrier(s);
        let per_cube = uint(s, plan.rows_per_cube(cube));
        let first = mul(s, block, per_cube);
        let first = add(s, first, lid);
        let zero = uint(s, 0);
        let one = uint(s, 1);
        let tiles = uint(s, plan.tiles);
        range_loop(s, zero, tiles, one, |t_scope, t| {
            let cube = uint(t_scope, cube);
            let offset = mul(t_scope, t, cube);
            let row = add(t_scope, first, offset);
            self.with_row(t_scope, env, row, |active, values| {
                let slots = uint(active, plan.slots);
                let limit = uint(active, LOCAL_PROBES.min(plan.slots));
                find_slot(
                    active,
                    local_keys,
                    None,
                    values.key,
                    values.valid_key,
                    slots,
                    limit,
                    slot_var,
                );
                let slot = active.register_with_result(&LoadOp::new(active.ctx_mut(), slot_var));
                let none = uint(active, EMPTY);
                let hit = ne(active, slot, none);
                branch(active, hit, |hit| {
                    let stride = uint(hit, stride);
                    let base = mul(hit, slot, stride);
                    self.update_row(hit, local_states, base, values);
                });
                let miss = eq(active, slot, none);
                branch(active, miss, |miss| {
                    self.global_row(miss, tables, values, slot_var);
                });
            });
        });
        barrier(s);
        range_loop(s, lid, all_slots, step, |m, j| {
            let stride = uint(m, stride);
            let local_base = mul(m, j, stride);
            let count = atomic_load(m, local_states, local_base);
            let zero = uint(m, 0);
            let present = ne(m, count, zero);
            branch(m, present, |p| {
                let slots = uint(p, plan.slots);
                let minus_one = eq(p, j, slots);
                let one = uint(p, 1);
                let null_slot = add(p, tables.capacity, one);
                let special = p.register_with_result(&SelectOp::new(
                    p.ctx_mut(),
                    minus_one,
                    tables.capacity,
                    null_slot,
                ));
                p.register(&StoreOp::new(p.ctx_mut(), slot_var, special));
                let hashed = p.register_with_result(&ULessThanOp::new(p.ctx_mut(), j, slots));
                branch(p, hashed, |h| {
                    // Local keys are never -1 (that key uses a fixed slot).
                    let key = atomic_load(h, local_keys, j);
                    find_slot(
                        h,
                        tables.keys,
                        Some(tables.control),
                        key,
                        None,
                        tables.capacity,
                        tables.capacity,
                        slot_var,
                    );
                });
                let slot = p.register_with_result(&LoadOp::new(p.ctx_mut(), slot_var));
                Self::place(&self.layout, p, tables, slot, |merge, base| {
                    Self::merge_slot(
                        &self.layout,
                        merge,
                        (tables.states, base),
                        (local_states, local_base),
                        count,
                    );
                });
            });
        });
    }
}

impl GroupAccumulateKernel {
    /// Lanes run the local path, or one row each on the global table.
    fn body(&self, s: &Scope, tables: Tables, env: &Env, slot_var: Value) {
        match self.local {
            Some(plan) => self.define_local(s, plan, tables, env, slot_var),
            None => {
                // Lanes past the logical rows (or the selected count) touch nothing.
                let gid = builtin(s, Builtin::AbsolutePos);
                self.with_row(s, env, gid, |active, values| {
                    self.global_row(active, tables, values, slot_var);
                });
            }
        }
    }

    fn define_planes(&self) -> KernelDefinition {
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_accumulate")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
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
        let tables = Tables {
            control,
            keys,
            states,
            capacity,
        };
        let slot_var = s.create_local_mut(ty, None);
        let none = uint(s, EMPTY);
        s.register(&StoreOp::new(s.ctx_mut(), slot_var, none));
        let env = Env::Planes {
            rows,
            selected_count,
            key_planes: (key_values, key_validity),
            inputs,
        };
        self.body(s, tables, &env, slot_var);
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid group accumulate IR");
        builder.build()
    }

    fn define_fused(&self, source: &FusedSource) -> KernelDefinition {
        let mut declaration = source
            .layout
            .declare_inputs(
                &self.client,
                self.settings
                    .clone()
                    .kernel_name(self.id().entrypoint_name("cuberel_group_fused")),
            )
            .expect("trusted fused group layout");
        let (control, keys, states, errors) = {
            let builder = declaration.builder_mut();
            let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
            let atomic: cubecl::ir::pliron::r#type::TypeHandle =
                AtomicType::get(builder.scope.ctx_mut(), ty).into();
            (
                builder.buffer(atomic),
                builder.buffer(atomic),
                builder.buffer(atomic),
                builder.buffer(atomic),
            )
        };
        let capacity_ordinal = declaration.builder_mut().scalar(UIntKind::U32.into());
        let s = declaration.scope();
        s.state_mut().modes.fp_math_mode = Default::default();
        let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
        let capacity =
            s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, capacity_ordinal));
        let tables = Tables {
            control,
            keys,
            states,
            capacity,
        };
        let slot_var = s.create_local_mut(ty, None);
        let none = uint(s, EMPTY);
        s.register(&StoreOp::new(s.ctx_mut(), slot_var, none));
        let env = Env::Fused {
            declaration: &declaration,
            source,
            errors,
        };
        self.body(s, tables, &env, slot_var);
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid fused group accumulate IR");
        declaration.build()
    }
}

impl CubeKernel for GroupAccumulateKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        match &self.source {
            GroupSource::Planes { .. } => self.define_planes(),
            GroupSource::Fused(source) => {
                let source = source.clone();
                self.define_fused(&source)
            }
        }
    }
}

/// Words per compacted group row: the slot index, the key word, then the
/// slot's `stride` state words.
pub(crate) fn compact_row_words(layout: &GroupLayout) -> u32 {
    layout.stride + 2
}

/// Registers `buffers` (with their IO) and U32 `scalars`, then launches one
/// lane per item over `items`.
fn launch_lanes<K: CubeKernel>(
    kernel: K,
    client: &Client,
    settings: &KernelSettings,
    buffers: &[(Handle, BufferIOAttr)],
    scalars: &[u32],
    items: u32,
) {
    let mut guard = LauncherGuard(Some(KernelLauncher::new(settings.clone())));
    let launcher = guard.0.as_mut().expect("fresh launcher");
    for (handle, attr) in buffers {
        assert_eq!(handle.service, client.service_id());
        launcher.declare_io(*attr);
        // SAFETY: callers allocate every plane with the words its kernel
        // indexes (see each kernel's ABI) and initialize what it reads.
        launcher.register_buffer(
            unsafe {
                BufferArg::from_raw_parts(handle.clone(), handle.size_in_used() as usize / 4)
            },
            4,
            1,
        );
    }
    for &scalar in scalars {
        launcher.register_scalar(scalar);
    }
    let blocks = items.div_ceil(settings.cube_dim.x).max(1);
    guard.0.take().expect("registered launcher").launch(
        CubeCount::Static(blocks, 1, 1),
        kernel,
        client,
    );
}

/// Device compaction (GB4): one lane per slot (`capacity + 2`). A slot with
/// rows appends one row of [`compact_row_words`] words at an atomically
/// claimed index: its slot index, key word and state words.
///
/// ABI: keys, states (read), count (one atomic word, zeroed), rows (write).
/// Scalars: capacity, row limit (rows past it are counted but not written).
pub(crate) struct GroupCompactKernel {
    pub(crate) layout: GroupLayout,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}
impl GroupCompactKernel {
    pub(crate) fn launch(self, capacity: u32, limit: u32, buffers: [Handle; 4]) {
        let client = self.client.clone();
        let settings = self.settings.clone();
        let [keys, states, count, rows] = buffers;
        launch_lanes(
            self,
            &client,
            &settings,
            &[
                (keys, BufferIOAttr::ReadOnly),
                (states, BufferIOAttr::ReadOnly),
                (count, BufferIOAttr::ReadWrite),
                (rows, BufferIOAttr::WriteOnly),
            ],
            &[capacity, limit],
            capacity + 2,
        );
    }
}
impl KernelMetadata for GroupCompactKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "slot-key-states-rows",
                self.layout.clone(),
                self.settings.clone(),
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .with_settings(&self.settings)
    }
    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}
impl CubeKernel for GroupCompactKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_compact")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let atomic = AtomicType::get(builder.scope.ctx_mut(), ty).into();
        let keys = builder.buffer(ty);
        let states = builder.buffer(ty);
        let count = builder.buffer(atomic);
        let rows = builder.buffer(ty);
        let capacity_ordinal = builder.scalar(UIntKind::U32.into());
        let limit_ordinal = builder.scalar(UIntKind::U32.into());
        let s = &builder.scope;
        let capacity =
            s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, capacity_ordinal));
        let limit = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, limit_ordinal));
        let slot = builtin(s, Builtin::AbsolutePos);
        let two = uint(s, 2);
        let slots = add(s, capacity, two);
        let inside = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), slot, slots));
        let stride = self.layout.stride;
        branch(s, inside, |s| {
            let stride_value = uint(s, stride);
            let base = mul(s, slot, stride_value);
            let n = load(s, states, base);
            let zero = uint(s, 0);
            let present = ne(s, n, zero);
            branch(s, present, |s| {
                let zero = uint(s, 0);
                let one = uint(s, 1);
                let at = atomic_add(s, count, zero, one);
                let fits = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), at, limit));
                branch(s, fits, |s| {
                    let width = uint(s, stride + 2);
                    let row = mul(s, at, width);
                    store(s, rows, row, slot);
                    // Fixed slots have no key word; their slot index says
                    // which they are.
                    let hashed =
                        s.register_with_result(&ULessThanOp::new(s.ctx_mut(), slot, capacity));
                    let one = uint(s, 1);
                    let key_at = add(s, row, one);
                    let zero = uint(s, 0);
                    store(s, rows, key_at, zero);
                    branch(s, hashed, |s| {
                        let key = load(s, keys, slot);
                        store(s, rows, key_at, key);
                    });
                    for offset in 0..stride {
                        let from = uint(s, offset);
                        let from = add(s, base, from);
                        let word = load(s, states, from);
                        let to = uint(s, offset + 2);
                        let to = add(s, row, to);
                        store(s, rows, to, word);
                    }
                });
            });
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid group compact IR");
        builder.build()
    }
}

/// Device growth (GB4): one lane per old slot merges that slot's states into
/// a larger, freshly initialized table, claiming new hash slots as rows do.
///
/// ABI: old keys, old states, new control, new keys, new states.
/// Scalars: old capacity, new capacity.
pub(crate) struct GroupRehashKernel {
    pub(crate) layout: GroupLayout,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}
impl GroupRehashKernel {
    pub(crate) fn launch(self, old_capacity: u32, new_capacity: u32, buffers: [Handle; 5]) {
        assert!(new_capacity.is_power_of_two() && new_capacity >= old_capacity);
        let client = self.client.clone();
        let settings = self.settings.clone();
        let [old_keys, old_states, control, keys, states] = buffers;
        launch_lanes(
            self,
            &client,
            &settings,
            &[
                (old_keys, BufferIOAttr::ReadOnly),
                (old_states, BufferIOAttr::ReadOnly),
                (control, BufferIOAttr::ReadWrite),
                (keys, BufferIOAttr::ReadWrite),
                (states, BufferIOAttr::ReadWrite),
            ],
            &[old_capacity, new_capacity],
            old_capacity + 2,
        );
    }
}
impl KernelMetadata for GroupRehashKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "open-addressing-linear-probe-fmix32;load-then-cas;merge-slot",
                self.layout.clone(),
                self.settings.clone(),
                self.client.name().to_string(),
                self.client.properties().checksum(),
            ))
            .with_settings(&self.settings)
    }
    fn address_type(&self) -> ElemType {
        self.settings.address_type.unsigned_type()
    }
}
impl CubeKernel for GroupRehashKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_rehash")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let atomic = AtomicType::get(builder.scope.ctx_mut(), ty).into();
        let old_keys = builder.buffer(ty);
        let old_states = builder.buffer(atomic);
        let control = builder.buffer(atomic);
        let keys = builder.buffer(atomic);
        let states = builder.buffer(atomic);
        let old_ordinal = builder.scalar(UIntKind::U32.into());
        let new_ordinal = builder.scalar(UIntKind::U32.into());
        let s = &builder.scope;
        let old_capacity = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, old_ordinal));
        let capacity = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, new_ordinal));
        let tables = Tables {
            control,
            keys,
            states,
            capacity,
        };
        let slot_var = s.create_local_mut(ty, None);
        let j = builtin(s, Builtin::AbsolutePos);
        let two = uint(s, 2);
        let slots = add(s, old_capacity, two);
        let inside = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), j, slots));
        let layout = &self.layout;
        branch(s, inside, |s| {
            let stride = uint(s, layout.stride);
            let old_base = mul(s, j, stride);
            let n = atomic_load(s, old_states, old_base);
            let zero = uint(s, 0);
            let present = ne(s, n, zero);
            branch(s, present, |p| {
                let minus_one = eq(p, j, old_capacity);
                let one = uint(p, 1);
                let null_slot = add(p, capacity, one);
                let special = p.register_with_result(&SelectOp::new(
                    p.ctx_mut(),
                    minus_one,
                    capacity,
                    null_slot,
                ));
                p.register(&StoreOp::new(p.ctx_mut(), slot_var, special));
                let hashed =
                    p.register_with_result(&ULessThanOp::new(p.ctx_mut(), j, old_capacity));
                branch(p, hashed, |h| {
                    let key = load(h, old_keys, j);
                    find_slot(
                        h,
                        keys,
                        Some(control),
                        key,
                        None,
                        capacity,
                        capacity,
                        slot_var,
                    );
                });
                let slot = p.register_with_result(&LoadOp::new(p.ctx_mut(), slot_var));
                GroupAccumulateKernel::place(layout, p, tables, slot, |merge, base| {
                    GroupAccumulateKernel::merge_slot(
                        layout,
                        merge,
                        (states, base),
                        (old_states, old_base),
                        n,
                    );
                });
            });
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid group rehash IR");
        builder.build()
    }
}
