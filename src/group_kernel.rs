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
//!
//! Multi-column ("wide") keys (C2) use a different key plane: every slot
//! owns `1 + W` words, a tag then the `W` key words (one per key column,
//! plus a NULL bit mask word when some key column is nullable; a NULL
//! column's word is 0). The tag is 31 bits of the key's hash: a lane claims
//! a slot by compare-exchanging the tag from [`EMPTY`] to its *busy* form
//! (low bit 0), writes the key words, then stores the *ready* form (low bit
//! 1). A lane that sees its own hash's busy tag retries the same slot; one
//! that sees a different tag moves on without reading key words; one that
//! sees its ready tag compares the key words. The writer publishes the key
//! words and then the ready tag with atomic exchanges right after its
//! compare-exchange, in straight-line code, so it never waits itself. A
//! retry re-reads the tag with an atomic OR of 0: on Metal a relaxed atomic
//! load can keep returning a stale line, and a lane of another SIMD group
//! waiting on it then never sees the ready tag.
//! Wide keys use no fixed slots (any key bits are data). Materialization
//! merges any repeated key on the host, so a stale key word read under
//! relaxed ordering can only split a group, never mix two.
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
                AtomicCompareExchangeWeakOp, AtomicExchangeOp, AtomicIAddOp, AtomicLoadOp,
                AtomicOrOp, AtomicStoreOp, AtomicUMaxOp, AtomicUMinOp,
            },
            bitwise::{BitwiseAndOp, BitwiseOrOp, BitwiseXorOp, ShiftRightOp},
            branch::ReturnOp,
            cmp::{IEqualOp, INotEqualOp, UGreaterThanOp, ULessThanOp},
            general::{BoolAndOp, BoolOrOp, CastOp, ReadScalarOp, ReinterpretCastOp, SelectOp},
            math::{IAddOp, IMulOp, ISubOp, UDivOp, URemOp},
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
use std::ops::Range;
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

/// The key columns: one I32 word each, by nullability.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct KeyLayout {
    pub(crate) nullable: Vec<bool>,
    /// Test hook, 0 outside tests: iterations a wide-key claimant spends
    /// between claiming a slot and publishing its words, standing in for a
    /// CPU thread preempted there. Part of the kernel identity.
    pub(crate) claim_delay: u32,
}
impl KeyLayout {
    pub(crate) fn columns(&self) -> usize {
        self.nullable.len()
    }
    /// More than one key column: tagged slots of several key words.
    pub(crate) fn wide(&self) -> bool {
        self.nullable.len() > 1
    }
    /// A wide key carries a NULL mask word when any column is nullable.
    pub(crate) fn null_word(&self) -> bool {
        self.wide() && self.nullable.iter().any(|&n| n)
    }
    /// Key words of one row (excluding the tag).
    pub(crate) fn words(&self) -> u32 {
        if self.wide() {
            self.nullable.len() as u32 + u32::from(self.null_word())
        } else {
            1
        }
    }
    /// Key plane words per slot: the tag and key words, or the one key word.
    pub(crate) fn slot_words(&self) -> u32 {
        if self.wide() { self.words() + 1 } else { 1 }
    }
}

/// Words per slot and the arguments that update them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GroupLayout {
    pub(crate) stride: u32,
    pub(crate) keys: KeyLayout,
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
    /// Planes kernel buffers: per key column its values and validity, the
    /// selected count, control, keys, states, then every argument's inputs.
    pub(crate) fn buffer_count(&self) -> usize {
        2 * self.keys.columns()
            + 4
            + self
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
        guard
            .0
            .take()
            .expect("registered launcher")
            .launch(grid(&client, blocks), self, &client);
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
    pub(crate) fn shared_bytes(self, stride: u32, key_words: u32) -> u64 {
        (u64::from(self.slots) * u64::from(key_words)
            + u64::from(self.slots + 2) * u64::from(stride))
            * 4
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
    Planes { selected: bool },
    /// E3: the key, the arguments and every predicate are evaluated in the
    /// accumulate kernel from the batch columns; nothing is written per row.
    Fused(Arc<FusedSource>),
}

/// A map from a row's key to a number, which [`FusedSource`] looks up: 0
/// drops the row, and any other less one is a digit of the word that is then
/// the row's first key column.
#[derive(Clone)]
pub(crate) struct FusedLookup {
    /// An I32 program.
    pub(crate) key: KernelProgram,
    /// Whether the numbers take 8 bits rather than 16.
    pub(crate) bytes: bool,
}

/// The values of one [`FusedLookup`] that may differ between two launches of
/// a kernel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LookupScalars {
    /// The key whose number is the map's first.
    pub(crate) low: i32,
    /// The place of the number of every key that has none of its own.
    pub(crate) last: u32,
    /// What the digit is multiplied by.
    pub(crate) weight: u32,
}

/// Programs of a fused accumulate kernel, all bound to `layout`'s schema.
pub(crate) struct FusedSource {
    /// Input ABI of the union of every program (columns and parameters).
    pub(crate) layout: BindingLayout,
    /// The key columns and the distinct arguments, merged.
    pub(crate) values: KernelProgram,
    /// Roots in `values`: one per key column, then one per [`GroupLayout`]
    /// argument.
    pub(crate) roots: Vec<ExprId>,
    /// Conjuncts in order. A row is accumulated when each is TRUE (not NULL).
    pub(crate) predicates: Vec<KernelProgram>,
    /// Looked up in order, for the rows the predicates and the ones before
    /// leave.
    pub(crate) lookups: Vec<FusedLookup>,
}
impl FusedSource {
    /// Error words: one per predicate, then one for the key and arguments.
    /// Each holds the smallest overflowing row, or [`EMPTY`].
    pub(crate) fn error_words(&self) -> usize {
        self.predicates.len() + 1
    }
    /// Whether any program can overflow, and so writes to the error words.
    fn fallible(&self) -> bool {
        let keys = self.lookups.iter().map(|lookup| &lookup.key);
        let mut programs = self.predicates.iter().chain([&self.values]).chain(keys);
        programs.any(KernelProgram::has_integer_arithmetic)
    }
}

/// Accumulates one batch: one lane per input row finds or claims the row's
/// group slot, then updates the slot's state words with relaxed atomics. With
/// a [`LocalPlan`] the rows go through a threadgroup table first.
///
/// Planes ABI, in order: per key column its values and validity (or a
/// read-only dummy), selected count (or a dummy), control, keys, states;
/// then per argument its values (if read) and validity (if read). Scalars:
/// logical input rows, capacity.
///
/// Fused ABI: the union layout's read-only inputs and the maps of its lookups,
/// then control, keys, states and the error words. Scalars: the layout's
/// scalars, then capacity, then those of every lookup.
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
                let mut io = vec![BufferIOAttr::ReadOnly; 2 * self.layout.keys.columns() + 1];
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
                let mut io = vec![BufferIOAttr::ReadOnly; inputs + fused.lookups.len()];
                io.extend([BufferIOAttr::ReadWrite; 4]);
                io
            }
        }
    }
    /// Launch over `rows` logical rows. `scalars` are the fused layout's
    /// bound scalars and `lookups` those of its lookups (empty for planes).
    pub(crate) fn launch(
        self,
        rows: u32,
        capacity: u32,
        buffers: &[Handle],
        scalars: &[ScalarArgument],
        lookups: &[LookupScalars],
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
                    scalar.register(launcher, &self.client);
                }
            }
        }
        launcher.register_scalar(capacity);
        for lookup in lookups {
            launcher.register_scalar(lookup.low as u32);
            launcher.register_scalar(lookup.last);
            launcher.register_scalar(lookup.weight);
        }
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
            GroupSource::Planes { selected } => (Some(*selected), None),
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
                        "fused-v3",
                        fused.layout.clone(),
                        identity(&fused.values),
                        fused.roots.clone(),
                        fused.predicates.iter().map(identity).collect::<Vec<_>>(),
                        (fused.lookups.iter())
                            .map(|l| (identity(&l.key), l.bytes))
                            .collect::<Vec<_>>(),
                    )),
                )
            }
        };
        KernelId::new::<Self>()
            .with_info((
                5u32,
                "open-addressing-linear-probe-fmix32;load-then-cas;slot-major;sum-i64-carry-words-v3;local-v1;wide-tag-v2",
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

pub(crate) fn atomic_add(s: &Scope, buffer: Value, index: Value, value: Value) -> Value {
    let p = ptr(s, buffer, index);
    s.register_with_result(&AtomicIAddOp::new(s.ctx_mut(), p, value))
}

fn atomic_load(s: &Scope, buffer: Value, index: Value) -> Value {
    let p = ptr(s, buffer, index);
    s.register_with_result(&AtomicLoadOp::new(s.ctx_mut(), p))
}

/// A read-modify-write store: performed at the atomic's home immediately,
/// where a plain relaxed store may be held back (see `find_slot_wide`).
fn atomic_exchange(s: &Scope, buffer: Value, index: Value, value: Value) {
    let p = ptr(s, buffer, index);
    s.register_with_result(&AtomicExchangeOp::new(s.ctx_mut(), p, value));
}

/// A coherent read: an atomic OR with 0 returns the current value.
fn atomic_read(s: &Scope, buffer: Value, index: Value) -> Value {
    let p = ptr(s, buffer, index);
    let zero = uint(s, 0);
    s.register_with_result(&AtomicOrOp::new(s.ctx_mut(), p, zero))
}

fn atomic_store(s: &Scope, buffer: Value, index: Value, value: Value) {
    let p = ptr(s, buffer, index);
    s.register(&AtomicStoreOp::new(s.ctx_mut(), p, value));
}

pub(crate) fn add(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IAddOp::new(s.ctx_mut(), a, b))
}

pub(crate) fn mul(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IMulOp::new(s.ctx_mut(), a, b))
}

fn eq(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IEqualOp::new(s.ctx_mut(), a, b))
}

pub(crate) fn ne(s: &Scope, a: Value, b: Value) -> Value {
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

/// Seed of the wide key hash.
const WIDE_SEED: u32 = 0x9747_b28c;
/// Tag bits: 31 hash bits with the low bit clear (busy), never [`EMPTY`].
const TAG_MASK: u32 = 0x7fff_fffe;

/// Hash of a wide key's words: fmix32 folded over every word.
fn wide_hash(s: &Scope, words: &[Value]) -> Value {
    let mut h = uint(s, WIDE_SEED);
    for &word in words {
        let mixed = s.register_with_result(&BitwiseXorOp::new(s.ctx_mut(), h, word));
        h = fmix32(s, mixed);
    }
    h
}

/// A row's wide key words: each column's bits (0 when NULL), then the NULL
/// mask word (bit `i` set when column `i` is NULL) if the layout has one.
fn wide_key_words(s: &Scope, keys: &KeyLayout, row: &[(Value, Option<Value>)]) -> Vec<Value> {
    let mut words = Vec::with_capacity(keys.words() as usize);
    let mut mask = keys.null_word().then(|| uint(s, 0));
    for (i, &(bits, valid)) in row.iter().enumerate() {
        match valid {
            Some(valid) => {
                let zero = uint(s, 0);
                words.push(s.register_with_result(&SelectOp::new(s.ctx_mut(), valid, bits, zero)));
                let zero = uint(s, 0);
                let bit = uint(s, 1 << i);
                let null = s.register_with_result(&SelectOp::new(s.ctx_mut(), valid, zero, bit));
                let m = mask.expect("nullable wide key has a mask word");
                mask = Some(s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), m, null)));
            }
            None => words.push(bits),
        }
    }
    words.extend(mask);
    words
}

/// Wide-key probe (see the module docs): leaves the claimed or matching
/// slot in `slot_var`, or `EMPTY` when `limit` slots found none. Only moving
/// to another slot counts toward `limit`: a slot claimed with our hash but
/// not yet published (busy) is re-read until its claimant publishes. The
/// claimant writes its words and publishes right after its claim, with no
/// wait or exit in between, so the wait ends; on the CPU backend, where each
/// unit is an OS thread, it can still last as long as the claimant is
/// preempted, far longer than any bound in probes. A claim
/// bumps `claims[CONTROL_GROUPS]` when given. `keys` holds `1 + words.len()`
/// words per slot.
#[allow(clippy::too_many_arguments)]
fn find_slot_wide(
    s: &Scope,
    keys: Value,
    claims: Option<Value>,
    words: &[Value],
    capacity: Value,
    limit: Value,
    delay: u32,
    slot_var: Value,
) {
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    let width = words.len() as u32 + 1;
    let h = wide_hash(s, words);
    let tag_mask = uint(s, TAG_MASK);
    let busy = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), h, tag_mask));
    let one = uint(s, 1);
    let ready = s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), busy, one));
    let none = uint(s, EMPTY);
    s.register(&StoreOp::new(s.ctx_mut(), slot_var, none));
    let mask = s.register_with_result(&ISubOp::new(s.ctx_mut(), capacity, one));
    let start = s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), h, mask));
    let pos_var = s.create_local_mut(u32_ty, None);
    s.register(&StoreOp::new(s.ctx_mut(), pos_var, start));
    let n_var = s.create_local_mut(u32_ty, None);
    let zero = uint(s, 0);
    s.register(&StoreOp::new(s.ctx_mut(), n_var, zero));
    let seen_var = s.create_local_mut(u32_ty, None);
    let match_var = s.create_local_mut(u32_ty, None);
    let retry_var = s.create_local_mut(u32_ty, None);
    let zero = uint(s, 0);
    s.register(&StoreOp::new(s.ctx_mut(), retry_var, zero));
    while_loop(
        s,
        |head| {
            let slot = head.register_with_result(&LoadOp::new(head.ctx_mut(), slot_var));
            let none = uint(head, EMPTY);
            let missing = eq(head, slot, none);
            let n = head.register_with_result(&LoadOp::new(head.ctx_mut(), n_var));
            let more = head.register_with_result(&ULessThanOp::new(head.ctx_mut(), n, limit));
            head.register_with_result(&BoolAndOp::new(head.ctx_mut(), missing, more))
        },
        |step| {
            let pos = step.register_with_result(&LoadOp::new(step.ctx_mut(), pos_var));
            let width_value = uint(step, width);
            let base = mul(step, pos, width_value);
            let zero = uint(step, 0);
            step.register(&StoreOp::new(step.ctx_mut(), match_var, zero));
            // A plain atomic load may return a stale line on Metal; a slot
            // retried because it looked busy is re-read coherently.
            let seen = atomic_load(step, keys, base);
            step.register(&StoreOp::new(step.ctx_mut(), seen_var, seen));
            let retry = step.register_with_result(&LoadOp::new(step.ctx_mut(), retry_var));
            let zero = uint(step, 0);
            let retry = ne(step, retry, zero);
            branch(step, retry, |fresh| {
                let seen = atomic_read(fresh, keys, base);
                fresh.register(&StoreOp::new(fresh.ctx_mut(), seen_var, seen));
            });
            let seen = step.register_with_result(&LoadOp::new(step.ctx_mut(), seen_var));
            let empty = uint(step, EMPTY);
            let vacant = eq(step, seen, empty);
            branch(step, vacant, |claim| {
                let empty = uint(claim, EMPTY);
                let p = ptr(claim, keys, base);
                let old = claim.register_with_result(&AtomicCompareExchangeWeakOp::new(
                    claim.ctx_mut(),
                    p,
                    empty,
                    busy,
                ));
                claim.register(&StoreOp::new(claim.ctx_mut(), seen_var, old));
                let won = eq(claim, old, empty);
                branch(claim, won, |won| {
                    if delay != 0 {
                        // Test hook (see `KeyLayout::claim_delay`): hold the
                        // slot busy for `delay` re-reads.
                        let u32_ty = ElemType::UInt(UIntKind::U32).to_type(won.ctx());
                        let i_var = won.create_local_mut(u32_ty, None);
                        let zero = uint(won, 0);
                        won.register(&StoreOp::new(won.ctx_mut(), i_var, zero));
                        while_loop(
                            won,
                            |head| {
                                let i =
                                    head.register_with_result(&LoadOp::new(head.ctx_mut(), i_var));
                                let n = uint(head, delay);
                                head.register_with_result(&ULessThanOp::new(head.ctx_mut(), i, n))
                            },
                            |step| {
                                atomic_load(step, keys, base);
                                let i =
                                    step.register_with_result(&LoadOp::new(step.ctx_mut(), i_var));
                                let one = uint(step, 1);
                                let i = add(step, i, one);
                                step.register(&StoreOp::new(step.ctx_mut(), i_var, i));
                            },
                        );
                    }
                    for (i, &word) in words.iter().enumerate() {
                        let offset = uint(won, i as u32 + 1);
                        let index = add(won, base, offset);
                        atomic_exchange(won, keys, index, word);
                    }
                    atomic_exchange(won, keys, base, ready);
                    if let Some(control) = claims {
                        let index = uint(won, CONTROL_GROUPS as u32);
                        let one = uint(won, 1);
                        atomic_add(won, control, index, one);
                    }
                    let one = uint(won, 1);
                    won.register(&StoreOp::new(won.ctx_mut(), match_var, one));
                    won.register(&StoreOp::new(won.ctx_mut(), seen_var, ready));
                });
            });
            let seen = step.register_with_result(&LoadOp::new(step.ctx_mut(), seen_var));
            let matched = step.register_with_result(&LoadOp::new(step.ctx_mut(), match_var));
            let zero = uint(step, 0);
            let unmatched = eq(step, matched, zero);
            let is_ready = eq(step, seen, ready);
            let compare =
                step.register_with_result(&BoolAndOp::new(step.ctx_mut(), is_ready, unmatched));
            branch(step, compare, |cmp| {
                let mut all: Option<Value> = None;
                for (i, &word) in words.iter().enumerate() {
                    let offset = uint(cmp, i as u32 + 1);
                    let index = add(cmp, base, offset);
                    let stored = atomic_load(cmp, keys, index);
                    let same = eq(cmp, stored, word);
                    all = Some(match all {
                        Some(all) => {
                            cmp.register_with_result(&BoolAndOp::new(cmp.ctx_mut(), all, same))
                        }
                        None => same,
                    });
                }
                let one = uint(cmp, 1);
                let zero = uint(cmp, 0);
                let all = all.expect("wide keys have words");
                let value = cmp.register_with_result(&SelectOp::new(cmp.ctx_mut(), all, one, zero));
                cmp.register(&StoreOp::new(cmp.ctx_mut(), match_var, value));
            });
            let matched = step.register_with_result(&LoadOp::new(step.ctx_mut(), match_var));
            let zero = uint(step, 0);
            let found = ne(step, matched, zero);
            let none = uint(step, EMPTY);
            let slot = step.register_with_result(&SelectOp::new(step.ctx_mut(), found, pos, none));
            step.register(&StoreOp::new(step.ctx_mut(), slot_var, slot));
            // Retry a slot another lane is still writing with our hash.
            let wait = eq(step, seen, busy);
            let one = uint(step, 1);
            let zero = uint(step, 0);
            let retry = step.register_with_result(&SelectOp::new(step.ctx_mut(), wait, one, zero));
            step.register(&StoreOp::new(step.ctx_mut(), retry_var, retry));
            let stay = step.register_with_result(&BoolOrOp::new(step.ctx_mut(), found, wait));
            let one = uint(step, 1);
            let next = add(step, pos, one);
            let next = step.register_with_result(&BitwiseAndOp::new(step.ctx_mut(), next, mask));
            let next = step.register_with_result(&SelectOp::new(step.ctx_mut(), stay, pos, next));
            step.register(&StoreOp::new(step.ctx_mut(), pos_var, next));
            // A busy re-read does not count toward `limit`.
            let zero = uint(step, 0);
            let probed = step.register_with_result(&SelectOp::new(step.ctx_mut(), wait, zero, one));
            let n = step.register_with_result(&LoadOp::new(step.ctx_mut(), n_var));
            let n = add(step, n, probed);
            step.register(&StoreOp::new(step.ctx_mut(), n_var, n));
        },
    );
}

/// Finds or claims a row's slot in a table of `layout.keys`: the single-key
/// probe (fixed slots for -1 and NULL) or the wide-key probe.
#[allow(clippy::too_many_arguments)]
fn find_key_slot(
    s: &Scope,
    keys_layout: &KeyLayout,
    keys: Value,
    claims: Option<Value>,
    row: &[(Value, Option<Value>)],
    capacity: Value,
    limit: Value,
    slot_var: Value,
) {
    if keys_layout.wide() {
        let words = wide_key_words(s, keys_layout, row);
        find_slot_wide(
            s,
            keys,
            claims,
            &words,
            capacity,
            limit,
            keys_layout.claim_delay,
            slot_var,
        );
    } else {
        let (key, valid) = row[0];
        find_slot(s, keys, claims, key, valid, capacity, limit, slot_var);
    }
}

/// Re-probes stored wide key words (`words` loaded from a source slot) into
/// `keys`; used when merging a local or old slot.
fn find_stored_wide(
    s: &Scope,
    keys: Value,
    claims: Value,
    words: &[Value],
    capacity: Value,
    slot_var: Value,
) {
    find_slot_wide(
        s,
        keys,
        Some(claims),
        words,
        capacity,
        capacity,
        0,
        slot_var,
    );
}

/// The global table's buffers and capacity.
#[derive(Clone, Copy)]
struct Tables {
    control: Value,
    keys: Value,
    states: Value,
    capacity: Value,
}

/// One live row: per key column its bits and validity (Bool) when
/// nullable, and per argument its value bits (if read) and validity (Bool,
/// if read).
struct RowValues {
    keys: Vec<(Value, Option<Value>)>,
    arguments: Vec<(Option<Value>, Option<Value>)>,
}

/// Where one kernel definition reads rows from.
enum Env<'a> {
    Planes {
        rows: Value,
        selected_count: Value,
        /// Per key column: its values and validity (or dummy) planes.
        key_planes: Vec<(Value, Value)>,
        /// Per argument: its values and validity planes, if read.
        inputs: Vec<(Option<Value>, Option<Value>)>,
    },
    Fused {
        declaration: &'a KernelDeclaration,
        source: &'a FusedSource,
        maps: Vec<Map>,
        errors: Value,
    },
}

/// A [`FusedLookup`]'s buffer and scalars.
#[derive(Clone, Copy)]
struct Map {
    numbers: Value,
    low: Value,
    last: Value,
    weight: Value,
}

/// Runs `f` where the row has a number other than 0 in each of `maps`, with
/// the word their digits make up. `key_of` gives the bits of a lookup's key and
/// whether it is valid (Bool), if it may be NULL.
fn look_up(
    s: &Scope,
    maps: &[Map],
    first: usize,
    word: Option<Value>,
    key_of: &dyn Fn(&Scope, usize) -> (Value, Option<Value>),
    f: Box<dyn FnOnce(&Scope, Option<Value>) + '_>,
) {
    let Some(map) = maps.get(first) else {
        return f(s, word);
    };
    let (key, valid) = key_of(s, first);
    let place = s.register_with_result(&ISubOp::new(s.ctx_mut(), key, map.low));
    let inside = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), place, map.last));
    let inside = match valid {
        Some(valid) => s.register_with_result(&BoolAndOp::new(s.ctx_mut(), inside, valid)),
        None => inside,
    };
    let place = s.register_with_result(&SelectOp::new(s.ctx_mut(), inside, place, map.last));
    let number = load(s, map.numbers, place);
    let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    let number = s.register_with_result(&CastOp::new(s.ctx_mut(), ty, number));
    let zero = uint(s, 0);
    let found = ne(s, number, zero);
    branch(s, found, |s| {
        let one = uint(s, 1);
        let digit = s.register_with_result(&ISubOp::new(s.ctx_mut(), number, one));
        let digit = mul(s, digit, map.weight);
        let word = word.map_or(digit, |word| add(s, word, digit));
        look_up(s, maps, first + 1, Some(word), key_of, f);
    });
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
                // A nonnegative value without a carry leaves the high word
                // as it is: skip that atomic, the common case for offset
                // sums and on hot low-cardinality slots.
                let zero = uint(s, 0);
                let changes = ne(s, high, zero);
                branch(s, changes, |s| {
                    let high_index = uint(s, low + 1);
                    let high_index = add(s, base, high_index);
                    atomic_add(s, states, high_index, high);
                });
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
        (from, from_base): (Value, Value),
        read: fn(&Scope, Value, Value) -> Value,
        rows: Value,
    ) {
        atomic_add(s, states, base, rows);
        let word = |s: &Scope, offset: u32| {
            let offset = uint(s, offset);
            let index = add(s, from_base, offset);
            read(s, from, index)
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
                        let zero = uint(s, 0);
                        let changes = ne(s, high, zero);
                        branch(s, changes, |s| {
                            let index = at(s, low + 1);
                            atomic_add(s, states, index, high);
                        });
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
        find_key_slot(
            s,
            &self.layout.keys,
            tables.keys,
            Some(tables.control),
            &row.keys,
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
                key_planes,
                inputs,
            } => {
                let GroupSource::Planes { selected } = self.source else {
                    unreachable!("planes environment");
                };
                let load_row = |s: &Scope| {
                    let valid = |s: &Scope, plane: Value| {
                        let v = load(s, plane, row);
                        let z = uint(s, 0);
                        ne(s, v, z)
                    };
                    let values = RowValues {
                        keys: key_planes
                            .iter()
                            .zip(&self.layout.keys.nullable)
                            .map(|(&(values, validity), &nullable)| {
                                (load(s, values, row), nullable.then(|| valid(s, validity)))
                            })
                            .collect(),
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
                maps,
                errors,
            } => {
                let rows = declaration.row_count_raw();
                let in_range = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), row, rows));
                branch(s, in_range, |body| {
                    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(body.ctx());
                    let index_ty = ElemType::Index.to_type(body.ctx());
                    let index =
                        body.register_with_result(&CastOp::new(body.ctx_mut(), index_ty, row));
                    let record = |s: &Scope, program: &KernelProgram, flag: Value, word: usize| {
                        if !program.has_integer_arithmetic() {
                            return;
                        }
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
                        record(body, predicate, flag, i);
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
                    let as_bits = |s: &Scope, value: Value| {
                        s.register_with_result(&ReinterpretCastOp::new(s.ctx_mut(), u32_ty, value))
                    };
                    let evaluate = |s: &Scope, word: Option<Value>| {
                        let emitted = emit_scalar(&source.values, declaration, s, index);
                        let errors = source.predicates.len();
                        record(s, &source.values, emitted.overflow, errors);
                        let bits =
                            |s: &Scope, root: ExprId| as_bits(s, emitted.values[root.index()]);
                        // The lookups' word is a key column, not a root.
                        let found = usize::from(word.is_some());
                        let key_columns = self.layout.keys.columns() - found;
                        let roots = source.roots[..key_columns]
                            .iter()
                            .zip(&self.layout.keys.nullable[found..])
                            .map(|(&root, &nullable)| {
                                (
                                    bits(s, root),
                                    nullable.then(|| emitted.validities[root.index()]),
                                )
                            });
                        let values = RowValues {
                            keys: word
                                .map(|word| (word, None))
                                .into_iter()
                                .chain(roots)
                                .collect(),
                            arguments: self
                                .layout
                                .arguments
                                .iter()
                                .zip(&source.roots[key_columns..])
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
                    let key = |s: &Scope, i: usize| {
                        let program = &source.lookups[i].key;
                        let emitted = emit_scalar(program, declaration, s, index);
                        record(s, program, emitted.overflow, source.predicates.len());
                        let root = program.root().index();
                        let valid = program.output_nullable();
                        (
                            as_bits(s, emitted.values[root]),
                            valid.then(|| emitted.validities[root]),
                        )
                    };
                    let looked_up = |s: &Scope| look_up(s, maps, 0, None, &key, Box::new(evaluate));
                    match active {
                        Some(active) => branch(body, active, looked_up),
                        None => looked_up(body),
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
        let key_words = self.layout.keys.slot_words();
        let key_array = ArrayType::get(s.ctx(), atomic, (plan.slots * key_words) as usize);
        let state_array = ArrayType::get(s.ctx(), atomic, ((plan.slots + 2) * stride) as usize);
        let local_keys = s.create_shared(key_array, None);
        let local_states = s.create_shared(state_array, None);
        let lid = builtin(s, Builtin::UnitPos);
        let block = builtin(s, Builtin::CubePos);
        let step = uint(s, cube);
        let all_slots = uint(s, plan.slots + 2);
        let key_plane = uint(s, plan.slots * key_words);
        range_loop(s, lid, key_plane, step, |b, i| {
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
                find_key_slot(
                    active,
                    &self.layout.keys,
                    local_keys,
                    None,
                    &values.keys,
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
                let keys_layout = &self.layout.keys;
                branch(p, hashed, |h| {
                    if keys_layout.wide() {
                        let words = stored_wide_words(h, keys_layout, local_keys, j, true);
                        find_stored_wide(
                            h,
                            tables.keys,
                            tables.control,
                            &words,
                            tables.capacity,
                            slot_var,
                        );
                    } else {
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
                    }
                });
                let slot = p.register_with_result(&LoadOp::new(p.ctx_mut(), slot_var));
                Self::place(&self.layout, p, tables, slot, |merge, base| {
                    Self::merge_slot(
                        &self.layout,
                        merge,
                        (tables.states, base),
                        (local_states, local_base),
                        atomic_load,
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
        let key_planes: Vec<(Value, Value)> = self
            .layout
            .keys
            .nullable
            .iter()
            .map(|_| (builder.buffer(ty), builder.buffer(ty)))
            .collect();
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
            key_planes,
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
        let (numbers, (control, keys, states, errors)) = {
            let builder = declaration.builder_mut();
            let numbers: Vec<Value> = (source.lookups.iter())
                .map(|lookup| {
                    let kind = match lookup.bytes {
                        true => UIntKind::U8,
                        false => UIntKind::U16,
                    };
                    let ty = ElemType::UInt(kind).to_type(builder.scope.ctx());
                    builder.buffer(ty)
                })
                .collect();
            let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
            let atomic: cubecl::ir::pliron::r#type::TypeHandle =
                AtomicType::get(builder.scope.ctx_mut(), ty).into();
            let tables = (
                builder.buffer(atomic),
                builder.buffer(atomic),
                builder.buffer(atomic),
                // WGSL refuses atomics that nothing writes to.
                builder.buffer(if source.fallible() { atomic } else { ty }),
            );
            (numbers, tables)
        };
        let mut ordinal = || declaration.builder_mut().scalar(UIntKind::U32.into());
        let capacity_ordinal = ordinal();
        let ordinals: Vec<_> = (numbers.iter())
            .map(|_| [ordinal(), ordinal(), ordinal()])
            .collect();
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
        let scalar = |id| s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, id));
        let maps = (numbers.into_iter().zip(ordinals))
            .map(|(numbers, [low, last, weight])| Map {
                numbers,
                low: scalar(low),
                last: scalar(last),
                weight: scalar(weight),
            })
            .collect();
        let env = Env::Fused {
            declaration: &declaration,
            source,
            maps,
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

/// Words per compacted group row: the slot index, the key words, then the
/// slot's `stride` state words.
pub(crate) fn compact_row_words(layout: &GroupLayout) -> u32 {
    layout.stride + 1 + layout.keys.words()
}

/// Loads slot `slot`'s stored wide key words (after its tag) from `keys`.
fn stored_wide_words(
    s: &Scope,
    keys: &KeyLayout,
    plane: Value,
    slot: Value,
    atomic: bool,
) -> Vec<Value> {
    let width = uint(s, keys.slot_words());
    let base = mul(s, slot, width);
    (0..keys.words())
        .map(|i| {
            let offset = uint(s, i + 1);
            let index = add(s, base, offset);
            if atomic {
                atomic_load(s, plane, index)
            } else {
                load(s, plane, index)
            }
        })
        .collect()
}

/// Registers `buffers` (with their IO) and U32 `scalars`, then launches one
/// lane per item over `items`.
pub(crate) fn launch_lanes<K: CubeKernel>(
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
    guard
        .0
        .take()
        .expect("registered launcher")
        .launch(grid(client, blocks), kernel, client);
}

/// A grid of at least `blocks` cubes. WebGPU allows 65535 in a row: more of
/// them take several rows. Only for kernels whose lanes past the end of the
/// data do nothing, and that know their lane by `AbsolutePos` alone.
pub(crate) fn grid(client: &Client, blocks: u32) -> CubeCount {
    let (x, y) = rows_of(blocks, client.properties().hardware.max_cube_count.0);
    CubeCount::Static(x, y, 1)
}

/// The shortest rows of at most `limit` that hold `blocks`, and their number.
fn rows_of(blocks: u32, limit: u32) -> (u32, u32) {
    let rows = blocks.div_ceil(limit).max(1);
    (blocks.div_ceil(rows), rows)
}

#[test]
fn a_grid_holds_every_block() {
    assert_eq!(rows_of(1, 65535), (1, 1));
    assert_eq!(rows_of(65535, 65535), (65535, 1));
    assert_eq!(rows_of(65536, 65535), (32768, 2));
    assert_eq!(rows_of(131_073, 65535), (43691, 3));
    assert_eq!(rows_of(u32::MAX, u32::MAX), (u32::MAX, 1));
}

/// Device compaction (GB4): one lane per slot (`capacity + 2`). A slot with
/// rows appends one row of [`compact_row_words`] words at an atomically
/// claimed index: its slot index, key word and state words.
///
/// ABI: keys, states (read), count (one atomic word, zeroed), rows (write).
/// Scalars: capacity, row limit (rows past it are counted but not written).
///
/// With `ranked`, only the groups that can be among the first ones (see
/// [`crate::group_top`]); the ABI goes on with ranks and found (read).
pub(crate) struct GroupCompactKernel {
    pub(crate) layout: GroupLayout,
    pub(crate) ranked: bool,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}
impl GroupCompactKernel {
    /// `ranks` are the two last buffers of a `ranked` kernel.
    pub(crate) fn launch(
        self,
        capacity: u32,
        limit: u32,
        buffers: [Handle; 4],
        ranks: Option<[Handle; 2]>,
    ) {
        assert_eq!(self.ranked, ranks.is_some());
        let client = self.client.clone();
        let settings = self.settings.clone();
        let [keys, states, count, rows] = buffers;
        let mut buffers = vec![
            (keys, BufferIOAttr::ReadOnly),
            (states, BufferIOAttr::ReadOnly),
            (count, BufferIOAttr::ReadWrite),
            (rows, BufferIOAttr::WriteOnly),
        ];
        buffers.extend(
            ranks
                .into_iter()
                .flatten()
                .map(|b| (b, BufferIOAttr::ReadOnly)),
        );
        launch_lanes(
            self,
            &client,
            &settings,
            &buffers,
            &[capacity, limit],
            capacity + 2,
        );
    }
}
impl KernelMetadata for GroupCompactKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                2u32,
                "slot-key-states-rows-v2",
                self.layout.clone(),
                self.ranked,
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
        let ranks = self
            .ranked
            .then(|| (builder.buffer(ty), builder.buffer(ty)));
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
            let zero = uint(s, 0);
            let wanted = match ranks {
                // The rank of a slot without a group is 0, and none is found.
                Some((ranks, found)) => {
                    let (rank, lowest) = (load(s, ranks, slot), load(s, found, zero));
                    let below =
                        s.register_with_result(&ULessThanOp::new(s.ctx_mut(), rank, lowest));
                    let no = s.register_with_result(&IEqualOp::new(s.ctx_mut(), rank, zero));
                    let not = s.register_with_result(&BoolOrOp::new(s.ctx_mut(), below, no));
                    let one = uint(s, 1);
                    let kept = s.register_with_result(&SelectOp::new(s.ctx_mut(), not, zero, one));
                    ne(s, kept, zero)
                }
                None => ne(s, load(s, states, base), zero),
            };
            branch(s, wanted, |s| {
                let zero = uint(s, 0);
                let one = uint(s, 1);
                let at = atomic_add(s, count, zero, one);
                let fits = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), at, limit));
                branch(s, fits, |s| {
                    let key_words = self.layout.keys.words();
                    let width = uint(s, stride + 1 + key_words);
                    let row = mul(s, at, width);
                    store(s, rows, row, slot);
                    // Fixed slots have no key word; their slot index says
                    // which they are. Wide keys use no fixed slots.
                    let hashed =
                        s.register_with_result(&ULessThanOp::new(s.ctx_mut(), slot, capacity));
                    for i in 0..key_words {
                        let at = uint(s, 1 + i);
                        let key_at = add(s, row, at);
                        let zero = uint(s, 0);
                        store(s, rows, key_at, zero);
                    }
                    let layout = &self.layout;
                    branch(s, hashed, |s| {
                        if layout.keys.wide() {
                            let words = stored_wide_words(s, &layout.keys, keys, slot, false);
                            for (i, word) in words.into_iter().enumerate() {
                                let at = uint(s, 1 + i as u32);
                                let key_at = add(s, row, at);
                                store(s, rows, key_at, word);
                            }
                        } else {
                            let one = uint(s, 1);
                            let key_at = add(s, row, one);
                            let key = load(s, keys, slot);
                            store(s, rows, key_at, key);
                        }
                    });
                    for offset in 0..stride {
                        let from = uint(s, offset);
                        let from = add(s, base, from);
                        let word = load(s, states, from);
                        let to = uint(s, offset + 1 + key_words);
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

/// What [`GroupSlotsKernel`] writes of each slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SlotPlane {
    /// 1 when the slot holds a group, else 0. ABI: states (read), flags.
    Present,
    /// A column of a one-word key, and its validity: the word, or its digit
    /// when it is `packed`, plus an I64 base. Digit 0 is NULL. A `wide` column
    /// has two words, the low one first. ABI: keys, states (read), values,
    /// validity. Scalars after the capacity: divisor and radix of the digit,
    /// and the words of the base.
    Key { packed: bool, wide: bool },
}

/// A range of the slots of a table with a one-word key as the rows of a batch:
/// one lane for each slot. The two fixed slots are the last of the table.
pub(crate) struct GroupSlotsKernel {
    pub(crate) plane: SlotPlane,
    pub(crate) stride: u32,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}
impl GroupSlotsKernel {
    pub(crate) fn launch(
        self,
        capacity: u32,
        slots: &Range<u32>,
        read: &[Handle],
        write: &[Handle],
        key: [u32; 4],
    ) {
        let client = self.client.clone();
        let settings = self.settings.clone();
        let read = read.iter().map(|h| (h.clone(), BufferIOAttr::ReadOnly));
        let write = write.iter().map(|h| (h.clone(), BufferIOAttr::WriteOnly));
        let buffers: Vec<_> = read.chain(write).collect();
        let rows = slots.end - slots.start;
        let mut scalars = vec![slots.start, rows, capacity];
        if let SlotPlane::Key { .. } = self.plane {
            scalars.extend(key);
        }
        launch_lanes(self, &client, &settings, &buffers, &scalars, rows);
    }
}
impl KernelMetadata for GroupSlotsKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "slots-as-rows-v2",
                self.plane,
                self.stride,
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
impl CubeKernel for GroupSlotsKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_slots")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let (buffers, scalars) = match self.plane {
            SlotPlane::Present => (2, 3),
            SlotPlane::Key { .. } => (4, 7),
        };
        let buffers: Vec<Value> = (0..buffers).map(|_| builder.buffer(ty)).collect();
        let scalars: Vec<_> = (0..scalars)
            .map(|_| builder.scalar(UIntKind::U32.into()))
            .collect();
        let s = &builder.scope;
        let scalars: Vec<Value> = scalars
            .into_iter()
            .map(|ordinal| s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, ordinal)))
            .collect();
        let [first, rows, capacity, key @ ..] = &scalars[..] else {
            unreachable!("three scalars or more");
        };
        let (rows, capacity) = (*rows, *capacity);
        let select = |s: &Scope, condition, a, b| {
            s.register_with_result(&SelectOp::new(s.ctx_mut(), condition, a, b))
        };
        let row = builtin(s, Builtin::AbsolutePos);
        let inside = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), row, rows));
        branch(s, inside, |s| {
            let slot = add(s, row, *first);
            let (zero, one) = (uint(s, 0), uint(s, 1));
            let present = |s: &Scope, states| {
                let stride = uint(s, self.stride);
                let count = mul(s, slot, stride);
                let count = load(s, states, count);
                ne(s, count, zero)
            };
            let (packed, wide) = match self.plane {
                SlotPlane::Present => {
                    let present = present(s, buffers[0]);
                    let flag = select(s, present, one, zero);
                    store(s, buffers[1], row, flag);
                    return;
                }
                SlotPlane::Key { packed, wide } => (packed, wide),
            };
            let mut valid = present(s, buffers[1]);
            // The fixed slots have no key word: the first is for the word
            // that marks an empty slot, the second for NULL.
            let hashed = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), slot, capacity));
            let at = select(s, hashed, slot, zero);
            let word = load(s, buffers[0], at);
            let empty = uint(s, EMPTY);
            let mut word = select(s, hashed, word, empty);
            let null = add(s, capacity, one);
            let known = ne(s, slot, null);
            valid = s.register_with_result(&BoolAndOp::new(s.ctx_mut(), valid, known));
            if packed {
                word = s.register_with_result(&UDivOp::new(s.ctx_mut(), word, key[0]));
                word = s.register_with_result(&URemOp::new(s.ctx_mut(), word, key[1]));
                let known = ne(s, word, zero);
                valid = s.register_with_result(&BoolAndOp::new(s.ctx_mut(), valid, known));
            } else {
                // Unsigned from here on: `launch`'s base makes up for it.
                let sign = uint(s, SIGN);
                word = add(s, word, sign);
            }
            let low = add(s, word, key[2]);
            let value = select(s, valid, low, zero);
            if wide {
                let carry = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), low, word));
                let carry = select(s, carry, one, zero);
                let high = add(s, key[3], carry);
                let high = select(s, valid, high, zero);
                let two = uint(s, 2);
                let at = mul(s, row, two);
                store(s, buffers[2], at, value);
                let at = add(s, at, one);
                store(s, buffers[2], at, high);
            } else {
                store(s, buffers[2], row, value);
            }
            let valid = select(s, valid, one, zero);
            store(s, buffers[3], row, valid);
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid group slots IR");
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
                "open-addressing-linear-probe-fmix32;load-then-cas;merge-slot;wide-tag-v2",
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
        let old_states = builder.buffer(ty);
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
            let n = load(s, old_states, old_base);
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
                    if layout.keys.wide() {
                        let words = stored_wide_words(h, &layout.keys, old_keys, j, false);
                        find_stored_wide(h, keys, control, &words, capacity, slot_var);
                    } else {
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
                    }
                });
                let slot = p.register_with_result(&LoadOp::new(p.ctx_mut(), slot_var));
                GroupAccumulateKernel::place(layout, p, tables, slot, |merge, base| {
                    GroupAccumulateKernel::merge_slot(
                        layout,
                        merge,
                        (states, base),
                        (old_states, old_base),
                        load,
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
