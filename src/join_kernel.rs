//! Device hash-join kernels (TPC-H stage D1).
//!
//! The table is a key-chained row-id table: open addressing with linear
//! probing over `capacity` (a power of two) U32 slots, each [`EMPTY`] or the
//! head build row of one distinct key, and a `next` plane (one word per build
//! row) that chains the build rows sharing a key, ending in [`EMPTY`]. A build
//! row claims an empty slot with one compare-exchange, or, at the slot of an
//! equal key, becomes that key's head with one exchange and links the old
//! head. Slots only go from empty to occupied and an occupied slot's key never
//! changes, so rows with equal keys walk the same slots and meet at one slot:
//! every key occupies exactly one slot, and duplicate keys do not lengthen
//! probe sequences (G8). Keys are compared against the build side's key
//! planes, which stay resident, so a key may span any number of words.
//!
//! A key column is a U32 plane with `width` words per row (1 for I32 and
//! Date32, 2 for I64 as little-endian low/high words). Both sides must use the
//! same column widths; equal keys hash equally because the hash covers exactly
//! the key words. A row whose key has a NULL column is invalid: it is never
//! inserted and never matches (SQL `=` semantics).
use crate::{
    KernelProgram,
    abi::{BindingLayout, ScalarArgument},
    cubecl_abi::LauncherGuard,
    emitter::{ExpressionKernel, emit_scalar_at},
    group_kernel::EMPTY,
    ir_support::{branch, builtin, load, ptr, store, uint, while_loop},
    kernel_key::WithSettings,
};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            atomic::{AtomicCompareExchangeWeakOp, AtomicExchangeOp, AtomicIAddOp},
            bitwise::{BitwiseAndOp, BitwiseXorOp, ShiftRightOp},
            branch::ReturnOp,
            cmp::{IEqualOp, INotEqualOp, ULessThanOp},
            general::{BoolAndOp, CastOp, ReadScalarOp, SelectOp},
            math::{IAddOp, IMulOp, ISubOp},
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
use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Control word: build rows whose key equals another build row's key.
pub(crate) const CONTROL_DUPLICATES: usize = 0;
pub(crate) const JOIN_CONTROL_WORDS: usize = 4;

/// Words per row of each key column, in key order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct JoinKeyLayout {
    pub(crate) widths: Vec<u32>,
}

impl JoinKeyLayout {
    pub(crate) fn columns(&self) -> usize {
        self.widths.len()
    }
}

/// One side's key planes as kernel values, plus its optional validity plane.
#[derive(Clone)]
struct KeyPlanes {
    planes: Vec<Value>,
    valid: Option<Value>,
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

fn and(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&BoolAndOp::new(s.ctx_mut(), a, b))
}

fn lt(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&ULessThanOp::new(s.ctx_mut(), a, b))
}

fn local(s: &Scope, value: Value) -> Value {
    let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    let var = s.create_local_mut(ty, None);
    s.register(&StoreOp::new(s.ctx_mut(), var, value));
    var
}

fn get(s: &Scope, var: Value) -> Value {
    s.register_with_result(&LoadOp::new(s.ctx_mut(), var))
}

fn set(s: &Scope, var: Value, value: Value) {
    s.register(&StoreOp::new(s.ctx_mut(), var, value));
}

/// Word `k` of `row` in a plane with `width` words per row.
fn word(s: &Scope, plane: Value, row: Value, width: u32, k: u32) -> Value {
    if width == 1 {
        return load(s, plane, row);
    }
    let w = uint(s, width);
    let base = mul(s, row, w);
    let k = uint(s, k);
    let at = add(s, base, k);
    load(s, plane, at)
}

/// murmur3 fmix32.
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

/// The start slot of `row`'s key: fmix32 chained over every key word.
fn hash_row(s: &Scope, layout: &JoinKeyLayout, side: &KeyPlanes, row: Value, mask: Value) -> Value {
    let mut h = uint(s, HASH_SEED);
    for (&plane, &width) in side.planes.iter().zip(&layout.widths) {
        for k in 0..width {
            let w = word(s, plane, row, width, k);
            let x = s.register_with_result(&BitwiseXorOp::new(s.ctx_mut(), h, w));
            h = fmix32(s, x);
        }
    }
    s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), h, mask))
}

const HASH_SEED: u32 = 0x9e37_79b9;

/// Whether build row `q`'s key equals `side` row `row`'s key.
fn keys_equal(
    s: &Scope,
    layout: &JoinKeyLayout,
    build: &KeyPlanes,
    q: Value,
    side: &KeyPlanes,
    row: Value,
) -> Value {
    let mut all: Option<Value> = None;
    for ((&b, &p), &width) in build.planes.iter().zip(&side.planes).zip(&layout.widths) {
        for k in 0..width {
            let x = word(s, b, q, width, k);
            let y = word(s, p, row, width, k);
            let same = eq(s, x, y);
            all = Some(match all {
                Some(all) => and(s, all, same),
                None => same,
            });
        }
    }
    all.expect("at least one key word")
}

/// Whether `row` of `side` has a valid key (always true without a plane).
fn row_valid(s: &Scope, side: &KeyPlanes, row: Value) -> Option<Value> {
    side.valid.map(|valid| {
        let v = load(s, valid, row);
        let zero = uint(s, 0);
        ne(s, v, zero)
    })
}

fn guarded(s: &Scope, condition: Option<Value>, f: impl FnOnce(&Scope)) {
    match condition {
        Some(condition) => branch(s, condition, f),
        None => f(s),
    }
}

/// The head build row of `side` row `row`'s key, or [`EMPTY`]: walks from
/// the key's start slot until an empty slot, the slot of an equal key, or
/// `capacity` probes.
fn find_head(
    s: &Scope,
    layout: &JoinKeyLayout,
    build: &KeyPlanes,
    slots: Value,
    side: &KeyPlanes,
    row: Value,
    capacity: Value,
) -> Value {
    let one = uint(s, 1);
    let mask = s.register_with_result(&ISubOp::new(s.ctx_mut(), capacity, one));
    let start = hash_row(s, layout, side, row, mask);
    let h_var = local(s, start);
    let zero = uint(s, 0);
    let n_var = local(s, zero);
    let empty = uint(s, EMPTY);
    let head = local(s, empty);
    let zero = uint(s, 0);
    let done = local(s, zero);
    while_loop(
        s,
        |c| {
            let h = get(c, h_var);
            let slot = load(c, slots, h);
            let empty = uint(c, EMPTY);
            let occupied = ne(c, slot, empty);
            let n = get(c, n_var);
            let more = lt(c, n, capacity);
            let d = get(c, done);
            let zero = uint(c, 0);
            let open = eq(c, d, zero);
            let go = and(c, occupied, more);
            and(c, go, open)
        },
        |step| {
            let h = get(step, h_var);
            let q = load(step, slots, h);
            let same = keys_equal(step, layout, build, q, side, row);
            branch(step, same, |hit| {
                set(hit, head, q);
                let one = uint(hit, 1);
                set(hit, done, one);
            });
            let one = uint(step, 1);
            let next = add(step, h, one);
            let mask = step.register_with_result(&ISubOp::new(step.ctx_mut(), capacity, one));
            let next = step.register_with_result(&BitwiseAndOp::new(step.ctx_mut(), next, mask));
            set(step, h_var, next);
            let n = get(step, n_var);
            let n = add(step, n, one);
            set(step, n_var, n);
        },
    );
    get(s, head)
}

/// Calls `on_match(scope, build_row)` for every build row with `side` row
/// `row`'s key: the key's chain from its head. `stop` (a U32 local) ends the
/// chain early when nonzero.
#[allow(clippy::too_many_arguments)]
fn walk(
    s: &Scope,
    layout: &JoinKeyLayout,
    build: &KeyPlanes,
    slots: Value,
    next: Value,
    side: &KeyPlanes,
    row: Value,
    capacity: Value,
    stop: Option<Value>,
    on_match: impl FnOnce(&Scope, Value),
) {
    let head = find_head(s, layout, build, slots, side, row, capacity);
    let c_var = local(s, head);
    while_loop(
        s,
        |c| {
            let row = get(c, c_var);
            let empty = uint(c, EMPTY);
            let mut go = ne(c, row, empty);
            if let Some(stop) = stop {
                let stopped = get(c, stop);
                let zero = uint(c, 0);
                let running = eq(c, stopped, zero);
                go = and(c, go, running);
            }
            go
        },
        |step| {
            let q = get(step, c_var);
            on_match(step, q);
            let q = get(step, c_var);
            let after = load(step, next, q);
            set(step, c_var, after);
        },
    );
}

/// Walk `side` row `row`'s matches (all of them, or only the first when
/// `unique`): returns locals holding its first matching build row (or
/// EMPTY) and its match count. An invalid row has no matches.
#[allow(clippy::too_many_arguments)]
fn matches_of(
    s: &Scope,
    layout: &JoinKeyLayout,
    build: &KeyPlanes,
    slots: Value,
    next: Value,
    side: &KeyPlanes,
    row: Value,
    capacity: Value,
    unique: bool,
) -> (Value, Value) {
    let empty = uint(s, EMPTY);
    let first_var = local(s, empty);
    let zero = uint(s, 0);
    let count_var = local(s, zero);
    let zero = uint(s, 0);
    let stop = unique.then(|| local(s, zero));
    let valid = row_valid(s, side, row);
    guarded(s, valid, |s| {
        walk(
            s,
            layout,
            build,
            slots,
            next,
            side,
            row,
            capacity,
            stop,
            |s, q| {
                let current = get(s, first_var);
                let empty = uint(s, EMPTY);
                let none = eq(s, current, empty);
                let next = s.register_with_result(&SelectOp::new(s.ctx_mut(), none, q, current));
                set(s, first_var, next);
                let n = get(s, count_var);
                let one = uint(s, 1);
                let n = add(s, n, one);
                set(s, count_var, n);
                if let Some(stop) = stop {
                    let one = uint(s, 1);
                    set(s, stop, one);
                }
            },
        );
    });
    (first_var, count_var)
}

/// Which kernel of the join to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum JoinStage {
    /// Lane per build row: claim a slot or join its key's chain.
    /// ABI: build key planes, [build valid], slots (atomic), next. Scalars:
    /// rows, capacity.
    Build,
    /// Lane per build row: count rows whose key equals another row's.
    /// ABI: build key planes, [build valid], slots, next, control (atomic).
    /// Scalars: rows, capacity.
    Duplicates,
    /// Lane per probe row of a table with unique keys: its matching build
    /// row, or EMPTY.
    /// ABI: build key planes, slots, next, probe key planes, [probe valid],
    /// first. Scalars: rows, capacity.
    Probe,
    /// As Probe, with original source row IDs and device selection count
    /// before the output plane. Launch over selection capacity.
    SelectedProbe,
    MatchMask,
    /// Lane per probe row: a row with matches takes the next entry of `list`
    /// (atomic `cursor[0]`) and writes (row, first match, match count) there,
    /// three words; unmatched rows write nothing.
    /// ABI: build key planes, slots, next, probe key planes, [probe valid],
    /// cursor (atomic), list. Scalars: rows, capacity.
    Compact,
    /// Lane per listed probe row: write the build rows matching probe row
    /// `rows[lane]` from `offsets[lane]`. Listed rows have matches, so the
    /// probe validity plane is not bound.
    /// ABI: build key planes, slots, next, probe key planes, rows, offsets,
    /// pairs. Scalars: listed rows, capacity.
    ExpandRows,
    /// Lane per probe row: set `visited[build row] = 1` for every matching
    /// build row (plain stores; every writer stores the same value). With a
    /// [`JoinPairFilter`], only for the matching build rows whose pair
    /// passes it.
    /// ABI: [the filter layout's read-only inputs], build key planes, slots,
    /// next, probe key planes, [probe valid], visited. Scalars: [the filter
    /// layout's scalars], rows, capacity.
    Mark,
    /// Lane per probe row: copy the matched build row's payload words and
    /// validity (`layout` holds the payload widths), or zeros when unmatched,
    /// and write the match flag (1 or 0).
    /// ABI: first, per payload column (values, validity), match flag twice
    /// (as values and as validity: one buffer is never bound twice), per
    /// payload column (out values, out validity). Scalars: rows, capacity
    /// (unused).
    Gather,
    // Append new stages to preserve the identities of existing join kernels.
    SelectedPairs,
}

/// A join filter evaluated per (probe row, build row) pair: `program` reads
/// the columns in `build` at the build row and its other columns at the
/// probe row. A pair passes when the result is TRUE (not FALSE or NULL).
/// The program raises no row errors.
pub(crate) struct JoinPairFilter {
    pub(crate) program: KernelProgram,
    /// Input ABI of `program` (read-only inputs and scalars only).
    pub(crate) layout: BindingLayout,
    /// Indices (in `program`'s schema) of the build columns.
    pub(crate) build: BTreeSet<usize>,
}

pub(crate) struct JoinKernel {
    pub(crate) stage: JoinStage,
    pub(crate) layout: JoinKeyLayout,
    /// The lanes' side has a validity plane (build for Build/Duplicates,
    /// probe otherwise).
    pub(crate) nullable: bool,
    /// Mark only: the pairs to mark.
    pub(crate) filter: Option<Arc<JoinPairFilter>>,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}

impl JoinKernel {
    /// Registers `buffers` in ABI order and launches one lane per row.
    pub(crate) fn launch(self, buffers: &[(Handle, BufferIOAttr)], rows: u32, capacity: u32) {
        self.launch_with(buffers, &[], rows, capacity);
    }

    /// [`Self::launch`] with the filter layout's bound scalars first.
    pub(crate) fn launch_with(
        self,
        buffers: &[(Handle, BufferIOAttr)],
        filter_scalars: &[ScalarArgument],
        rows: u32,
        capacity: u32,
    ) {
        let client = self.client.clone();
        let settings = self.settings.clone();
        let mut guard = LauncherGuard(Some(KernelLauncher::new(settings.clone())));
        let launcher = guard.0.as_mut().expect("fresh launcher");
        for (handle, attr) in buffers {
            assert_eq!(handle.service, client.service_id());
            launcher.declare_io(*attr);
            // SAFETY: the join table allocates every plane with the words its
            // kernel indexes (rows × width key words, `capacity` slots, one
            // word per probe row for outputs) and initializes what it reads.
            launcher.register_buffer(
                unsafe {
                    BufferArg::from_raw_parts(handle.clone(), handle.size_in_used() as usize / 4)
                },
                4,
                1,
            );
        }
        for scalar in filter_scalars {
            match *scalar {
                ScalarArgument::U32(v) => launcher.register_scalar(v),
                ScalarArgument::F32(v) => launcher.register_scalar(v),
                ScalarArgument::I32(v) => launcher.register_scalar(v),
                ScalarArgument::I64(v) => launcher.register_scalar(v),
            }
        }
        launcher.register_scalar(rows);
        launcher.register_scalar(capacity);
        let blocks = rows.div_ceil(settings.cube_dim.x).max(1);
        guard.0.take().expect("registered launcher").launch(
            CubeCount::Static(blocks, 1, 1),
            self,
            &client,
        );
    }
}

impl KernelMetadata for JoinKernel {
    fn id(&self) -> KernelId {
        let filter = self.filter.as_ref().map(|f| {
            (
                ExpressionKernel::new(
                    f.program.clone(),
                    self.client.clone(),
                    self.settings.clone(),
                    self.definitions.clone(),
                )
                .identity(),
                f.layout.clone(),
                f.build.iter().copied().collect::<Vec<_>>(),
            )
        });
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "row-id-linear-probe-fmix32-chain",
                self.stage,
                self.layout.clone(),
                self.nullable,
                filter,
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

impl CubeKernel for JoinKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        if let Some(filter) = &self.filter {
            assert!(matches!(self.stage, JoinStage::Mark), "filters mark only");
            return self.define_filtered_mark(filter);
        }
        let name = match self.stage {
            JoinStage::Build => "cuberel_join_build",
            JoinStage::Duplicates => "cuberel_join_duplicates",
            JoinStage::Probe => "cuberel_join_probe",
            JoinStage::SelectedProbe => "cuberel_join_selected_probe",
            JoinStage::MatchMask => "cuberel_join_match_mask",
            JoinStage::SelectedPairs => "cuberel_join_selected_pairs",
            JoinStage::Compact => "cuberel_join_compact",
            JoinStage::ExpandRows => "cuberel_join_expand_rows",
            JoinStage::Mark => "cuberel_join_mark",
            JoinStage::Gather => "cuberel_join_gather",
        };
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name(name)),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let atomic = AtomicType::get(builder.scope.ctx_mut(), ty).into();
        let columns = self.layout.columns();
        let planes = |builder: &mut KernelBuilder, valid: bool| KeyPlanes {
            planes: (0..columns).map(|_| builder.buffer(ty)).collect(),
            valid: valid.then(|| builder.buffer(ty)),
        };
        match self.stage {
            JoinStage::Build => {
                let build = planes(&mut builder, self.nullable);
                let slots = builder.buffer(atomic);
                let next = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let r = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, r, rows);
                branch(s, inside, |s| {
                    let valid = row_valid(s, &build, r);
                    guarded(s, valid, |s| {
                        self.insert(s, &build, slots, next, r, capacity)
                    });
                });
                finish(s, "join build")
            }
            JoinStage::Duplicates => {
                let build = planes(&mut builder, self.nullable);
                let slots = builder.buffer(ty);
                let next = builder.buffer(ty);
                let control = builder.buffer(atomic);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let r = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, r, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let valid = row_valid(s, &build, r);
                    guarded(s, valid, |s| {
                        // In a chain of two or more rows every row but the
                        // tail has a successor and the tail is not the head.
                        let head = find_head(s, &layout, &build, slots, &build, r, capacity);
                        let after = load(s, next, r);
                        let empty = uint(s, EMPTY);
                        let linked = ne(s, after, empty);
                        let other = ne(s, head, r);
                        let duplicate =
                            s.register_with_result(&cubecl::ir::dialect::general::BoolOrOp::new(
                                s.ctx_mut(),
                                linked,
                                other,
                            ));
                        branch(s, duplicate, |s| {
                            let at = uint(s, CONTROL_DUPLICATES as u32);
                            let p = ptr(s, control, at);
                            let one = uint(s, 1);
                            s.register_with_result(&AtomicIAddOp::new(s.ctx_mut(), p, one));
                        });
                    });
                });
                finish(s, "join duplicates")
            }
            JoinStage::Probe => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let next = builder.buffer(ty);
                let probe = planes(&mut builder, self.nullable);
                let first = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let (first_var, _) =
                        matches_of(s, &layout, &build, slots, next, &probe, i, capacity, true);
                    let f = get(s, first_var);
                    store(s, first, i, f);
                });
                finish(s, "join probe")
            }
            JoinStage::SelectedProbe => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let next = builder.buffer(ty);
                let probe = planes(&mut builder, false);
                let ids = builder.buffer(ty);
                let count = builder.buffer(ty);
                let first = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (_, capacity) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let zero = uint(s, 0);
                let n = load(s, count, zero);
                let inside = lt(s, i, n);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let row = load(s, ids, i);
                    let (first_var, _) =
                        matches_of(s, &layout, &build, slots, next, &probe, row, capacity, true);
                    let f = get(s, first_var);
                    store(s, first, i, f);
                });
                finish(s, "selected join probe")
            }
            JoinStage::SelectedPairs => {
                let ids = builder.buffer(ty);
                let first = builder.buffer(ty);
                let slots = builder.buffer(ty);
                let count = builder.buffer(ty);
                let probe_out = builder.buffer(ty);
                let build_out = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let _ = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let zero = uint(s, 0);
                let n = load(s, count, zero);
                let inside = lt(s, i, n);
                branch(s, inside, |s| {
                    let slot = load(s, slots, i);
                    let row = load(s, ids, slot);
                    let build = load(s, first, slot);
                    store(s, probe_out, i, row);
                    store(s, build_out, i, build);
                });
                finish(s, "selected join pairs")
            }
            JoinStage::MatchMask => {
                let first = builder.buffer(ty);
                let count = builder.buffer(ty);
                let mask = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, _) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                branch(s, inside, |s| {
                    let zero = uint(s, 0);
                    let flag = local(s, zero);
                    let n = load(s, count, zero);
                    let active = lt(s, i, n);
                    branch(s, active, |s| {
                        let first = load(s, first, i);
                        let empty = uint(s, EMPTY);
                        let matched = ne(s, first, empty);
                        branch(s, matched, |s| {
                            let one = uint(s, 1);
                            set(s, flag, one);
                        });
                    });
                    let value = get(s, flag);
                    store(s, mask, i, value);
                });
                finish(s, "join match mask")
            }
            JoinStage::Compact => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let next = builder.buffer(ty);
                let probe = planes(&mut builder, self.nullable);
                let cursor = builder.buffer(atomic);
                let list = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let (first_var, count_var) =
                        matches_of(s, &layout, &build, slots, next, &probe, i, capacity, false);
                    let n = get(s, count_var);
                    let zero = uint(s, 0);
                    let any = ne(s, n, zero);
                    branch(s, any, |s| {
                        let zero = uint(s, 0);
                        let p = ptr(s, cursor, zero);
                        let one = uint(s, 1);
                        let entry = s.register_with_result(&AtomicIAddOp::new(s.ctx_mut(), p, one));
                        let three = uint(s, 3);
                        let base = mul(s, entry, three);
                        store(s, list, base, i);
                        let one = uint(s, 1);
                        let at = add(s, base, one);
                        let f = get(s, first_var);
                        store(s, list, at, f);
                        let two = uint(s, 2);
                        let at = add(s, base, two);
                        let n = get(s, count_var);
                        store(s, list, at, n);
                    });
                });
                finish(s, "join compact")
            }
            JoinStage::ExpandRows => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let next = builder.buffer(ty);
                let probe = planes(&mut builder, false);
                let listed = builder.buffer(ty);
                let offsets = builder.buffer(ty);
                let pairs = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let lane = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, lane, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let i = load(s, listed, lane);
                    let start = load(s, offsets, lane);
                    let at = local(s, start);
                    walk(
                        s,
                        &layout,
                        &build,
                        slots,
                        next,
                        &probe,
                        i,
                        capacity,
                        None,
                        |s, q| {
                            let o = get(s, at);
                            store(s, pairs, o, q);
                            let one = uint(s, 1);
                            let o = add(s, o, one);
                            set(s, at, o);
                        },
                    );
                });
                finish(s, "join expand rows")
            }
            JoinStage::Mark => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let next = builder.buffer(ty);
                let probe = planes(&mut builder, self.nullable);
                let visited = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let valid = row_valid(s, &probe, i);
                    guarded(s, valid, |s| {
                        walk(
                            s,
                            &layout,
                            &build,
                            slots,
                            next,
                            &probe,
                            i,
                            capacity,
                            None,
                            |s, q| {
                                let one = uint(s, 1);
                                store(s, visited, q, one);
                            },
                        );
                    });
                });
                finish(s, "join mark")
            }
            JoinStage::Gather => {
                let first = builder.buffer(ty);
                let inputs: Vec<(Value, Value)> = (0..columns)
                    .map(|_| (builder.buffer(ty), builder.buffer(ty)))
                    .collect();
                let flag = builder.buffer(ty);
                let flag_valid = builder.buffer(ty);
                let outputs: Vec<(Value, Value)> = (0..columns)
                    .map(|_| (builder.buffer(ty), builder.buffer(ty)))
                    .collect();
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, _) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                let widths = self.layout.widths.clone();
                branch(s, inside, |s| {
                    let b = load(s, first, i);
                    let empty = uint(s, EMPTY);
                    let matched = ne(s, b, empty);
                    let one = uint(s, 1);
                    let zero = uint(s, 0);
                    let m = s.register_with_result(&SelectOp::new(s.ctx_mut(), matched, one, zero));
                    store(s, flag, i, m);
                    store(s, flag_valid, i, m);
                    // Unmatched rows read build row 0 (every plane has a
                    // word) and keep zeros.
                    let zero = uint(s, 0);
                    let at = s.register_with_result(&SelectOp::new(s.ctx_mut(), matched, b, zero));
                    for ((&(values, valid), &(out, out_valid)), &width) in
                        inputs.iter().zip(&outputs).zip(&widths)
                    {
                        for k in 0..width {
                            let w = word(s, values, at, width, k);
                            let zero = uint(s, 0);
                            let w = s.register_with_result(&SelectOp::new(
                                s.ctx_mut(),
                                matched,
                                w,
                                zero,
                            ));
                            let to = if width == 1 {
                                i
                            } else {
                                let wv = uint(s, width);
                                let base = mul(s, i, wv);
                                let k = uint(s, k);
                                add(s, base, k)
                            };
                            store(s, out, to, w);
                        }
                        let v = load(s, valid, at);
                        let zero = uint(s, 0);
                        let v =
                            s.register_with_result(&SelectOp::new(s.ctx_mut(), matched, v, zero));
                        store(s, out_valid, i, v);
                    }
                });
                finish(s, "join gather")
            }
        }
        builder.build()
    }
}

impl JoinKernel {
    /// From `r`'s start slot, claim the first empty slot (`r` heads a new
    /// key; `next[r] = EMPTY`) or, at the slot of an equal key, exchange `r`
    /// in as the key's head and link the old head (`next[r] = old`). The
    /// table has at least two slots per build row, so one of the two happens
    /// within `capacity` probes.
    fn insert(
        &self,
        s: &Scope,
        build: &KeyPlanes,
        slots: Value,
        next: Value,
        r: Value,
        capacity: Value,
    ) {
        let one = uint(s, 1);
        let mask = s.register_with_result(&ISubOp::new(s.ctx_mut(), capacity, one));
        let start = hash_row(s, &self.layout, build, r, mask);
        let h_var = local(s, start);
        let zero = uint(s, 0);
        let done = local(s, zero);
        let zero = uint(s, 0);
        let n_var = local(s, zero);
        while_loop(
            s,
            |head| {
                let d = get(head, done);
                let zero = uint(head, 0);
                let open = eq(head, d, zero);
                let n = get(head, n_var);
                let more = lt(head, n, capacity);
                and(head, open, more)
            },
            |step| {
                let h = get(step, h_var);
                let p = ptr(step, slots, h);
                let empty = uint(step, EMPTY);
                let old = step.register_with_result(&AtomicCompareExchangeWeakOp::new(
                    step.ctx_mut(),
                    p,
                    empty,
                    r,
                ));
                let empty = uint(step, EMPTY);
                let claimed = eq(step, old, empty);
                branch(step, claimed, |s| {
                    let empty = uint(s, EMPTY);
                    store(s, next, r, empty);
                    let one = uint(s, 1);
                    set(s, done, one);
                });
                let empty = uint(step, EMPTY);
                let taken = ne(step, old, empty);
                branch(step, taken, |s| {
                    let same = keys_equal(s, &self.layout, build, old, build, r);
                    branch(s, same, |s| {
                        let h = get(s, h_var);
                        let p = ptr(s, slots, h);
                        let previous =
                            s.register_with_result(&AtomicExchangeOp::new(s.ctx_mut(), p, r));
                        store(s, next, r, previous);
                        let one = uint(s, 1);
                        set(s, done, one);
                    });
                });
                let one = uint(step, 1);
                let following = add(step, h, one);
                let mask = step.register_with_result(&ISubOp::new(step.ctx_mut(), capacity, one));
                let following =
                    step.register_with_result(&BitwiseAndOp::new(step.ctx_mut(), following, mask));
                set(step, h_var, following);
                let n = get(step, n_var);
                let n = add(step, n, one);
                set(step, n_var, n);
            },
        );
    }
}

impl JoinKernel {
    /// [`JoinStage::Mark`] with a pair filter: the filter layout's inputs
    /// are declared first, then the mark ABI.
    fn define_filtered_mark(&self, filter: &JoinPairFilter) -> KernelDefinition {
        let mut declaration = filter
            .layout
            .declare_inputs(
                &self.client,
                self.settings
                    .clone()
                    .kernel_name(self.id().entrypoint_name("cuberel_join_mark_filtered")),
            )
            .expect("trusted join filter layout");
        let columns = self.layout.columns();
        let (build, slots, next, probe, visited, (rows, capacity)) = {
            let builder = declaration.builder_mut();
            let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
            let build = KeyPlanes {
                planes: (0..columns).map(|_| builder.buffer(ty)).collect(),
                valid: None,
            };
            let slots = builder.buffer(ty);
            let next = builder.buffer(ty);
            let probe = KeyPlanes {
                planes: (0..columns).map(|_| builder.buffer(ty)).collect(),
                valid: self.nullable.then(|| builder.buffer(ty)),
            };
            let visited = builder.buffer(ty);
            (build, slots, next, probe, visited, scalars(builder))
        };
        let s = declaration.scope();
        // No contraction, reassociation, or assumptions about finite inputs.
        s.state_mut().modes.fp_math_mode = Default::default();
        let (rows, capacity) = read_scalars(s, rows, capacity);
        let i = builtin(s, Builtin::AbsolutePos);
        let inside = lt(s, i, rows);
        let layout = self.layout.clone();
        let root = filter.program.root().index();
        branch(s, inside, |s| {
            let valid = row_valid(s, &probe, i);
            guarded(s, valid, |s| {
                walk(
                    s,
                    &layout,
                    &build,
                    slots,
                    next,
                    &probe,
                    i,
                    capacity,
                    None,
                    |s, q| {
                        let index_ty = ElemType::Index.to_type(s.ctx());
                        let at_probe =
                            s.register_with_result(&CastOp::new(s.ctx_mut(), index_ty, i));
                        let at_build =
                            s.register_with_result(&CastOp::new(s.ctx_mut(), index_ty, q));
                        let emitted = emit_scalar_at(&filter.program, &declaration, s, &|id| {
                            if filter.build.contains(&id.index()) {
                                at_build
                            } else {
                                at_probe
                            }
                        });
                        let pass = and(s, emitted.values[root], emitted.validities[root]);
                        branch(s, pass, |s| {
                            let one = uint(s, 1);
                            store(s, visited, q, one);
                        });
                    },
                );
            });
        });
        finish(s, "join filtered mark");
        declaration.build()
    }
}

fn scalars(builder: &mut KernelBuilder) -> (usize, usize) {
    (
        builder.scalar(UIntKind::U32.into()),
        builder.scalar(UIntKind::U32.into()),
    )
}

fn read_scalars(s: &Scope, rows: usize, capacity: usize) -> (Value, Value) {
    let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    (
        s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, rows)),
        s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, capacity)),
    )
}

fn finish(s: &Scope, what: &str) {
    s.register(&ReturnOp::new(s.ctx_mut()));
    verify_operation(s.state().module.get_operation(), s.ctx())
        .unwrap_or_else(|e| panic!("invalid {what} IR: {e:?}"));
}
