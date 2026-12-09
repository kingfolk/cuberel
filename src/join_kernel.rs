//! Device hash-join kernels (TPC-H stage D1).
//!
//! The table is a row-id table: open addressing with linear probing over
//! `capacity` (a power of two) U32 slots, each [`EMPTY`] or one build row
//! index. Every build row with a valid key claims its own slot with one
//! compare-exchange, so equal keys are never merged and nothing waits on
//! another lane. Keys are compared at probe time against the build side's key
//! planes, which stay resident, so a key may span any number of words.
//!
//! A key column is a U32 plane with `width` words per row (1 for I32 and
//! Date32, 2 for I64 as little-endian low/high words). Both sides must use the
//! same column widths; equal keys hash equally because the hash covers exactly
//! the key words. A row whose key has a NULL column is invalid: it is never
//! inserted and never matches (SQL `=` semantics).
use crate::{
    cubecl_abi::LauncherGuard,
    group_kernel::EMPTY,
    ir_support::{branch, builtin, load, ptr, store, uint, while_loop},
    kernel_key::WithSettings,
};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            atomic::{AtomicCompareExchangeWeakOp, AtomicIAddOp},
            bitwise::{BitwiseAndOp, BitwiseXorOp, ShiftRightOp},
            branch::ReturnOp,
            cmp::{IEqualOp, INotEqualOp, ULessThanOp},
            general::{BoolAndOp, ReadScalarOp, SelectOp},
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
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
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

/// Probes `side` row `row` from its start slot until an empty slot or
/// `capacity` probes, calling `on_match(scope, build_row)` for each build row
/// with an equal key. `stop` (a U32 local) ends the walk early when nonzero.
#[allow(clippy::too_many_arguments)]
fn walk(
    s: &Scope,
    layout: &JoinKeyLayout,
    build: &KeyPlanes,
    slots: Value,
    side: &KeyPlanes,
    row: Value,
    capacity: Value,
    stop: Option<Value>,
    on_match: impl FnOnce(&Scope, Value),
) {
    let one = uint(s, 1);
    let mask = s.register_with_result(&ISubOp::new(s.ctx_mut(), capacity, one));
    let start = hash_row(s, layout, side, row, mask);
    let h_var = local(s, start);
    let zero = uint(s, 0);
    let n_var = local(s, zero);
    while_loop(
        s,
        |head| {
            let h = get(head, h_var);
            let slot = load(head, slots, h);
            let empty = uint(head, EMPTY);
            let occupied = ne(head, slot, empty);
            let n = get(head, n_var);
            let more = lt(head, n, capacity);
            let mut go = and(head, occupied, more);
            if let Some(stop) = stop {
                let stopped = get(head, stop);
                let zero = uint(head, 0);
                let running = eq(head, stopped, zero);
                go = and(head, go, running);
            }
            go
        },
        |step| {
            let h = get(step, h_var);
            let q = load(step, slots, h);
            let same = keys_equal(step, layout, build, q, side, row);
            branch(step, same, |hit| on_match(hit, q));
            let one = uint(step, 1);
            let next = add(step, h, one);
            let one = uint(step, 1);
            let mask = step.register_with_result(&ISubOp::new(step.ctx_mut(), capacity, one));
            let next = step.register_with_result(&BitwiseAndOp::new(step.ctx_mut(), next, mask));
            set(step, h_var, next);
            let n = get(step, n_var);
            let n = add(step, n, one);
            set(step, n_var, n);
        },
    );
}

/// Which kernel of the join to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum JoinStage {
    /// Lane per build row: claim a slot.
    /// ABI: build key planes, [build valid], slots (atomic). Scalars: rows, capacity.
    Build,
    /// Lane per build row: count rows whose key equals another row's.
    /// ABI: build key planes, [build valid], slots, control (atomic).
    /// Scalars: rows, capacity.
    Duplicates,
    /// Lane per probe row: its first matching build row (or EMPTY) and, unless
    /// `unique`, its number of matches.
    /// ABI: build key planes, slots, probe key planes, [probe valid], first,
    /// [count]. Scalars: rows, capacity.
    Probe { unique: bool },
    /// Lane per probe row: write its matching build rows from `offsets[row]`.
    /// ABI: build key planes, slots, probe key planes, [probe valid], offsets,
    /// pairs. Scalars: rows, capacity.
    Expand,
    /// Lane per probe row: set `visited[build row] = 1` for every matching
    /// build row (plain stores; every writer stores the same value).
    /// ABI: build key planes, slots, probe key planes, [probe valid],
    /// visited. Scalars: rows, capacity.
    Mark,
    /// Lane per probe row: copy the matched build row's payload words and
    /// validity (`layout` holds the payload widths), or zeros when unmatched,
    /// and write the match flag (1 or 0).
    /// ABI: first, per payload column (values, validity), match flag twice
    /// (as values and as validity: one buffer is never bound twice), per
    /// payload column (out values, out validity). Scalars: rows, capacity
    /// (unused).
    Gather,
}

pub(crate) struct JoinKernel {
    pub(crate) stage: JoinStage,
    pub(crate) layout: JoinKeyLayout,
    /// The lanes' side has a validity plane (build for Build/Duplicates,
    /// probe otherwise).
    pub(crate) nullable: bool,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}

impl JoinKernel {
    /// Registers `buffers` in ABI order and launches one lane per row.
    pub(crate) fn launch(self, buffers: &[(Handle, BufferIOAttr)], rows: u32, capacity: u32) {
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
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "row-id-linear-probe-fmix32-chain",
                self.stage,
                self.layout.clone(),
                self.nullable,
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
        let name = match self.stage {
            JoinStage::Build => "cuberel_join_build",
            JoinStage::Duplicates => "cuberel_join_duplicates",
            JoinStage::Probe { .. } => "cuberel_join_probe",
            JoinStage::Expand => "cuberel_join_expand",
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
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let r = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, r, rows);
                branch(s, inside, |s| {
                    let valid = row_valid(s, &build, r);
                    guarded(s, valid, |s| self.insert(s, &build, slots, r, capacity));
                });
                finish(s, "join build")
            }
            JoinStage::Duplicates => {
                let build = planes(&mut builder, self.nullable);
                let slots = builder.buffer(ty);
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
                        let zero = uint(s, 0);
                        let found = local(s, zero);
                        let other = build.clone();
                        walk(
                            s,
                            &layout,
                            &build,
                            slots,
                            &other,
                            r,
                            capacity,
                            Some(found),
                            |s, q| {
                                let itself = eq(s, q, r);
                                let one = uint(s, 1);
                                let zero = uint(s, 0);
                                let hit = s.register_with_result(&SelectOp::new(
                                    s.ctx_mut(),
                                    itself,
                                    zero,
                                    one,
                                ));
                                set(s, found, hit);
                            },
                        );
                        let hit = get(s, found);
                        let zero = uint(s, 0);
                        let duplicate = ne(s, hit, zero);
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
            JoinStage::Probe { unique } => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let probe = planes(&mut builder, self.nullable);
                let first = builder.buffer(ty);
                let count = (!unique).then(|| builder.buffer(ty));
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let empty = uint(s, EMPTY);
                    let first_var = local(s, empty);
                    let zero = uint(s, 0);
                    let count_var = local(s, zero);
                    let zero = uint(s, 0);
                    let stop = unique.then(|| local(s, zero));
                    let valid = row_valid(s, &probe, i);
                    guarded(s, valid, |s| {
                        walk(
                            s,
                            &layout,
                            &build,
                            slots,
                            &probe,
                            i,
                            capacity,
                            stop,
                            |s, q| {
                                let current = get(s, first_var);
                                let empty = uint(s, EMPTY);
                                let none = eq(s, current, empty);
                                let next = s.register_with_result(&SelectOp::new(
                                    s.ctx_mut(),
                                    none,
                                    q,
                                    current,
                                ));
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
                    let f = get(s, first_var);
                    store(s, first, i, f);
                    if let Some(count) = count {
                        let n = get(s, count_var);
                        store(s, count, i, n);
                    }
                });
                finish(s, "join probe")
            }
            JoinStage::Expand => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
                let probe = planes(&mut builder, self.nullable);
                let offsets = builder.buffer(ty);
                let pairs = builder.buffer(ty);
                let (rows, capacity) = scalars(&mut builder);
                let s = &builder.scope;
                let (rows, capacity) = read_scalars(s, rows, capacity);
                let i = builtin(s, Builtin::AbsolutePos);
                let inside = lt(s, i, rows);
                let layout = self.layout.clone();
                branch(s, inside, |s| {
                    let valid = row_valid(s, &probe, i);
                    guarded(s, valid, |s| {
                        let start = load(s, offsets, i);
                        let at = local(s, start);
                        walk(
                            s,
                            &layout,
                            &build,
                            slots,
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
                });
                finish(s, "join expand")
            }
            JoinStage::Mark => {
                let build = planes(&mut builder, false);
                let slots = builder.buffer(ty);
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
    /// Claim the first empty slot from `r`'s start slot. The table has at
    /// least two slots per build row, so a slot is always found within
    /// `capacity` probes.
    fn insert(&self, s: &Scope, build: &KeyPlanes, slots: Value, r: Value, capacity: Value) {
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
                let one = uint(step, 1);
                let zero = uint(step, 0);
                let flag =
                    step.register_with_result(&SelectOp::new(step.ctx_mut(), claimed, one, zero));
                set(step, done, flag);
                let one = uint(step, 1);
                let next = add(step, h, one);
                let mask = step.register_with_result(&ISubOp::new(step.ctx_mut(), capacity, one));
                let next =
                    step.register_with_result(&BitwiseAndOp::new(step.ctx_mut(), next, mask));
                set(step, h_var, next);
                let n = get(step, n_var);
                let n = add(step, n, one);
                set(step, n_var, n);
            },
        );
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
