//! Exact integer-state multi-row accumulation with grouped merge dispatches.
//! F32 reduction trees and the Pairwise kernels live in the parent/reference path.
use super::{AggregateState, Dependency, DeviceAggregates, Entry, FusedPlan, Spec};
use crate::kernel_key::WithSettings;
use crate::{
    Aggregate, DeviceBatch, ExecutionError, Executor, Parameters,
    abi::{BufferAccess, BufferSource},
    cubecl_abi::LauncherGuard,
    emitter::emit_scalar,
    executor::SubmittedExpression,
    ir_support::{barrier, branch, builtin, load, range_loop, store, uint},
    reduction_kernel::{ReductionKind, combine, combine_i64},
};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            bitwise::ShiftLeftOp,
            branch::ReturnOp,
            cmp::{IEqualOp, UGreaterThanOp, ULessThanOp},
            general::{BoolAndOp, CastOp, ReadScalarOp, ReinterpretCastOp, SelectOp},
            math::{IAddOp, IMulOp, URemOp},
            memory::{LoadOp, StoreOp},
        },
        pliron::{op::Op, operation::verify_operation, value::Value},
        types::ArrayType,
    },
    prelude::{
        BufferArg, BufferIOAttr, CubeCount, CubeKernel, ElemType, KernelBuilder, KernelDefinition,
        KernelId, KernelLauncher, KernelMetadata, Scope,
    },
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

pub(super) const ROWS_PER_LANE: u32 = 8;

/// Counts first, then payload words. Identical merged roots have identical
/// validity, and root-less predicate row count forms a separate group.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct StateShape {
    counts: Vec<usize>,
    roots: Vec<Option<crate::ExprId>>,
    lows: Vec<Option<usize>>,
    highs: Vec<Option<usize>>,
    pub(super) words: usize,
}
impl StateShape {
    pub(super) fn new(specs: &[Spec]) -> Self {
        let mut groups = BTreeMap::new();
        let mut roots = Vec::new();
        let counts = specs
            .iter()
            .map(|s| {
                *groups.entry(s.root.map(|r| r.index())).or_insert_with(|| {
                    let i = roots.len();
                    roots.push(s.root);
                    i
                })
            })
            .collect();
        let mut words = roots.len();
        let mut slot = || {
            let i = words;
            words += 1;
            i
        };
        let lows = specs
            .iter()
            .map(|s| (s.kind != ReductionKind::Count).then(&mut slot))
            .collect();
        let highs = specs
            .iter()
            .map(|s| s.kind.needs_high().then(&mut slot))
            .collect();
        Self {
            counts,
            roots,
            lows,
            highs,
            words,
        }
    }
}

/// For the proofs: the kernel of the first level or of the others, and the
/// places of count, low and high word of each state among its words.
#[cfg(all(test, feature = "cpu"))]
pub(super) fn describe(
    plan: &FusedPlan,
    executor: &Executor,
    merge: bool,
) -> (KernelDefinition, Vec<(usize, Option<usize>, Option<usize>)>) {
    let shape = plan.multirow.as_ref().expect("multi-row plan");
    let words = (0..plan.specs.len())
        .map(|i| (shape.counts[i], shape.lows[i], shape.highs[i]))
        .collect();
    (OwnedKernel::new(plan, executor, merge).define(), words)
}

pub(super) fn submit(
    plan: FusedPlan,
    executor: &Executor,
    batch: &DeviceBatch,
    aggregates: &[(&str, Aggregate)],
    parameters: &Parameters,
) -> Result<DeviceAggregates, ExecutionError> {
    let shape = plan.multirow.as_ref().expect("multi-row plan");
    let mut retained = Vec::new();
    let mut state = Vec::new();
    // Every plane of this request in one runtime allocation call: each
    // separate allocation is a synchronous round trip to the device thread,
    // queued behind the window's earlier uploads.
    debug_assert!(
        plan.reduction
            .levels
            .first()
            .is_none_or(|&(rows, _)| rows == batch.row_count())
    );
    let mut planes = executor
        .allocate_grouped(&plan.state_planes(), plan.state_alignment)
        .into_iter();
    let nonempty = batch.row_count() != 0;
    let pred_error = (plan.predicate_error && nonempty).then(|| planes.next().expect("plane"));
    let arg_error = (plan.argument_error && nonempty).then(|| planes.next().expect("plane"));
    for (level, &(rows, blocks)) in plan.reduction.levels.iter().enumerate() {
        let next: Vec<_> = (0..shape.words)
            .map(|_| planes.next().expect("state plane"))
            .collect();
        let mut inputs = if level == 0 {
            plan.layout
                .buffers()
                .iter()
                .filter(|s| s.access() == BufferAccess::ReadOnly)
                .map(|s| match s.source() {
                    BufferSource::Column(_) => batch.value_handle(s.name()),
                    BufferSource::ColumnValidity(_) => batch.validity_handle(s.name()),
                    _ => unreachable!("immutable input"),
                })
                .collect::<Vec<_>>()
        } else {
            state.clone()
        };
        let input_count = inputs.len();
        inputs.extend(next.iter().cloned());
        if level == 0 {
            inputs.extend(pred_error.iter().cloned());
            inputs.extend(arg_error.iter().cloned());
        }
        retained.extend(inputs.iter().cloned());
        let kernel = OwnedKernel::new(&plan, executor, level != 0);
        let mut guard = LauncherGuard(Some(KernelLauncher::new(executor.settings())));
        let launcher = guard.0.as_mut().expect("fresh launcher");
        for (i, h) in inputs.into_iter().enumerate() {
            launcher.declare_io(if i < input_count {
                BufferIOAttr::ReadOnly
            } else {
                BufferIOAttr::WriteOnly
            });
            // SAFETY: preflight sizes every owned word plane; first-stage row
            // loads are independently guarded, merge inputs are fully initialized.
            let len = h.size_in_used() as usize / 4;
            launcher.register_buffer(unsafe { BufferArg::from_raw_parts(h, len) }, 4, 1);
        }
        if level == 0 {
            for scalar in plan
                .layout
                .bind_scalars(plan.layout.extent(u64::from(rows))?, parameters)?
            {
                scalar.register(launcher, &executor.client);
            }
        } else {
            launcher.register_scalar(rows);
        }
        // Kernel owns its complete structural definition; no borrowed plan or
        // input memory escapes this submission boundary.
        guard.0.take().expect("registered launcher").launch(
            CubeCount::Static(blocks, 1, 1),
            kernel,
            &executor.client,
        );
        executor.counters.launches.fetch_add(1, Ordering::Relaxed);
        state = next;
    }
    let entries = aggregates
        .iter()
        .zip(&plan.entry_states)
        .map(|((name, a), index)| Entry {
            name: (*name).into(),
            kind: a.kind().expect("preflight"),
            state: index.and_then(|i| {
                (!state.is_empty()).then(|| {
                    let count = state[shape.counts[i]].clone();
                    AggregateState {
                        low: shape.lows[i]
                            .map(|s| state[s].clone())
                            .unwrap_or_else(|| count.clone()),
                        high: shape.highs[i].map(|s| state[s].clone()),
                        count,
                    }
                })
            }),
        })
        .collect();
    let row_count_state = plan
        .row_state
        .and_then(|i| state.get(shape.counts[i]).cloned());
    let checked = |error| SubmittedExpression {
        rows: batch.row_count(),
        values: None,
        validity: None,
        error,
        retained: retained.clone(),
    };
    let dependencies = arg_error
        .map(|h| vec![Dependency::Dense(Arc::new(checked(Some(h))))])
        .unwrap_or_default();
    let predicate_checks = pred_error
        .map(|h| vec![checked(Some(h))])
        .unwrap_or_default();
    Ok(DeviceAggregates {
        client: executor.client.clone(),
        counters: executor.counters.clone(),
        rows: batch.row_count(),
        selection: None,
        entries: Arc::new(entries),
        dependencies: Arc::new(dependencies),
        retained: Arc::new(retained),
        stats: plan.reduction.stats,
        readback_mode: executor.aggregate_readback,
        predicate_checks: Arc::new(predicate_checks),
        row_count_state,
    })
}

struct OwnedKernel {
    layout: crate::abi::BindingLayout,
    union: crate::KernelProgram,
    predicate: Option<crate::KernelProgram>,
    arguments: Option<crate::KernelProgram>,
    specs: Vec<Spec>,
    shape: StateShape,
    predicate_error: bool,
    argument_error: bool,
    merge: bool,
    executor: Executor,
    /// Interned on the submitting worker; launches only clone this.
    id: KernelId,
}
/// Launch ids of ONE fixed pipeline's integer kernels, reused across its
/// batches so the full id (three expression identities, layout, specs and
/// shape) is built and interned once per distinct key instead of per launch.
/// The key holds only what may vary between batches of that pipeline: the
/// executor (by its define counter, shared by clones and kept alive here, so
/// no other executor can alias it), merge, layout and shape. Programs and specs
/// come from the pipeline; the owner keeps one cache per pipeline.
#[derive(Default)]
pub(crate) struct KernelIds(Mutex<Vec<IdEntry>>);
struct IdEntry {
    executor: Arc<AtomicUsize>,
    merge: bool,
    layout: crate::abi::BindingLayout,
    shape: StateShape,
    id: KernelId,
}
/// Distinct layouts of one pipeline are few (validity representations); a
/// pathological stream still works, it only stops caching new keys.
const MAX_CACHED_IDS: usize = 32;
impl std::fmt::Debug for KernelIds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelIds")
            .field("len", &self.len())
            .finish()
    }
}
impl KernelIds {
    pub(crate) fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }
    fn get_or_intern(&self, kernel: &OwnedKernel) -> KernelId {
        let matches = |e: &&IdEntry| {
            Arc::ptr_eq(&e.executor, &kernel.executor.define_count)
                && e.merge == kernel.merge
                && e.shape == kernel.shape
                && e.layout == kernel.layout
        };
        if let Some(e) = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(matches)
        {
            return e.id.clone();
        }
        let id = crate::kernel_key::intern::<OwnedKernel>(kernel.full_id());
        let mut entries = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if entries.len() < MAX_CACHED_IDS && !entries.iter().any(|e| matches(&e)) {
            entries.push(IdEntry {
                executor: kernel.executor.define_count.clone(),
                merge: kernel.merge,
                layout: kernel.layout.clone(),
                shape: kernel.shape.clone(),
                id: id.clone(),
            });
        }
        id
    }
}

impl OwnedKernel {
    fn new(plan: &FusedPlan, executor: &Executor, merge: bool) -> Self {
        let mut kernel = OwnedKernel {
            layout: plan.layout.clone(),
            union: plan.union.clone(),
            predicate: plan.predicate.clone(),
            arguments: plan.arguments.clone(),
            specs: plan.specs.clone(),
            shape: plan.multirow.clone().expect("shape"),
            predicate_error: plan.predicate_error,
            argument_error: plan.argument_error,
            merge,
            executor: executor.clone(),
            id: KernelId::new::<Self>(),
        };
        kernel.id = match &plan.kernel_ids {
            Some(ids) => ids.get_or_intern(&kernel),
            None => crate::kernel_key::intern::<Self>(kernel.full_id()),
        };
        kernel
    }
    fn full_id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                2u32,
                "integer-multirow8-runtime-loops-shared-counts-grouped-merge",
                self.merge,
                self.executor.kernel_identity(&self.union),
                self.layout.clone(),
                self.predicate
                    .as_ref()
                    .map(|p| self.executor.kernel_identity(p)),
                self.arguments
                    .as_ref()
                    .map(|p| self.executor.kernel_identity(p)),
                self.specs.clone(),
                self.shape.clone(),
            ))
            .with_settings(&self.executor.settings())
    }
}
impl KernelMetadata for OwnedKernel {
    fn id(&self) -> KernelId {
        self.id.clone()
    }
    fn address_type(&self) -> ElemType {
        self.executor.settings().address_type.unsigned_type()
    }
}
impl CubeKernel for OwnedKernel {
    fn define(&self) -> KernelDefinition {
        self.executor.define_count.fetch_add(1, Ordering::Relaxed);
        if self.merge {
            let mut builder = KernelBuilder::new(
                self.executor
                    .settings()
                    .kernel_name(self.id().entrypoint_name("cuberel_integer_merge")),
            );
            builder.runtime_properties(self.executor.client.target_properties().clone());
            builder.device_properties(self.executor.client.properties_shared());
            let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
            let input: Vec<_> = (0..self.shape.words).map(|_| builder.buffer(ty)).collect();
            let output: Vec<_> = (0..self.shape.words).map(|_| builder.buffer(ty)).collect();
            let ordinal = builder.scalar(UIntKind::U32.into());
            let rows = builder.scope.register_with_result(&ReadScalarOp::new(
                builder.scope.ctx_mut(),
                ty,
                ordinal,
            ));
            self.emit(&builder.scope, rows, &output, |s, gid, locals| {
                let words: Vec<_> = input.iter().map(|&b| load(s, b, gid)).collect();
                self.accumulate(s, locals, &words);
            });
            builder.build()
        } else {
            let mut declaration = self
                .layout
                .declare_inputs(
                    &self.executor.client,
                    self.executor
                        .settings()
                        .kernel_name(self.id().entrypoint_name("cuberel_integer_partial")),
                )
                .expect("trusted layout");
            let output: Vec<_> = (0..self.shape.words)
                .map(|_| declaration.append_buffer(UIntKind::U32.into()))
                .collect();
            let pred_error = self
                .predicate_error
                .then(|| declaration.append_buffer(UIntKind::U32.into()));
            let arg_error = self
                .argument_error
                .then(|| declaration.append_buffer(UIntKind::U32.into()));
            let rows = declaration.row_count_raw();
            self.emit(declaration.scope(), rows, &output, |s, gid, locals| {
                let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
                let index_ty = ElemType::Index.to_type(s.ctx());
                let index = s.register_with_result(&CastOp::new(s.ctx_mut(), index_ty, gid));
                let zero = uint(s, 0);
                if let Some(error) = arg_error {
                    store(s, error, gid, zero);
                }
                let evaluate =
                    |active: &Scope| {
                        let args = self
                            .arguments
                            .as_ref()
                            .map(|p| emit_scalar(p, &declaration, active, index));
                        if let Some(error) = arg_error {
                            let flag = active.register_with_result(&CastOp::new(
                                active.ctx_mut(),
                                ty,
                                args.as_ref().expect("arguments").overflow,
                            ));
                            store(active, error, gid, flag);
                        }
                        let mut words = vec![zero; self.shape.words];
                        for (group, root) in self.shape.roots.iter().enumerate() {
                            words[group] = if let Some(root) = root {
                                active.register_with_result(&CastOp::new(
                                    active.ctx_mut(),
                                    ty,
                                    args.as_ref().expect("arguments").validities[root.index()],
                                ))
                            } else {
                                uint(active, 1)
                            };
                        }
                        for (i, spec) in self.specs.iter().enumerate() {
                            if let Some(low) = self.shape.lows[i] {
                                let value = active.register_with_result(&ReinterpretCastOp::new(
                                    active.ctx_mut(),
                                    ty,
                                    args.as_ref().expect("arguments").values
                                        [spec.root.expect("payload root").index()],
                                ));
                                words[low] = value;
                                if let Some(high) = self.shape.highs[i] {
                                    let sign = uint(active, 0x7fff_ffff);
                                    let ones = uint(active, u32::MAX);
                                    let negative = active.register_with_result(
                                        &UGreaterThanOp::new(active.ctx_mut(), value, sign),
                                    );
                                    words[high] = active.register_with_result(&SelectOp::new(
                                        active.ctx_mut(),
                                        negative,
                                        ones,
                                        zero,
                                    ));
                                }
                            }
                        }
                        self.accumulate(active, locals, &words);
                    };
                if let Some(predicate) = &self.predicate {
                    let pred = emit_scalar(predicate, &declaration, s, index);
                    if let Some(error) = pred_error {
                        let flag =
                            s.register_with_result(&CastOp::new(s.ctx_mut(), ty, pred.overflow));
                        store(s, error, gid, flag);
                    }
                    let root = predicate.root().index();
                    let active = s.register_with_result(&BoolAndOp::new(
                        s.ctx_mut(),
                        pred.values[root],
                        pred.validities[root],
                    ));
                    branch(s, active, evaluate);
                } else {
                    evaluate(s);
                }
            });
            declaration.build()
        }
    }
}
impl OwnedKernel {
    fn accumulate(&self, s: &Scope, locals: &[Value], words: &[Value]) {
        // Counts are updated only after all payloads read their previous value.
        for (i, spec) in self.specs.iter().enumerate() {
            if let Some(low) = self.shape.lows[i] {
                let count = self.shape.counts[i];
                let ca = s.register_with_result(&LoadOp::new(s.ctx_mut(), locals[count]));
                let a = s.register_with_result(&LoadOp::new(s.ctx_mut(), locals[low]));
                let value = if let Some(high) = self.shape.highs[i] {
                    let ah = s.register_with_result(&LoadOp::new(s.ctx_mut(), locals[high]));
                    let (lo, hi) =
                        combine_i64(s, (a, ah, ca), (words[low], words[high], words[count]));
                    s.register(&StoreOp::new(s.ctx_mut(), locals[high], hi));
                    lo
                } else {
                    combine(s, spec.kind, a, words[low], ca, words[count])
                };
                s.register(&StoreOp::new(s.ctx_mut(), locals[low], value));
            }
        }
        for (count, &word) in words.iter().enumerate().take(self.shape.roots.len()) {
            let old = s.register_with_result(&LoadOp::new(s.ctx_mut(), locals[count]));
            let sum = s.register_with_result(&IAddOp::new(s.ctx_mut(), old, word));
            s.register(&StoreOp::new(s.ctx_mut(), locals[count], sum));
        }
    }
    fn emit(
        &self,
        s: &Scope,
        rows: Value,
        outputs: &[Value],
        read: impl Fn(&Scope, Value, &[Value]),
    ) {
        s.state_mut().modes.fp_math_mode = Default::default();
        let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
        let lid = builtin(s, Builtin::UnitPos);
        let block = builtin(s, Builtin::CubePos);
        let zero = uint(s, 0);
        let tile = self.executor.cube_size();
        let coverage = uint(s, tile * ROWS_PER_LANE);
        let base = s.register_with_result(&IMulOp::new(s.ctx_mut(), block, coverage));
        let base = s.register_with_result(&IAddOp::new(s.ctx_mut(), base, lid));
        let locals: Vec<_> = (0..self.shape.words)
            .map(|_| {
                let v = s.create_local_mut(ty, None);
                s.register(&StoreOp::new(s.ctx_mut(), v, zero));
                v
            })
            .collect();
        // Runtime loops keep one copy of the row body and of the combine tree
        // in the generated source: Metal library compile time grows with
        // source size, while GPU time was insensitive to the unroll factor.
        let step = uint(s, tile);
        range_loop(s, zero, coverage, step, |body, offset| {
            let gid = body.register_with_result(&IAddOp::new(body.ctx_mut(), base, offset));
            let active = body.register_with_result(&ULessThanOp::new(body.ctx_mut(), gid, rows));
            branch(body, active, |inner| read(inner, gid, &locals));
        });
        let array = ArrayType::get(s.ctx(), ty, tile as usize);
        let shared: Vec<_> = locals
            .iter()
            .map(|&local| {
                let buffer = s.create_shared(array, None);
                let value = s.register_with_result(&LoadOp::new(s.ctx_mut(), local));
                store(s, buffer, lid, value);
                buffer
            })
            .collect();
        barrier(s);
        // Round k combines lanes 2^k apart: the same ceil(log2(tile)) rounds as
        // doubling `distance` from 1 while it is below the tile. The trip count
        // is uniform, so every lane reaches each barrier.
        let rounds = u32::BITS - (tile.max(1) - 1).leading_zeros();
        let (first_round, last_round, one) = (uint(s, 0), uint(s, rounds), uint(s, 1));
        range_loop(s, first_round, last_round, one, |s, round| {
            let d = s.register_with_result(&ShiftLeftOp::new(s.ctx_mut(), one, round));
            let width = s.register_with_result(&ShiftLeftOp::new(s.ctx_mut(), d, one));
            let size = uint(s, tile);
            let rem = s.register_with_result(&URemOp::new(s.ctx_mut(), lid, width));
            let left = s.register_with_result(&IEqualOp::new(s.ctx_mut(), rem, zero));
            let right = s.register_with_result(&IAddOp::new(s.ctx_mut(), lid, d));
            let exists = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), right, size));
            let active = s.register_with_result(&BoolAndOp::new(s.ctx_mut(), left, exists));
            branch(s, active, |body| {
                let a: Vec<_> = shared.iter().map(|&v| load(body, v, lid)).collect();
                let b: Vec<_> = shared.iter().map(|&v| load(body, v, right)).collect();
                for (i, spec) in self.specs.iter().enumerate() {
                    if let Some(low) = self.shape.lows[i] {
                        let count = self.shape.counts[i];
                        let value = if let Some(high) = self.shape.highs[i] {
                            let (lo, hi) = combine_i64(
                                body,
                                (a[low], a[high], a[count]),
                                (b[low], b[high], b[count]),
                            );
                            store(body, shared[high], lid, hi);
                            lo
                        } else {
                            combine(body, spec.kind, a[low], b[low], a[count], b[count])
                        };
                        store(body, shared[low], lid, value);
                    }
                }
                for count in 0..self.shape.roots.len() {
                    let sum =
                        body.register_with_result(&IAddOp::new(body.ctx_mut(), a[count], b[count]));
                    store(body, shared[count], lid, sum);
                }
            });
            barrier(s);
        });
        let first = s.register_with_result(&IEqualOp::new(s.ctx_mut(), lid, zero));
        branch(s, first, |body| {
            for (&input, &output) in shared.iter().zip(outputs) {
                let word = load(body, input, zero);
                store(body, output, block, word);
            }
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx())
            .expect("invalid integer multi-row IR");
    }
}

#[cfg(all(
    test,
    any(feature = "cpu", all(feature = "metal", target_vendor = "apple"))
))]
#[path = "integer_tests.rs"]
mod tests;
