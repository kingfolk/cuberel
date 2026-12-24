//! The groups that can be among the first `k` in the order of one aggregate.
//!
//! Of a million groups, `ORDER BY sum(x) DESC LIMIT 10` needs ten: the others
//! need not leave the device. A first kernel gives every group a rank of 14
//! bits, which never has two groups in the wrong order, and counts the groups
//! of each rank. A second one finds the rank that the last of the first `k`
//! groups has. The compaction then writes only the groups of that rank or a
//! better one: the first `k` and a few more, in no order.
//!
//! A rank is the sign, the exponent and 7 bits of the mantissa of the 64-bit
//! value: groups of one rank are less than 1% apart.
use crate::{
    group::Decode,
    group_kernel::{add, atomic_add, launch_lanes, mul, ne},
    ir_support::{branch, builtin, load, range_loop, store, uint},
    kernel_key::WithSettings,
    wide::Words,
};
use cubecl::{
    ir::{
        Builtin, UIntKind,
        dialect::{
            bitwise::{
                BitwiseAndOp, BitwiseOrOp, BitwiseXorOp, LeadingZerosBitsOp, ShiftLeftOp,
                ShiftRightOp,
            },
            branch::ReturnOp,
            cmp::ULessThanOp,
            general::{BoolAndOp, ReadScalarOp, SelectOp},
            memory::{LoadOp, StoreOp},
        },
        pliron::{
            builtin::op_interfaces::OneResultInterface, op::Op, operation::verify_operation,
            value::Value,
        },
        types::AtomicType,
    },
    prelude::{
        BufferIOAttr, Client, CubeKernel, ElemType, KernelBuilder, KernelDefinition, KernelId,
        KernelMetadata, KernelSettings, Scope,
    },
    server::Handle,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Bits of the mantissa in a rank.
const MANTISSA: u32 = 7;
/// Ranks of the values that are not negative: 63 exponents, and 0.
const HALF: u32 = 64 << MANTISSA;
/// Different ranks.
pub(crate) const RANKS: u32 = 2 * HALF;

/// An aggregate that groups are ordered by, and the first of them to find.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TopGroups {
    /// Position among the table's aggregates.
    pub(crate) aggregate: usize,
    /// Added for each row that a SUM counts, or once to a MIN or MAX.
    pub(crate) base: i64,
    pub(crate) descending: bool,
    pub(crate) nulls_first: bool,
    /// How many groups are needed.
    pub(crate) groups: u32,
}

/// One lane per slot (`capacity + 2`): writes the slot's rank plus 1, or 0 if
/// it holds no group, and counts the ranks.
///
/// ABI: states (read), ranks (write), counts (atomic, [`RANKS`] words of 0).
/// Scalars: capacity, and the words of the base.
pub(crate) struct GroupRankKernel {
    /// Words of a slot.
    pub(crate) stride: u32,
    pub(crate) order: Decode,
    pub(crate) descending: bool,
    pub(crate) nulls_first: bool,
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}

/// One lane: the lowest rank plus 1 that the first groups have, and the number
/// of all groups.
///
/// ABI: counts (read), found (write, two words). Scalar: how many groups.
pub(crate) struct GroupThresholdKernel {
    pub(crate) client: Client,
    pub(crate) settings: KernelSettings,
    pub(crate) definitions: Arc<AtomicUsize>,
}

fn u32_op(s: &Scope, op: impl OneResultInterface) -> Value {
    s.register_with_result(&op)
}

impl GroupRankKernel {
    pub(crate) fn launch(self, capacity: u32, base: i64, buffers: [Handle; 3]) {
        let client = self.client.clone();
        let settings = self.settings.clone();
        let [states, ranks, counts] = buffers;
        launch_lanes(
            self,
            &client,
            &settings,
            &[
                (states, BufferIOAttr::ReadOnly),
                (ranks, BufferIOAttr::WriteOnly),
                (counts, BufferIOAttr::ReadWrite),
            ],
            &[capacity, base as u32, (base >> 32) as u32],
            capacity + 2,
        );
    }

    /// The value that orders the slot at `at`, and whether it is valid.
    fn value(&self, s: &Scope, states: Value, at: Value, base: Words) -> (Words, Value) {
        let word = |offset: u32| load(s, states, add(s, at, uint(s, offset)));
        let zero = uint(s, 0);
        let plain = |low| Words { low, high: zero };
        match self.order {
            Decode::Count { count } => {
                let n = word(count);
                // A count of no rows is not NULL.
                (plain(n), ne(s, zero, uint(s, 1)))
            }
            Decode::Sum { count, low } => {
                let n = word(count);
                let sum = Words {
                    low: word(low),
                    high: word(low + 1),
                };
                let shift = Words::mul(s, plain(n), base);
                (Words::add(s, sum, shift), ne(s, n, zero))
            }
            Decode::Min { count, word: at } | Decode::Max { count, word: at } => (
                Words::add(s, plain(word(at)), base),
                ne(s, word(count), zero),
            ),
        }
    }
}

/// The rank of `value`, higher for higher values.
fn rank(s: &Scope, value: Words) -> Value {
    let ctx = || s.ctx_mut();
    let shr = |a, by| u32_op(s, ShiftRightOp::new(ctx(), a, by));
    let xor = |a, b| u32_op(s, BitwiseXorOp::new(ctx(), a, b));
    let or = |a, b| u32_op(s, BitwiseOrOp::new(ctx(), a, b));
    let and = |a, b| u32_op(s, BitwiseAndOp::new(ctx(), a, b));
    let zeros = |a| u32_op(s, LeadingZerosBitsOp::new(ctx(), a));
    let select = |c, a, b| u32_op(s, SelectOp::new(ctx(), c, a, b));
    let zero = uint(s, 0);
    // -1 - x has the order of -x, and fits.
    let sign = Words::extend(s, value.high).high;
    let (low, high) = (xor(value.low, sign), xor(value.high, sign));
    let long = ne(s, high, zero);
    let first = select(long, high, low);
    let second = select(long, low, zero);
    let lead = zeros(first);
    let left = and(lead, uint(s, 31));
    // The bits from the first 1 on; the shift by 32 in two steps.
    let rest = shr(shr(second, uint(s, 1)), xor(left, uint(s, 31)));
    let bits = or(u32_op(s, ShiftLeftOp::new(ctx(), first, left)), rest);
    let mantissa = and(
        shr(bits, uint(s, 31 - MANTISSA)),
        uint(s, (1 << MANTISSA) - 1),
    );
    // 64 less the leading zeros of both words: 0 for 0.
    let skipped = select(long, zero, uint(s, 32));
    let exponent = {
        let zeros = xor(add(s, lead, skipped), uint(s, u32::MAX));
        add(s, zeros, uint(s, 65))
    };
    let size = or(mul(s, exponent, uint(s, 1 << MANTISSA)), mantissa);
    // Above HALF, or as far below it as the value is below -1.
    let flip = and(sign, uint(s, HALF - 1));
    let half = select(ne(s, sign, zero), zero, uint(s, HALF));
    add(s, half, xor(size, flip))
}

impl KernelMetadata for GroupRankKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "sign-exponent-mantissa7",
                self.stride,
                self.order,
                (self.descending, self.nulls_first),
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

impl CubeKernel for GroupRankKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_rank")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let atomic = AtomicType::get(builder.scope.ctx_mut(), ty).into();
        let states = builder.buffer(ty);
        let ranks = builder.buffer(ty);
        let counts = builder.buffer(atomic);
        let ordinals = [(); 3].map(|()| builder.scalar(UIntKind::U32.into()));
        let s = &builder.scope;
        let [capacity, low, high] =
            ordinals.map(|at| s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, at)));
        let slot = builtin(s, Builtin::AbsolutePos);
        let slots = add(s, capacity, uint(s, 2));
        let inside = u32_op(s, ULessThanOp::new(s.ctx_mut(), slot, slots));
        branch(s, inside, |s| {
            store(s, ranks, slot, uint(s, 0));
            let at = mul(s, slot, uint(s, self.stride));
            let present = ne(s, load(s, states, at), uint(s, 0));
            branch(s, present, |s| {
                let (value, valid) = self.value(s, states, at, Words { low, high });
                let mut rank = rank(s, value);
                if !self.descending {
                    rank = u32_op(s, BitwiseXorOp::new(s.ctx_mut(), rank, uint(s, RANKS - 1)));
                }
                let null = uint(s, if self.nulls_first { RANKS - 1 } else { 0 });
                let rank = u32_op(s, SelectOp::new(s.ctx_mut(), valid, rank, null));
                store(s, ranks, slot, add(s, rank, uint(s, 1)));
                atomic_add(s, counts, rank, uint(s, 1));
            });
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx()).expect("invalid rank IR");
        builder.build()
    }
}

impl GroupThresholdKernel {
    pub(crate) fn launch(self, groups: u32, counts: Handle, found: Handle) {
        let client = self.client.clone();
        let settings = self.settings.clone();
        let buffers = [
            (counts, BufferIOAttr::ReadOnly),
            (found, BufferIOAttr::WriteOnly),
        ];
        launch_lanes(self, &client, &settings, &buffers, &[groups], 1);
    }
}

impl KernelMetadata for GroupThresholdKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .with_info((
                1u32,
                "from-the-highest-rank-v2",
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

impl CubeKernel for GroupThresholdKernel {
    fn define(&self) -> KernelDefinition {
        self.definitions.fetch_add(1, Ordering::Relaxed);
        let mut builder = KernelBuilder::new(
            self.settings
                .clone()
                .kernel_name(self.id().entrypoint_name("cuberel_group_threshold")),
        );
        builder.runtime_properties(self.client.target_properties().clone());
        builder.device_properties(self.client.properties_shared());
        let ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let counts = builder.buffer(ty);
        let found = builder.buffer(ty);
        let ordinal = builder.scalar(UIntKind::U32.into());
        let s = &builder.scope;
        let groups = s.register_with_result(&ReadScalarOp::new(s.ctx_mut(), ty, ordinal));
        let lane = builtin(s, Builtin::AbsolutePos);
        let first = u32_op(s, ULessThanOp::new(s.ctx_mut(), lane, uint(s, 1)));
        branch(s, first, |s| {
            let (zero, one) = (uint(s, 0), uint(s, 1));
            // Locals, as an Apple GPU does not add up in the buffer: in some
            // iteration, it reads there what was before the loop.
            let lowest = s.create_local_mut(ty, None);
            let seen = s.create_local_mut(ty, None);
            s.register(&StoreOp::new(s.ctx_mut(), lowest, zero));
            s.register(&StoreOp::new(s.ctx_mut(), seen, zero));
            range_loop(s, zero, uint(s, RANKS), one, |s, step| {
                let last = uint(s, RANKS - 1);
                let rank = u32_op(s, BitwiseXorOp::new(s.ctx_mut(), step, last));
                let count = load(s, counts, rank);
                let any = ne(s, count, uint(s, 0));
                let before = u32_op(s, LoadOp::new(s.ctx_mut(), seen));
                let missing = u32_op(s, ULessThanOp::new(s.ctx_mut(), before, groups));
                let wanted = u32_op(s, BoolAndOp::new(s.ctx_mut(), any, missing));
                let kept = u32_op(s, LoadOp::new(s.ctx_mut(), lowest));
                let rank = add(s, rank, uint(s, 1));
                let rank = u32_op(s, SelectOp::new(s.ctx_mut(), wanted, rank, kept));
                s.register(&StoreOp::new(s.ctx_mut(), lowest, rank));
                let all = add(s, before, count);
                s.register(&StoreOp::new(s.ctx_mut(), seen, all));
            });
            for (at, value) in [(zero, lowest), (one, seen)] {
                let value = u32_op(s, LoadOp::new(s.ctx_mut(), value));
                store(s, found, at, value);
            }
        });
        s.register(&ReturnOp::new(s.ctx_mut()));
        verify_operation(s.state().module.get_operation(), s.ctx()).expect("invalid threshold IR");
        builder.build()
    }
}
