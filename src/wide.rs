//! 64-bit integers for devices without them: WGSL has only 32-bit ones. Each
//! value is its two words, as it is in memory.
use crate::ir_support::uint;
use cubecl::{
    ir::{
        IntKind, UIntKind,
        dialect::{
            bitwise::{BitwiseAndOp, BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
            cmp::{IEqualOp, SLessThanOp, ULessThanOp},
            general::{BoolAndOp, BoolOrOp, CastOp, ReinterpretCastOp, SelectOp},
            math::{IAddOp, IMulOp, ISubOp, UDivOp},
        },
        pliron::value::Value,
    },
    prelude::{ElemType, Scope},
};

/// The U32 words of a 64-bit integer.
#[derive(Clone, Copy)]
pub(crate) struct Words {
    pub(crate) low: Value,
    pub(crate) high: Value,
}

fn add(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IAddOp::new(s.ctx_mut(), a, b))
}
fn sub(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&ISubOp::new(s.ctx_mut(), a, b))
}
fn mul(s: &Scope, a: Value, b: Value) -> Value {
    s.register_with_result(&IMulOp::new(s.ctx_mut(), a, b))
}
fn select(s: &Scope, condition: Value, a: Value, b: Value) -> Value {
    s.register_with_result(&SelectOp::new(s.ctx_mut(), condition, a, b))
}
/// 1 if `a < b`, both unsigned, else 0.
fn below(s: &Scope, a: Value, b: Value) -> Value {
    let below = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), a, b));
    let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    s.register_with_result(&CastOp::new(s.ctx_mut(), ty, below))
}
fn signed(s: &Scope, word: Value) -> Value {
    let ty = ElemType::Int(IntKind::I32).to_type(s.ctx());
    s.register_with_result(&ReinterpretCastOp::new(s.ctx_mut(), ty, word))
}
/// Every bit is the sign of `word`.
fn sign(s: &Scope, word: Value) -> Value {
    let word = signed(s, word);
    let zero = signed(s, uint(s, 0));
    let negative = s.register_with_result(&SLessThanOp::new(s.ctx_mut(), word, zero));
    select(s, negative, uint(s, u32::MAX), uint(s, 0))
}

/// The upper word of the product of two unsigned words, from the products of
/// their halves.
fn high_unsigned(s: &Scope, a: Value, b: Value) -> Value {
    let (half, mask) = (uint(s, 16), uint(s, 0xffff));
    let low = |v| s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), v, mask));
    let high = |v| s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), v, half));
    let ((a0, a1), (b0, b1)) = ((low(a), high(a)), (low(b), high(b)));
    // A product of two halves leaves room for two more halves.
    let middle = add(s, mul(s, a1, b0), high(mul(s, a0, b0)));
    let other = add(s, mul(s, a0, b1), low(middle));
    let top = add(s, mul(s, a1, b1), high(middle));
    add(s, top, high(other))
}

/// The upper word of the product of two signed words, all given as U32.
pub(crate) fn high_signed(s: &Scope, a: Value, b: Value) -> Value {
    let and = |a, b| s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), a, b));
    let high = sub(s, high_unsigned(s, a, b), and(sign(s, a), b));
    sub(s, high, and(sign(s, b), a))
}

impl Words {
    /// `word` (as U32) with the sign it has as I32.
    pub(crate) fn extend(s: &Scope, word: Value) -> Self {
        let high = sign(s, word);
        Self { low: word, high }
    }
    pub(crate) fn add(s: &Scope, a: Self, b: Self) -> Self {
        let low = add(s, a.low, b.low);
        let high = add(s, a.high, b.high);
        let high = add(s, high, below(s, low, a.low));
        Self { low, high }
    }
    pub(crate) fn sub(s: &Scope, a: Self, b: Self) -> Self {
        let low = sub(s, a.low, b.low);
        let high = sub(s, a.high, b.high);
        let high = sub(s, high, below(s, a.low, b.low));
        Self { low, high }
    }
    pub(crate) fn mul(s: &Scope, a: Self, b: Self) -> Self {
        let cross = add(s, mul(s, a.low, b.high), mul(s, a.high, b.low));
        Self {
            low: mul(s, a.low, b.low),
            high: add(s, high_unsigned(s, a.low, b.low), cross),
        }
    }
    /// `a`, unsigned, divided by a constant below 2^16 or a power of two.
    pub(crate) fn quotient(s: &Scope, a: Self, by: u32) -> Self {
        let right = |v, n| s.register_with_result(&ShiftRightOp::new(s.ctx_mut(), v, uint(s, n)));
        let left = |v, n| s.register_with_result(&ShiftLeftOp::new(s.ctx_mut(), v, uint(s, n)));
        let or = |a, b| s.register_with_result(&BitwiseOrOp::new(s.ctx_mut(), a, b));
        if by == 1 {
            return a;
        }
        if by.is_power_of_two() {
            let bits = by.trailing_zeros();
            return Self {
                low: or(right(a.low, bits), left(a.high, 32 - bits)),
                high: right(a.high, bits),
            };
        }
        // Long division by a divisor of one digit, with digits of 16 bits.
        let digit = |v| s.register_with_result(&BitwiseAndOp::new(s.ctx_mut(), v, uint(s, 0xffff)));
        let mut rest = uint(s, 0);
        let mut next = |digit| {
            let value = or(left(rest, 16), digit);
            let quotient = s.register_with_result(&UDivOp::new(s.ctx_mut(), value, uint(s, by)));
            rest = sub(s, value, mul(s, quotient, uint(s, by)));
            quotient
        };
        let mut word = |v| {
            let high = next(right(v, 16));
            or(left(high, 16), next(digit(v)))
        };
        let high = word(a.high);
        Self {
            low: word(a.low),
            high,
        }
    }
    pub(crate) fn select(s: &Scope, condition: Value, a: Self, b: Self) -> Self {
        Self {
            low: select(s, condition, a.low, b.low),
            high: select(s, condition, a.high, b.high),
        }
    }
    pub(crate) fn equal(s: &Scope, a: Self, b: Self) -> Value {
        let equal = |a, b| s.register_with_result(&IEqualOp::new(s.ctx_mut(), a, b));
        let (low, high) = (equal(a.low, b.low), equal(a.high, b.high));
        s.register_with_result(&BoolAndOp::new(s.ctx_mut(), low, high))
    }
    pub(crate) fn less(s: &Scope, a: Self, b: Self) -> Value {
        let (x, y) = (signed(s, a.high), signed(s, b.high));
        let above = s.register_with_result(&SLessThanOp::new(s.ctx_mut(), x, y));
        let same = s.register_with_result(&IEqualOp::new(s.ctx_mut(), x, y));
        let low = s.register_with_result(&ULessThanOp::new(s.ctx_mut(), a.low, b.low));
        let low = s.register_with_result(&BoolAndOp::new(s.ctx_mut(), same, low));
        s.register_with_result(&BoolOrOp::new(s.ctx_mut(), above, low))
    }
}
