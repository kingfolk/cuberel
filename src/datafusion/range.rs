//! Value-range proofs from immutable memory snapshots (TPC-H plan B2).
//!
//! DataFusion's default integer and decimal arithmetic wraps (decimals wrap in
//! I128). The device evaluates I32 as checked and I64 as wrapping. The two
//! agree exactly when no overflow can happen, so arithmetic whose result
//! interval fits the device type is placed; otherwise it stays on the CPU.
//!
//! Intervals are over exact integer payloads: Int32/Int64 values, Date32 days
//! and unscaled Decimal128 values. Column intervals come from the snapshot's
//! actual non-null values, the same batches the plan later streams. NULL rows
//! never matter: their payloads are canonical zeros whose results are masked
//! by validity, and checked-I32 errors are only raised for valid rows.
use std::sync::Arc;

use ::datafusion::{
    arrow::compute::{max, min},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_plan::{
        ExecutionPlan, coalesce_partitions::CoalescePartitionsExec, repartition::RepartitionExec,
    },
};
use arrow_array::{
    Array, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Int32Type, Int64Type},
};
use arrow_schema::DataType as ArrowType;

/// A closed interval `[lo, hi]` of exact integer payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interval {
    pub(crate) lo: i128,
    pub(crate) hi: i128,
}

impl Interval {
    pub(crate) fn point(value: i128) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }
    pub(crate) fn add(self, rhs: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_add(rhs.lo)?,
            hi: self.hi.checked_add(rhs.hi)?,
        })
    }
    pub(crate) fn sub(self, rhs: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_sub(rhs.hi)?,
            hi: self.hi.checked_sub(rhs.lo)?,
        })
    }
    /// Any overflowing corner product leaves the range unbounded in I128.
    pub(crate) fn mul(self, rhs: Self) -> Option<Self> {
        let corners = [
            self.lo.checked_mul(rhs.lo)?,
            self.lo.checked_mul(rhs.hi)?,
            self.hi.checked_mul(rhs.lo)?,
            self.hi.checked_mul(rhs.hi)?,
        ];
        Some(Self {
            lo: *corners.iter().min().expect("four corners"),
            hi: *corners.iter().max().expect("four corners"),
        })
    }
    pub(crate) fn within(self, lo: i128, hi: i128) -> bool {
        lo <= self.lo && self.hi <= hi
    }
    pub(crate) fn fits_i32(self) -> bool {
        self.within(i128::from(i32::MIN), i128::from(i32::MAX))
    }
    pub(crate) fn fits_i64(self) -> bool {
        self.within(i128::from(i64::MIN), i128::from(i64::MAX))
    }
}

/// Per-column intervals of a plan's output schema; `None` is unknown.
pub(crate) type Ranges = Vec<Option<Interval>>;

/// Intervals for `plan`'s output columns. Known only for an immutable memory
/// snapshot, possibly behind schema-preserving exchanges; unknown elsewhere.
pub(crate) fn source_ranges(plan: &Arc<dyn ExecutionPlan>) -> Ranges {
    let width = plan.schema().fields().len();
    let mut cursor = plan.clone();
    for _ in 0..8 {
        if cursor.is::<RepartitionExec>() || cursor.is::<CoalescePartitionsExec>() {
            cursor = cursor.children()[0].clone();
            continue;
        }
        break;
    }
    let Some(memory) = cursor
        .downcast_ref::<DataSourceExec>()
        .and_then(|s| s.data_source().downcast_ref::<MemorySourceConfig>())
    else {
        return vec![None; width];
    };
    let original = memory.original_schema().fields().len();
    let columns: Vec<usize> = match memory.projection() {
        Some(p) => p.clone(),
        None => (0..original).collect(),
    };
    if columns.len() != width || cursor.schema().fields().len() != width {
        return vec![None; width];
    }
    let batches: Vec<&RecordBatch> = memory.partitions().iter().flatten().collect();
    columns
        .iter()
        .map(|&c| {
            if c >= original {
                return None;
            }
            column_range(batches.iter().map(|b| b.column(c).as_ref()))
        })
        .collect()
}

/// The hull of every batch's non-null values. A column without non-null
/// values only ever produces canonical zero payloads.
fn column_range<'a>(arrays: impl Iterator<Item = &'a dyn Array>) -> Option<Interval> {
    let mut out = Interval::point(0);
    let mut seen = false;
    for array in arrays {
        let (lo, hi) = match array.data_type() {
            ArrowType::Int32 => {
                let a: &Int32Array = array.as_primitive::<Int32Type>();
                (min(a).map(i128::from), max(a).map(i128::from))
            }
            ArrowType::Int64 => {
                let a: &Int64Array = array.as_primitive::<Int64Type>();
                (min(a).map(i128::from), max(a).map(i128::from))
            }
            ArrowType::Date32 => {
                let a: &Date32Array = array.as_primitive::<Date32Type>();
                (min(a).map(i128::from), max(a).map(i128::from))
            }
            ArrowType::Decimal128(..) => {
                let a: &Decimal128Array = array.as_primitive::<Decimal128Type>();
                (min(a), max(a))
            }
            _ => return None,
        };
        if let (Some(lo), Some(hi)) = (lo, hi) {
            out = if seen {
                Interval {
                    lo: out.lo.min(lo),
                    hi: out.hi.max(hi),
                }
            } else {
                Interval { lo, hi }
            };
            seen = true;
        }
    }
    Some(out)
}

/// `10^exponent` when it fits I128.
pub(crate) fn pow10(exponent: u32) -> Option<i128> {
    10_i128.checked_pow(exponent)
}

#[cfg(test)]
mod tests {
    use super::Interval;

    #[test]
    fn interval_arithmetic_is_exact_and_detects_overflow() {
        let a = Interval { lo: -3, hi: 5 };
        let b = Interval { lo: 2, hi: 7 };
        assert_eq!(a.add(b), Some(Interval { lo: -1, hi: 12 }));
        assert_eq!(a.sub(b), Some(Interval { lo: -10, hi: 3 }));
        assert_eq!(a.mul(b), Some(Interval { lo: -21, hi: 35 }));
        let big = Interval::point(i128::MAX);
        assert_eq!(big.add(Interval::point(1)), None);
        assert_eq!(big.mul(Interval::point(2)), None);
        assert!(Interval::point(i128::from(i32::MAX)).fits_i32());
        assert!(!Interval::point(i128::from(i32::MAX) + 1).fits_i32());
        assert!(Interval::point(i128::from(i64::MIN)).fits_i64());
    }
}
