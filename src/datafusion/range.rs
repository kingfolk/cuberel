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
use std::{cell::RefCell, collections::HashMap, sync::Arc};

use super::bounds::{BLOCK, Block, Blocks};
use ::datafusion::{
    arrow::compute::{max, min},
    physical_plan::ExecutionPlan,
};
use arrow_array::{
    Array, ArrayRef, ArrowNumericType, Int64Array,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type},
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

/// The proven interval of a column, by its index; `None` is unknown.
pub(crate) type ColumnRanges<'a> = &'a dyn Fn(usize) -> Option<Interval>;

/// Intervals of a plan's output columns, traced to immutable memory snapshots
/// through exchanges, filters, column projections and joins (see `lineage`);
/// unknown elsewhere. A column is scanned when first asked for, so columns no
/// expression reads, or that a refused candidate never reaches, cost nothing.
pub(crate) struct SourceRanges<'a> {
    plan: &'a Arc<dyn ExecutionPlan>,
    known: RefCell<HashMap<usize, Option<Interval>>>,
}
impl<'a> SourceRanges<'a> {
    pub(crate) fn new(plan: &'a Arc<dyn ExecutionPlan>) -> Self {
        Self {
            plan,
            known: RefCell::default(),
        }
    }
    pub(crate) fn get(&self, column: usize) -> Option<Interval> {
        *self
            .known
            .borrow_mut()
            .entry(column)
            .or_insert_with(|| super::lineage::column_range(self.plan, column, 0))
    }
}

/// The hull of every array's non-null values; each may store them in fewer
/// bytes than the column's type ([`super::narrow`]). A column without non-null
/// values only ever produces canonical zero payloads.
pub(crate) fn column_range(arrays: &[ArrayRef]) -> Option<Interval> {
    if !arrays.iter().all(has_range) {
        return None;
    }
    let hull = |out: &mut Option<Interval>, next: Option<Interval>| {
        *out = match (*out, next) {
            (Some(a), Some(b)) => Some(Interval {
                lo: a.lo.min(b.lo),
                hi: a.hi.max(b.hi),
            }),
            (a, b) => a.or(b),
        };
    };
    let rows = arrays.iter().map(|a| a.len()).sum();
    let parts = super::scan::parallel(
        rows,
        super::scan::pieces(arrays),
        || None,
        |out, piece| hull(out, array_range(piece.as_ref())),
    );
    let mut out = None;
    for part in parts {
        hull(&mut out, part);
    }
    Some(out.unwrap_or(Interval::point(0)))
}

/// The bounds of every [`BLOCK`] rows of `arrays`, or of `sampled` of these
/// blocks, evenly spread; `None` for types without any.
pub(crate) fn blocks(arrays: &[ArrayRef], sampled: Option<usize>) -> Option<Blocks> {
    if !arrays.iter().all(has_range) {
        return None;
    }
    let all: Vec<(&ArrayRef, usize)> = (arrays.iter())
        .flat_map(|a| (0..a.len()).step_by(BLOCK).map(move |start| (a, start)))
        .collect();
    let picked: Vec<_> = match sampled {
        Some(count) => (0..count).map(|i| all[i * all.len() / count]).collect(),
        None => all,
    };
    let parts = super::scan::parallel(
        picked.len() * BLOCK,
        picked.iter().enumerate(),
        Vec::new,
        |out, (i, &(array, start))| {
            let block = array.slice(start, BLOCK.min(array.len() - start));
            let range = array_range(block.as_ref());
            let nulls = block.null_count() > 0;
            out.push((i, Block { range, nulls }));
        },
    );
    let mut blocks: Vec<_> = parts.into_iter().flatten().collect();
    blocks.sort_unstable_by_key(|(i, _)| *i);
    Some(blocks.into_iter().map(|(_, block)| block).collect())
}

/// Whether [`array_range`] reads arrays of this type.
fn has_range(array: &ArrayRef) -> bool {
    matches!(
        array.data_type(),
        ArrowType::Int8
            | ArrowType::Int16
            | ArrowType::Int32
            | ArrowType::Int64
            | ArrowType::Date32
            | ArrowType::Timestamp(..)
            | ArrowType::Decimal128(..)
    )
}

/// The hull of one array's non-null values, of a type [`has_range`] knows.
fn array_range(array: &dyn Array) -> Option<Interval> {
    fn ends<T: ArrowNumericType>(array: &dyn Array) -> Option<Interval>
    where
        i128: From<T::Native>,
    {
        let a = array.as_primitive::<T>();
        Some(Interval {
            lo: min(a)?.into(),
            hi: max(a)?.into(),
        })
    }
    match array.data_type() {
        ArrowType::Int8 => ends::<Int8Type>(array),
        ArrowType::Int16 => ends::<Int16Type>(array),
        ArrowType::Int32 => ends::<Int32Type>(array),
        ArrowType::Int64 => ends::<Int64Type>(array),
        ArrowType::Date32 => ends::<Date32Type>(array),
        ArrowType::Timestamp(..) => {
            let values = crate::arrow::long_values(array)?.clone();
            ends::<Int64Type>(&Int64Array::new(values, array.nulls().cloned()))
        }
        _ => ends::<Decimal128Type>(array),
    }
}

/// `10^exponent` when it fits I128.
pub(crate) fn pow10(exponent: u32) -> Option<i128> {
    10_i128.checked_pow(exponent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Decimal128Array, Int32Array, StringArray};

    #[test]
    fn column_range_is_the_hull_of_every_piece() {
        // Extremes in the second piece of the second array; NULL payloads
        // outside the hull do not count.
        let first: ArrayRef = Arc::new(Int32Array::from(vec![Some(3), None, Some(7)]));
        let mut values: Vec<Option<i32>> = (0..300_000).map(|v| Some(v % 100)).collect();
        values[200_000] = Some(-9);
        values[200_001] = Some(1000);
        let second: ArrayRef = Arc::new(Int32Array::from(values));
        assert_eq!(
            column_range(&[first.clone(), second.clone()]),
            Some(Interval { lo: -9, hi: 1000 })
        );
        assert_eq!(
            column_range(std::slice::from_ref(&first)),
            Some(Interval { lo: 3, hi: 7 })
        );
        let nulls: ArrayRef = Arc::new(Decimal128Array::from(vec![None::<i128>; 2]));
        assert_eq!(
            column_range(std::slice::from_ref(&nulls)),
            Some(Interval::point(0))
        );
        assert_eq!(column_range(&[]), Some(Interval::point(0)));
        let decimals: ArrayRef = Arc::new(Decimal128Array::from(vec![Some(-5), None, Some(-2)]));
        assert_eq!(
            column_range(&[nulls, decimals]),
            Some(Interval { lo: -5, hi: -2 })
        );
        let text: ArrayRef = Arc::new(StringArray::from(vec!["a"]));
        assert_eq!(column_range(&[first, text]), None);
    }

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
