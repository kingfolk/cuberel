//! The loops of the fused aggregate, each over one block of rows. They are
//! written so that the compiler vectorizes them: no exits, no branches, and
//! lanes of a fixed length.

/// Rows computed at a time: every lane of a block stays in the L1 cache.
pub(super) const BLOCK: usize = 2048;

/// One value of a block's rows each, as words.
pub(super) type Lane = Box<[i64; BLOCK]>;

pub(super) fn lane(value: i64) -> Lane {
    Box::new([value; BLOCK])
}

/// The integers a column holds.
#[derive(Clone, Copy)]
pub(super) enum Values<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    I128(&'a [i128]),
}

/// Runs `$body` with `$v` as the slice in `$values`.
macro_rules! each {
    ($values:expr, $v:ident => $body:expr) => {
        match $values {
            Values::I8($v) => $body,
            Values::I16($v) => $body,
            Values::I32($v) => $body,
            Values::I64($v) => $body,
            Values::I128($v) => $body,
        }
    };
}
pub(super) use each;

impl<'a> Values<'a> {
    pub(super) fn slice(&self, start: usize, n: usize) -> Values<'a> {
        let rows = start..start + n;
        match self {
            Self::I8(v) => Values::I8(&v[rows]),
            Self::I16(v) => Values::I16(&v[rows]),
            Self::I32(v) => Values::I32(&v[rows]),
            Self::I64(v) => Values::I64(&v[rows]),
            Self::I128(v) => Values::I128(&v[rows]),
        }
    }

    pub(super) fn at(&self, i: usize) -> i128 {
        each!(self, v => v[i].wide())
    }
}

/// An integer a column stores.
pub(super) trait Stored: Copy + PartialOrd {
    /// Its low 64 bits.
    fn word(self) -> i64;
    /// 0 when [`Self::word`] is all of it.
    fn lost(self) -> i64;
    /// `value`, or the nearest this type holds.
    fn clamped(value: i128) -> Self;
    fn wide(self) -> i128;
}

macro_rules! stored {
    ($($t:ty),*) => {$(
        impl Stored for $t {
            #[inline(always)]
            fn word(self) -> i64 {
                self as i64
            }
            #[inline(always)]
            fn lost(self) -> i64 {
                0
            }
            fn clamped(value: i128) -> Self {
                value.clamp(<$t>::MIN as i128, <$t>::MAX as i128) as $t
            }
            #[inline(always)]
            fn wide(self) -> i128 {
                self as i128
            }
        }
    )*};
}
stored!(i8, i16, i32, i64);

impl Stored for i128 {
    #[inline(always)]
    fn word(self) -> i64 {
        self as i64
    }
    #[inline(always)]
    fn lost(self) -> i64 {
        (self >> 64) as i64 ^ ((self as i64) >> 63)
    }
    fn clamped(value: i128) -> Self {
        value
    }
    #[inline(always)]
    fn wide(self) -> i128 {
        self
    }
}

/// Copies `values` into a lane. Returns a bound on their magnitudes, `None`
/// when one does not fit a word.
pub(super) fn load<T: Stored>(values: &[T], out: &mut [i64; BLOCK]) -> Option<u64> {
    let (mut bits, mut lost) = (0, 0);
    for (o, &v) in out.iter_mut().zip(values) {
        let w = v.word();
        *o = w;
        bits |= w ^ (w >> 63);
        lost |= v.lost();
    }
    (lost == 0).then_some(bits as u64 + 1)
}

/// [`load`] of only `rows`.
pub(super) fn gather<T: Stored>(values: &[T], rows: &[u32], out: &mut [i64; BLOCK]) -> Option<u64> {
    let (mut bits, mut lost) = (0, 0);
    for (o, &r) in out.iter_mut().zip(rows) {
        let v = values[r as usize];
        let w = v.word();
        *o = w;
        bits |= w ^ (w >> 63);
        lost |= v.lost();
    }
    (lost == 0).then_some(bits as u64 + 1)
}

/// [`load`] or [`gather`] with 0 for NULLs, whose values may be anything.
/// `nulls` is 1 for them, by row.
pub(super) fn load_valid<T: Stored>(
    values: &[T],
    rows: Option<&[u32]>,
    nulls: &[i64; BLOCK],
    out: &mut [i64; BLOCK],
) -> Option<u64> {
    let (mut bits, mut lost) = (0, 0);
    let n = rows.map_or(values.len(), <[u32]>::len);
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let row = rows.map_or(i, |rows| rows[i] as usize);
        let v = values[row];
        let valid = nulls[row] - 1;
        let w = v.word() & valid;
        *o = w;
        bits |= w ^ (w >> 63);
        lost |= v.lost() & valid;
    }
    (lost == 0).then_some(bits as u64 + 1)
}

/// Clears `keep` where a value is outside `lo..=hi`.
pub(super) fn keep_range<T: Stored>(values: &[T], lo: i128, hi: i128, keep: &mut [u8]) {
    let (low, high) = (T::clamped(lo), T::clamped(hi));
    if lo > hi || low.wide() > hi || high.wide() < lo {
        return keep.fill(0);
    }
    for (k, &v) in keep.iter_mut().zip(values) {
        *k &= u8::from(v >= low) & u8::from(v <= high);
    }
}

pub(super) fn keep_unequal<T: Stored>(values: &[T], other: i128, keep: &mut [u8]) {
    let value = T::clamped(other);
    if value.wide() != other {
        return;
    }
    for (k, &v) in keep.iter_mut().zip(values) {
        *k &= u8::from(v != value);
    }
}

/// How two columns compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Comparison {
    Equal,
    Unequal,
    Less,
    LessEqual,
}

impl Comparison {
    #[inline(always)]
    pub(super) fn of<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Equal => a == b,
            Self::Unequal => a != b,
            Self::Less => a < b,
            Self::LessEqual => a <= b,
        }
    }
}

pub(super) fn keep_compared<T: Stored>(a: &[T], op: Comparison, b: &[T], keep: &mut [u8]) {
    let each = |keep: &mut [u8], op: fn(T, T) -> bool| {
        for ((k, &a), &b) in keep.iter_mut().zip(a).zip(b) {
            *k &= u8::from(op(a, b));
        }
    };
    // One loop per operator, for the compiler to vectorize.
    match op {
        Comparison::Equal => each(keep, |a, b| a == b),
        Comparison::Unequal => each(keep, |a, b| a != b),
        Comparison::Less => each(keep, |a, b| a < b),
        Comparison::LessEqual => each(keep, |a, b| a <= b),
    }
}

/// Keeps the first of `rows[..n]` that pass; returns how many.
pub(super) fn retain(rows: &mut [u32; BLOCK], n: usize, pass: impl Fn(usize) -> bool) -> usize {
    let mut kept = 0;
    for i in 0..n.min(BLOCK) {
        let row = rows[i];
        // `kept <= i`: masked for the compiler alone.
        rows[kept % BLOCK] = row;
        kept += usize::from(pass(row as usize));
    }
    kept
}

pub(super) fn rows_range<T: Stored>(
    values: &[T],
    lo: i128,
    hi: i128,
    rows: &mut [u32; BLOCK],
    n: usize,
) -> usize {
    let (low, high) = (T::clamped(lo), T::clamped(hi));
    if lo > hi || low.wide() > hi || high.wide() < lo {
        return 0;
    }
    retain(rows, n, |r| {
        let v = values[r];
        (v >= low) & (v <= high)
    })
}

pub(super) fn rows_unequal<T: Stored>(
    values: &[T],
    other: i128,
    rows: &mut [u32; BLOCK],
    n: usize,
) -> usize {
    let value = T::clamped(other);
    if value.wide() != other {
        return n;
    }
    retain(rows, n, |r| values[r] != value)
}

pub(super) fn rows_compared<T: Stored>(
    a: &[T],
    op: Comparison,
    b: &[T],
    rows: &mut [u32; BLOCK],
    n: usize,
) -> usize {
    retain(rows, n, |r| op.of(a[r], b[r]))
}

/// Keeps the rows at which `keep` is set, by their position in `rows`.
pub(super) fn rows_kept(keep: &[u8], rows: &mut [u32; BLOCK], n: usize) -> usize {
    let mut kept = 0;
    for i in 0..n.min(BLOCK) {
        rows[kept % BLOCK] = rows[i];
        kept += usize::from(keep[i] != 0);
    }
    kept
}

/// The positions `keep` is set at.
pub(super) fn positions(keep: &[u8], rows: &mut [u32; BLOCK]) -> usize {
    let mut kept = 0;
    for (i, &k) in keep.iter().enumerate().take(BLOCK) {
        rows[kept % BLOCK] = i as u32;
        kept += usize::from(k != 0);
    }
    kept
}

pub(super) fn count(keep: &[u8]) -> usize {
    // At most BLOCK, in words the compiler sums in vectors.
    keep.iter().map(|&k| u32::from(k)).sum::<u32>() as usize
}

pub(super) fn add(a: &[i64], b: &[i64], out: &mut [i64]) {
    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *o = a.wrapping_add(b);
    }
}

pub(super) fn sub(a: &[i64], b: &[i64], out: &mut [i64]) {
    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *o = a.wrapping_sub(b);
    }
}

/// `narrow`: both factors fit 32 bits, whose products come in vectors.
pub(super) fn mul(a: &[i64], b: &[i64], out: &mut [i64], narrow: bool) {
    if narrow {
        for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
            *o = i64::from(a as i32) * i64::from(b as i32);
        }
    } else {
        for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
            *o = a.wrapping_mul(b);
        }
    }
}

pub(super) fn scale(a: &[i64], factor: i64, out: &mut [i64], narrow: bool) {
    if narrow {
        let factor = factor as i32;
        for (o, &a) in out.iter_mut().zip(a) {
            *o = i64::from(a as i32) * i64::from(factor);
        }
    } else {
        for (o, &a) in out.iter_mut().zip(a) {
            *o = a.wrapping_mul(factor);
        }
    }
}

/// The smallest (or largest) value that is kept and not NULL.
pub(super) fn extreme(
    values: &[i64],
    keep: Option<&[u8]>,
    nulls: Option<&[i64]>,
    min: bool,
) -> Option<i64> {
    let fold = |start: i64, better: fn(i64, i64) -> i64| match (keep, nulls) {
        (None, None) => (!values.is_empty()).then(|| values.iter().copied().fold(start, better)),
        _ => {
            let passes = |i: usize| {
                keep.is_none_or(|keep| keep[i] != 0) && nulls.is_none_or(|nulls| nulls[i] == 0)
            };
            (0..values.len())
                .filter(|&i| passes(i))
                .map(|i| values[i])
                .reduce(better)
        }
    };
    if min {
        fold(i64::MAX, i64::min)
    } else {
        fold(i64::MIN, i64::max)
    }
}

/// `out[i] = 0` where `nulls[i]` is 1.
pub(super) fn clear(values: &[i64], nulls: &[i64], out: &mut [i64]) {
    for ((o, &v), &null) in out.iter_mut().zip(values).zip(nulls) {
        *o = v & (null - 1);
    }
}

pub(super) fn total(values: &[i64]) -> i64 {
    values.iter().sum()
}

pub(super) fn total_kept(values: &[i64], keep: &[u8]) -> i64 {
    values
        .iter()
        .zip(keep)
        .map(|(&v, &k)| v & -i64::from(k))
        .sum()
}

/// Most sums one pass over the rows adds up.
pub(super) const WIDTH: usize = 8;

/// Adds one lane each to the `N` sums of every row's group. All sums of a
/// row are updated together, so rows of one group in a row wait for only one
/// earlier addition.
fn add_groups<const N: usize>(sums: &mut [i64], groups: &[u16], lanes: &[&[i64; BLOCK]]) {
    let lanes: [&[i64; BLOCK]; N] = std::array::from_fn(|i| lanes[i]);
    let (sums, _) = sums.as_chunks_mut::<N>();
    for (i, &g) in groups.iter().enumerate().take(BLOCK) {
        let sums = &mut sums[usize::from(g)];
        for (sum, lane) in sums.iter_mut().zip(&lanes) {
            *sum = sum.wrapping_add(lane[i]);
        }
    }
}

/// [`add_groups`] for up to [`WIDTH`] lanes; `sums` holds as many words per
/// group.
pub(super) fn add_lanes(sums: &mut [i64], groups: &[u16], lanes: &[&[i64; BLOCK]]) {
    match lanes.len() {
        0 => {}
        1 => add_groups::<1>(sums, groups, lanes),
        2 => add_groups::<2>(sums, groups, lanes),
        3 => add_groups::<3>(sums, groups, lanes),
        4 => add_groups::<4>(sums, groups, lanes),
        5 => add_groups::<5>(sums, groups, lanes),
        6 => add_groups::<6>(sums, groups, lanes),
        7 => add_groups::<7>(sums, groups, lanes),
        8 => add_groups::<8>(sums, groups, lanes),
        n => unreachable!("{n} lanes in one pass"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_cover_every_value() {
        let mut out = [0; BLOCK];
        for values in [
            vec![0i128],
            vec![-1],
            vec![1, -8],
            vec![i64::MAX.into()],
            vec![i64::MIN.into()],
        ] {
            let bound = load(&values, &mut out).unwrap();
            assert!(values.iter().all(|v| v.unsigned_abs() <= bound.into()));
            assert!(values.iter().zip(out).all(|(&v, w)| v == w.into()));
            assert_eq!(
                gather(&values, &[0], &mut out),
                load(&values[..1], &mut out)
            );
        }
        for wide in [
            i128::from(i64::MAX) + 1,
            i128::from(i64::MIN) - 1,
            i128::MAX,
        ] {
            assert_eq!(load(&[0, wide], &mut out), None);
            assert_eq!(gather(&[0, wide], &[1], &mut out), None);
            assert_eq!(gather(&[0, wide], &[0], &mut out), Some(1));
            // Not of a NULL.
            let mut nulls = [0; BLOCK];
            nulls[1] = 1;
            assert_eq!(load_valid(&[0, wide], None, &nulls, &mut out), Some(1));
            assert_eq!(out[1], 0);
        }
    }

    #[test]
    fn ranges_outside_a_type() {
        fn check<T: Stored>(values: &[T], lo: i128, hi: i128) {
            let expected: Vec<u8> = values
                .iter()
                .map(|v| u8::from((lo..=hi).contains(&v.wide())))
                .collect();
            let mut keep = vec![1; values.len()];
            keep_range(values, lo, hi, &mut keep);
            assert_eq!(keep, expected, "{lo}..={hi}");
            let mut rows = [0; BLOCK];
            let n = positions(&vec![1; values.len()], &mut rows);
            let kept = rows_range(values, lo, hi, &mut rows, n);
            let mut other = [0; BLOCK];
            assert_eq!(positions(&expected, &mut other), kept);
            assert_eq!(rows[..kept], other[..kept]);
        }
        let ends = [i128::MIN, -300, -128, -127, 0, 5, 127, 128, 300, i128::MAX];
        for lo in ends {
            for hi in ends {
                check(&[-128i8, -127, -1, 0, 5, 126, 127], lo, hi);
                check(&[i128::MIN, -300, 0, 5, 300, i128::MAX], lo, hi);
            }
        }
        let mut keep = [1; 2];
        keep_unequal(&[1i8, 44], 300, &mut keep);
        assert_eq!(keep, [1, 1]);
        keep_unequal(&[1i8, 44], 44, &mut keep);
        assert_eq!(keep, [1, 0]);
    }
}
