//! One integer for each row, in the order of the sort expressions.
//!
//! A column takes the bits that the range of its values needs, and one more if
//! any is NULL. So the columns of most sorts fit into 64 bits, together with
//! the number of the row, and almost all others into 128. A string takes the
//! bits of each place at which the strings differ, which leaves out what they
//! all start with. Where those are too many, strings with few different values
//! are numbered in their order.
//!
//! What does not fit is cut off. Then rows can be equal by their integers and
//! still differ: [`Layout::tied`] is the first column to compare them by.
use ::datafusion::{
    common::{Result, hash_utils::create_hashes},
    physical_plan::repartition::REPARTITION_RANDOM_STATE,
};
use arrow_array::{
    Array, ArrayRef,
    cast::AsArray,
    new_empty_array,
    types::{
        Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
        Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, SortOptions};
use std::{
    fmt::Debug,
    ops::{BitOr, BitXor, Shl, Shr},
};

/// Places of a string that are looked at.
const PLACES: usize = 64;
/// Different strings of a chunk that are worth to be numbered.
const MOST_STRINGS: usize = 1 << 12;
/// Strings that take no more than this are not worth to be numbered.
const FEW_BITS: u32 = 16;
/// Rows hashed at a time.
const HASHED: usize = 1 << 12;

/// The integer of a row.
pub(super) trait Key:
    Copy
    + Default
    + Debug
    + Ord
    + Send
    + Sync
    + 'static
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
{
    const BITS: u32;
    const MAX: Self;
    fn new(value: u64) -> Self;
    fn wide(value: u128) -> Self;
    /// The low bits.
    fn low(self) -> u64;
    fn trailing_zeros(self) -> u32;
}

macro_rules! key {
    ($ty:ty) => {
        impl Key for $ty {
            const BITS: u32 = <$ty>::BITS;
            const MAX: Self = <$ty>::MAX;
            #[inline(always)]
            fn new(value: u64) -> Self {
                value as $ty
            }
            #[inline(always)]
            fn wide(value: u128) -> Self {
                value as $ty
            }
            #[inline(always)]
            fn low(self) -> u64 {
                self as u64
            }
            #[inline(always)]
            fn trailing_zeros(self) -> u32 {
                self.trailing_zeros()
            }
        }
    };
}
key!(u64);
key!(u128);

/// Bits that hold `0..=last`.
pub(super) fn bits(last: u128) -> u32 {
    u128::BITS - last.leading_zeros()
}

/// Something done with the values of a column, by what they are.
trait Reader {
    type Out;
    /// `word` has the order of the values.
    fn words<T: Copy>(self, values: &[T], word: impl Fn(T) -> u64 + Copy) -> Self::Out;
    fn wide(self, values: &[i128]) -> Self::Out;
    fn text<'a>(self, string: impl Fn(usize) -> &'a [u8]) -> Self::Out;
    fn other(self) -> Self::Out;
}

fn read<R: Reader>(array: &dyn Array, reader: R) -> R::Out {
    use DataType::*;
    fn signed(v: impl Into<i64>) -> u64 {
        v.into() as u64 ^ 1 << 63
    }
    match array.data_type() {
        Boolean => {
            let values: Vec<bool> = array.as_boolean().values().iter().collect();
            reader.words(&values, u64::from)
        }
        Int8 => reader.words(array.as_primitive::<Int8Type>().values(), signed),
        Int16 => reader.words(array.as_primitive::<Int16Type>().values(), signed),
        Int32 => reader.words(array.as_primitive::<Int32Type>().values(), signed),
        Int64 => reader.words(array.as_primitive::<Int64Type>().values(), signed),
        UInt8 => reader.words(array.as_primitive::<UInt8Type>().values(), u64::from),
        UInt16 => reader.words(array.as_primitive::<UInt16Type>().values(), u64::from),
        UInt32 => reader.words(array.as_primitive::<UInt32Type>().values(), u64::from),
        UInt64 => reader.words(array.as_primitive::<UInt64Type>().values(), |v| v),
        Date32 => reader.words(array.as_primitive::<Date32Type>().values(), signed),
        // The order of `total_cmp`, in which Arrow sorts: -NaN, -infinity, ...,
        // -0, 0, ..., infinity, NaN.
        Float32 => reader.words(array.as_primitive::<Float32Type>().values(), |v: f32| {
            let bits = v.to_bits() as i32;
            signed(bits ^ ((bits >> 31) as u32 >> 1) as i32)
        }),
        Float64 => reader.words(array.as_primitive::<Float64Type>().values(), |v: f64| {
            let bits = v.to_bits() as i64;
            signed(bits ^ ((bits >> 63) as u64 >> 1) as i64)
        }),
        Timestamp(..) => match crate::arrow::long_values(array) {
            Some(values) => reader.words(values, signed),
            None => reader.other(),
        },
        Decimal128(..) => reader.wide(array.as_primitive::<Decimal128Type>().values()),
        Utf8 => {
            let strings = array.as_string::<i32>();
            reader.text(|row| strings.value(row).as_bytes())
        }
        LargeUtf8 => {
            let strings = array.as_string::<i64>();
            reader.text(|row| strings.value(row).as_bytes())
        }
        Utf8View => {
            let strings = array.as_string_view();
            reader.text(|row| strings.value(row).as_bytes())
        }
        _ => reader.other(),
    }
}

/// Whether values of this type have integers in their order, if only for what
/// they start with.
pub(super) fn has_order(ty: &DataType) -> bool {
    struct Has;
    impl Reader for Has {
        type Out = bool;
        fn words<T: Copy>(self, _: &[T], _: impl Fn(T) -> u64 + Copy) -> bool {
            true
        }
        fn wide(self, _: &[i128]) -> bool {
            true
        }
        fn text<'a>(self, _: impl Fn(usize) -> &'a [u8]) -> bool {
            true
        }
        fn other(self) -> bool {
            false
        }
    }
    read(&new_empty_array(ty), Has)
}

/// The least and the largest value.
#[derive(Clone, Copy, Debug)]
enum Range {
    /// Every row is NULL.
    Empty,
    Words(u64, u64),
    Wide(i128, i128),
    Text(Text),
    /// The integers say nothing about these values.
    Other,
}

/// The least and the largest byte at each place, 0 behind the end.
#[derive(Clone, Copy, Debug)]
struct Text {
    least: [u8; PLACES],
    largest: [u8; PLACES],
    /// Some string goes on behind the last place, or has a 0 that looks like
    /// its end.
    unclear: bool,
}

impl Text {
    const NONE: Self = Self {
        least: [u8::MAX; PLACES],
        largest: [0; PLACES],
        unclear: false,
    };

    fn add(&mut self, string: &[u8]) {
        let mut places = [0; PLACES];
        let len = string.len().min(PLACES);
        places[..len].copy_from_slice(&string[..len]);
        let zeros: u8 = places.iter().map(|&b| u8::from(b == 0)).sum();
        self.unclear |= string.len() > PLACES || usize::from(zeros) != PLACES - len;
        self.include(&places, &places);
    }

    fn include(&mut self, least: &[u8; PLACES], largest: &[u8; PLACES]) {
        for (to, &from) in self.least.iter_mut().zip(least) {
            *to = from.min(*to);
        }
        for (to, &from) in self.largest.iter_mut().zip(largest) {
            *to = from.max(*to);
        }
    }
}

impl Range {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Range::Empty, range) | (range, Range::Empty) => range,
            (Range::Words(a, b), Range::Words(c, d)) => Range::Words(a.min(c), b.max(d)),
            (Range::Wide(a, b), Range::Wide(c, d)) => Range::Wide(a.min(c), b.max(d)),
            (Range::Text(mut a), Range::Text(b)) => {
                a.include(&b.least, &b.largest);
                a.unclear |= b.unclear;
                Range::Text(a)
            }
            _ => Range::Other,
        }
    }
}

/// The values of one sort expression in some rows.
#[derive(Debug)]
pub(super) struct Column {
    pub(super) array: ArrayRef,
    nulls: Option<NullBuffer>,
    range: Range,
}

impl Column {
    pub(super) fn new(array: ArrayRef) -> Self {
        struct Look<'a>(Option<&'a NullBuffer>, usize);
        impl Look<'_> {
            fn fold<T>(&self, start: T, add: impl FnMut(T, usize) -> T) -> T {
                match self.0 {
                    None => (0..self.1).fold(start, add),
                    Some(nulls) => nulls.valid_indices().fold(start, add),
                }
            }
        }
        impl Reader for Look<'_> {
            type Out = Range;
            fn words<T: Copy>(self, values: &[T], word: impl Fn(T) -> u64 + Copy) -> Range {
                let ends = |(lo, hi): (u64, u64), v| (lo.min(word(v)), hi.max(word(v)));
                let none = (u64::MAX, 0);
                let (lo, hi) = match self.0 {
                    None => values.iter().copied().fold(none, ends),
                    Some(_) => self.fold(none, |all, row| ends(all, values[row])),
                };
                Range::Words(lo, hi)
            }
            fn wide(self, values: &[i128]) -> Range {
                let ends = |(lo, hi): (i128, i128), row| (lo.min(values[row]), hi.max(values[row]));
                let (lo, hi) = self.fold((i128::MAX, i128::MIN), ends);
                Range::Wide(lo, hi)
            }
            fn text<'a>(self, string: impl Fn(usize) -> &'a [u8]) -> Range {
                let mut text = Text::NONE;
                self.fold((), |(), row| text.add(string(row)));
                Range::Text(text)
            }
            fn other(self) -> Range {
                Range::Other
            }
        }
        let nulls = array.logical_nulls().filter(|n| n.null_count() > 0);
        let missing = nulls.as_ref().map_or(0, NullBuffer::null_count);
        let range = match missing == array.len() {
            true => Range::Empty,
            false => read(&array, Look(nulls.as_ref(), array.len())),
        };
        Self {
            array,
            nulls,
            range,
        }
    }
}

/// The different strings of a column.
pub(super) struct Strings {
    /// The number of each row's string, in the order in which they appear.
    codes: Vec<u16>,
    /// The first row of each.
    first: Vec<u32>,
}

/// `None` when there are too many, or the column has other values.
pub(super) fn strings(column: &Column) -> Result<Option<Strings>> {
    struct Number<'a>(&'a Column);
    impl Reader for Number<'_> {
        type Out = Result<Option<Strings>>;
        fn words<T: Copy>(self, _: &[T], _: impl Fn(T) -> u64 + Copy) -> Self::Out {
            Ok(None)
        }
        fn wide(self, _: &[i128]) -> Self::Out {
            Ok(None)
        }
        fn text<'a>(self, string: impl Fn(usize) -> &'a [u8]) -> Self::Out {
            const SLOTS: usize = MOST_STRINGS * 4;
            const FREE: u16 = u16::MAX;
            let Column { array, nulls, .. } = self.0;
            let mut slots = vec![(0, FREE); SLOTS];
            let mut codes = Vec::with_capacity(array.len());
            let mut first = vec![];
            let mut hashes = vec![0; HASHED];
            for start in (0..array.len()).step_by(HASHED) {
                let rows = HASHED.min(array.len() - start);
                let hashes = &mut hashes[..rows];
                hashes.fill(0);
                let part = array.slice(start, rows);
                create_hashes([&part], REPARTITION_RANDOM_STATE.random_state(), hashes)?;
                for (row, &hash) in (start..).zip(&*hashes) {
                    if nulls.as_ref().is_some_and(|n| n.is_null(row)) {
                        codes.push(0);
                        continue;
                    }
                    let mut slot = hash as usize % SLOTS;
                    let code = loop {
                        let (other, code) = slots[slot];
                        if code == FREE {
                            if first.len() == MOST_STRINGS {
                                return Ok(None);
                            }
                            let code = first.len() as u16;
                            slots[slot] = (hash, code);
                            first.push(row as u32);
                            break code;
                        }
                        if other == hash && string(first[code as usize] as usize) == string(row) {
                            break code;
                        }
                        slot = (slot + 1) % SLOTS;
                    };
                    codes.push(code);
                }
            }
            Ok(Some(Strings { codes, first }))
        }
        fn other(self) -> Self::Out {
            Ok(None)
        }
    }
    read(&column.array, Number(column))
}

/// The strings of `column` that `strings` found, each once.
fn different<'a>(column: &'a Column, strings: &Strings) -> Vec<&'a [u8]> {
    fn all<'a>(rows: &[u32], string: impl Fn(usize) -> &'a str) -> Vec<&'a [u8]> {
        rows.iter()
            .map(|&row| string(row as usize).as_bytes())
            .collect()
    }
    let (array, rows) = (&column.array, &strings.first);
    match array.data_type() {
        DataType::Utf8 => all(rows, |row| array.as_string::<i32>().value(row)),
        DataType::LargeUtf8 => all(rows, |row| array.as_string::<i64>().value(row)),
        DataType::Utf8View => all(rows, |row| array.as_string_view().value(row)),
        // Without a row that is not NULL.
        _ => vec![],
    }
}

/// Numbered strings of one sort expression.
#[derive(Debug)]
struct Ranks {
    /// Per chunk, the number of each row's string and its place in their order.
    chunks: Vec<(Vec<u16>, Vec<u32>)>,
    /// How many there are.
    count: usize,
}

impl Ranks {
    /// From what [`strings`] found in each chunk.
    fn new<'a>(chunks: impl Iterator<Item = &'a Column> + Clone, found: Vec<Strings>) -> Self {
        let mut sorted: Vec<&[u8]> = chunks
            .clone()
            .zip(&found)
            .flat_map(|(column, strings)| different(column, strings))
            .collect();
        sorted.sort_unstable();
        sorted.dedup();
        let place = |string: &[u8]| {
            let found = sorted.binary_search(&string);
            found.expect("one of the strings") as u32
        };
        let chunks = chunks
            .zip(found)
            .map(|(column, strings)| {
                let places = different(column, &strings).into_iter().map(place).collect();
                (strings.codes, places)
            })
            .collect();
        Self {
            chunks,
            count: sorted.len(),
        }
    }
}

#[derive(Debug)]
enum Encoding {
    /// All rows have the same value, or none that is known.
    Nothing,
    /// The distance from `from`, without its lowest bits.
    Words {
        from: u64,
        cut: u32,
    },
    Wide {
        from: i128,
        cut: u32,
    },
    /// Of each place, its distance from a byte and the bits it takes.
    Places(Vec<(usize, u8, u32)>),
    Ranks(Ranks),
}

/// The bits of one sort expression.
#[derive(Debug)]
struct Field {
    encoding: Encoding,
    bits: u32,
    descending: bool,
    /// Whether NULL comes first, if there is any. Takes another bit.
    nulls_first: Option<bool>,
}

/// How the sort expressions become an integer. The number of the row has the
/// lowest bits, so that no two are equal.
#[derive(Debug)]
pub(super) struct Layout {
    fields: Vec<Field>,
    /// Bits of the sort expressions.
    pub(super) bits: u32,
    /// Bits of a row's number within its chunk, and of the chunk's.
    row_bits: u32,
    chunk_bits: u32,
    /// The first sort expression that rows with equal bits can still differ
    /// by.
    pub(super) tied: Option<usize>,
}

impl Layout {
    /// `chunks` has a column for each of `options`. `numbered` are some of them
    /// with what [`strings`] found in each chunk. The result has those whose
    /// strings are long, too.
    pub(super) fn new(
        chunks: &[&[Column]],
        options: &[SortOptions],
        mut numbered: Vec<(usize, Vec<Strings>)>,
    ) -> (Self, Vec<usize>) {
        let longest = chunks.iter().map(|c| c[0].array.len()).max().unwrap_or(0);
        let row_bits = bits(longest.saturating_sub(1) as u128);
        let chunk_bits = bits(chunks.len().saturating_sub(1) as u128);
        let mut room = u128::BITS - 1 - row_bits - chunk_bits;
        let mut long = vec![];
        let mut fields = vec![];
        let mut tied = None;
        for (at, options) in options.iter().enumerate() {
            let column = chunks.iter().map(|c| &c[at]);
            let mut range = Range::Empty;
            column.clone().for_each(|c| range = range.and(c.range));
            let nulls = column.clone().any(|c| c.nulls.is_some());
            let descending = options.descending;
            let nulls_first = nulls.then_some(options.nulls_first);
            if nulls {
                let Some(rest) = room.checked_sub(1) else {
                    tied = Some(at);
                    break;
                };
                room = rest;
            }
            let (encoding, bits, whole) = match numbered.iter().position(|(n, _)| *n == at) {
                Some(found) => {
                    let ranks = Ranks::new(column, numbered.swap_remove(found).1);
                    let bits = bits(ranks.count.saturating_sub(1) as u128);
                    (Encoding::Ranks(ranks), bits, bits <= room)
                }
                None => encoding(range, descending, room),
            };
            if matches!(range, Range::Text(_)) && (bits > FEW_BITS || !whole) {
                long.push(at);
            }
            // Numbers without room for them. The integers tell enough without.
            let (encoding, bits) = match bits <= room {
                true => (encoding, bits),
                false => (Encoding::Nothing, 0),
            };
            room -= bits;
            fields.push(Field {
                encoding,
                bits,
                descending,
                nulls_first,
            });
            if !whole {
                tied = Some(at);
                break;
            }
        }
        let bits = fields
            .iter()
            .map(|f| f.bits + u32::from(f.nulls_first.is_some()));
        let layout = Self {
            bits: bits.sum(),
            fields,
            row_bits,
            chunk_bits,
            tied,
        };
        (layout, long)
    }

    /// Bits of the number of a row.
    pub(super) fn number_bits(&self) -> u32 {
        self.row_bits + self.chunk_bits
    }

    /// The chunk of a row, and where it is there.
    #[inline(always)]
    pub(super) fn row<K: Key>(&self, key: K) -> (usize, usize) {
        let number = key.low() & ((1 << self.number_bits()) - 1);
        let row = number & ((1 << self.row_bits) - 1);
        ((number >> self.row_bits) as usize, row as usize)
    }

    /// The integers of all rows of chunk number `chunk`.
    pub(super) fn encode<K: Key>(&self, columns: &[Column], chunk: usize) -> Vec<K> {
        let mut keys = vec![K::default(); columns[0].array.len()];
        for (at, (field, column)) in self.fields.iter().zip(columns).enumerate() {
            debug_assert!(at == 0 || self.tied.is_none_or(|tied| at <= tied));
            let nulls = column.nulls.as_ref();
            if let Encoding::Ranks(ranks) = &field.encoding {
                let (codes, places) = &ranks.chunks[chunk];
                let last = ranks.count.saturating_sub(1) as u64;
                let values = codes.iter().map(|&code| {
                    // Every row is NULL if there is none.
                    let place = places.get(code as usize).map_or(0, |&p| u64::from(p));
                    K::new(if field.descending {
                        last - place
                    } else {
                        place
                    })
                });
                field.push(&mut keys, nulls, values);
            } else if let Range::Empty = column.range {
                field.push(&mut keys, nulls, std::iter::repeat(K::default()));
            } else {
                read(&column.array, Write(&mut keys, field, nulls));
            }
        }
        let chunk = (chunk as u64) << self.row_bits;
        for (row, key) in keys.iter_mut().enumerate() {
            *key = (*key << self.number_bits()) | K::new(chunk | row as u64);
        }
        keys
    }
}

/// How the values between the ends of `range` are stored in at most `room` bits,
/// how many they take, and whether that is all of them.
fn encoding(range: Range, descending: bool, room: u32) -> (Encoding, u32, bool) {
    let cut = |range: u128| {
        let bits = bits(range);
        (bits.saturating_sub(room), bits.min(room))
    };
    match range {
        Range::Empty => (Encoding::Nothing, 0, true),
        Range::Other => (Encoding::Nothing, 0, false),
        Range::Words(lo, hi) => {
            let (cut, bits) = cut((hi - lo).into());
            let from = if descending { hi } else { lo };
            match bits {
                0 => (Encoding::Nothing, 0, cut == 0),
                _ => (Encoding::Words { from, cut }, bits, cut == 0),
            }
        }
        Range::Wide(lo, hi) => {
            let (cut, bits) = cut(hi.wrapping_sub(lo) as u128);
            let from = if descending { hi } else { lo };
            match bits {
                0 => (Encoding::Nothing, 0, cut == 0),
                _ => (Encoding::Wide { from, cut }, bits, cut == 0),
            }
        }
        Range::Text(text) => {
            let ends = text.least.iter().zip(&text.largest).enumerate();
            let (mut used, mut whole) = (0, !text.unclear);
            let mut places = vec![];
            for (place, (&least, &largest)) in ends.filter(|(_, (a, b))| a != b) {
                let bits = bits((largest - least).into());
                if used + bits > room {
                    whole = false;
                    break;
                }
                used += bits;
                places.push((place, if descending { largest } else { least }, bits));
            }
            (Encoding::Places(places), used, whole)
        }
    }
}

impl Field {
    /// Put `values` behind the bits of `keys`.
    fn push<K: Key>(
        &self,
        keys: &mut [K],
        nulls: Option<&NullBuffer>,
        values: impl Iterator<Item = K>,
    ) {
        let bits = self.bits;
        let Some(first) = self.nulls_first else {
            if bits > 0 {
                let rows = keys.iter_mut().zip(values);
                rows.for_each(|(key, value)| *key = (*key << bits) | value);
            }
            return;
        };
        let flag = |set: bool| K::new(set.into()) << bits;
        let (valid, null) = (flag(first), flag(!first));
        let rows = keys.iter_mut().zip(values);
        match nulls {
            None => rows.for_each(|(key, value)| *key = (*key << (bits + 1)) | valid | value),
            Some(nulls) => rows.zip(nulls).for_each(|((key, value), is_valid)| {
                let value = if is_valid { valid | value } else { null };
                *key = (*key << (bits + 1)) | value;
            }),
        }
    }
}

/// Puts the values of a column behind the bits of the integers.
struct Write<'a, K>(&'a mut [K], &'a Field, Option<&'a NullBuffer>);

impl<K: Key> Reader for Write<'_, K> {
    type Out = ();
    fn words<T: Copy>(self, values: &[T], word: impl Fn(T) -> u64 + Copy) {
        let Self(keys, field, nulls) = self;
        let values = values.iter().copied();
        match field.encoding {
            Encoding::Words { from, cut } if field.descending => {
                // What is below a NULL can be anything.
                let value = |v| K::new(from.wrapping_sub(word(v)) >> cut);
                field.push(keys, nulls, values.map(value));
            }
            Encoding::Words { from, cut } => {
                let value = |v| K::new(word(v).wrapping_sub(from) >> cut);
                field.push(keys, nulls, values.map(value));
            }
            _ => field.push(keys, nulls, values.map(|_| K::default())),
        }
    }
    fn wide(self, values: &[i128]) {
        let Self(keys, field, nulls) = self;
        let (from, cut) = match field.encoding {
            Encoding::Wide { from, cut } => (from, cut),
            _ => return field.push(keys, nulls, values.iter().map(|_| K::default())),
        };
        let value = |&v: &i128| {
            let distance = match field.descending {
                true => from.wrapping_sub(v),
                false => v.wrapping_sub(from),
            };
            K::wide(distance as u128 >> cut)
        };
        field.push(keys, nulls, values.iter().map(value));
    }
    fn text<'a>(self, string: impl Fn(usize) -> &'a [u8]) {
        let Self(keys, field, nulls) = self;
        let Encoding::Places(places) = &field.encoding else {
            return field.push(keys, nulls, std::iter::repeat(K::default()));
        };
        let value = |row| {
            if nulls.is_some_and(|n| n.is_null(row)) {
                return K::default();
            }
            let string = string(row);
            places
                .iter()
                .fold(K::default(), |value, &(place, from, bits)| {
                    let byte = string.get(place).copied().unwrap_or(0);
                    value << bits | K::new(byte.abs_diff(from).into())
                })
        };
        let rows = 0..keys.len();
        field.push(keys, nulls, rows.map(value));
    }
    fn other(self) {
        let Self(keys, field, nulls) = self;
        field.push(keys, nulls, std::iter::repeat(K::default()));
    }
}
