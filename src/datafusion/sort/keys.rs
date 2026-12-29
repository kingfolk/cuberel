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
//! still differ. For them, another [`Layout`] goes on where the first one
//! ended.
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
    ops::{BitOr, BitXor, Range, Shl, Shr},
};

/// Places of a string that are looked at.
const PLACES: usize = 64;
/// Different strings of a chunk that are worth to be numbered.
const MOST_STRINGS: usize = 1 << 12;
/// Strings that take no more than this are not worth to be numbered.
const FEW_BITS: u32 = 16;
/// Rows whose strings are read ahead of time.
const AHEAD: usize = 64;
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
pub(in crate::datafusion) fn has_order(ty: &DataType) -> bool {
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
enum Values {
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

impl Values {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Values::Empty, range) | (range, Values::Empty) => range,
            (Values::Words(a, b), Values::Words(c, d)) => Values::Words(a.min(c), b.max(d)),
            (Values::Wide(a, b), Values::Wide(c, d)) => Values::Wide(a.min(c), b.max(d)),
            (Values::Text(mut a), Values::Text(b)) => {
                a.include(&b.least, &b.largest);
                a.unclear |= b.unclear;
                Values::Text(a)
            }
            _ => Values::Other,
        }
    }
}

/// The values of one sort expression in some rows.
#[derive(Debug)]
pub(super) struct Column {
    pub(super) array: ArrayRef,
    nulls: Option<NullBuffer>,
    values: Values,
    /// What all values are multiples of, see [`step`].
    step: u64,
}

/// Many timestamps count microseconds or less, but only name whole
/// milliseconds or seconds: the largest of these steps that all of them are
/// multiples of. Without it they often need no more than 64 bits.
fn step(array: &dyn Array) -> u64 {
    fn all<const STEP: i64>(values: &[i64]) -> Option<u64> {
        let multiples = values.iter().all(|value| value % STEP == 0);
        multiples.then_some(STEP as u64)
    }
    let values = match array.data_type() {
        DataType::Timestamp(..) => crate::arrow::long_values(array),
        _ => None,
    };
    let step = values.and_then(|v| {
        let large = || all::<1_000_000_000>(v).or_else(|| all::<1_000_000>(v));
        all::<1000>(v).map(|step| large().unwrap_or(step))
    });
    step.unwrap_or(1)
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
            type Out = Values;
            fn words<T: Copy>(self, values: &[T], word: impl Fn(T) -> u64 + Copy) -> Values {
                let ends = |(lo, hi): (u64, u64), v| (lo.min(word(v)), hi.max(word(v)));
                let none = (u64::MAX, 0);
                let (lo, hi) = match self.0 {
                    None => values.iter().copied().fold(none, ends),
                    Some(_) => self.fold(none, |all, row| ends(all, values[row])),
                };
                Values::Words(lo, hi)
            }
            fn wide(self, values: &[i128]) -> Values {
                let ends = |(lo, hi): (i128, i128), row| (lo.min(values[row]), hi.max(values[row]));
                let (lo, hi) = self.fold((i128::MAX, i128::MIN), ends);
                Values::Wide(lo, hi)
            }
            fn text<'a>(self, string: impl Fn(usize) -> &'a [u8]) -> Values {
                let mut text = Text::NONE;
                self.fold((), |(), row| text.add(string(row)));
                Values::Text(text)
            }
            fn other(self) -> Values {
                Values::Other
            }
        }
        let nulls = array.logical_nulls().filter(|n| n.null_count() > 0);
        let missing = nulls.as_ref().map_or(0, NullBuffer::null_count);
        let range = match missing == array.len() {
            true => Values::Empty,
            false => read(&array, Look(nulls.as_ref(), array.len())),
        };
        let step = match range {
            // Has no say in it.
            Values::Empty => u64::MAX,
            _ => step(&array),
        };
        Self {
            array,
            nulls,
            values: range,
            step,
        }
    }

    /// For a layout that is known already.
    pub(super) fn some(array: ArrayRef) -> Self {
        let nulls = array.logical_nulls().filter(|n| n.null_count() > 0);
        let range = match &nulls {
            Some(nulls) if nulls.null_count() == array.len() => Values::Empty,
            _ => Values::Other,
        };
        Self {
            array,
            nulls,
            values: range,
            step: 1,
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
    /// The distance from `from`, in steps, without its lowest bits.
    Words {
        from: u64,
        step: u64,
        cut: u32,
    },
    Wide {
        from: i128,
        cut: u32,
    },
    Places(Vec<Word>),
    Ranks(Ranks),
}

/// Eight places of a string, as one integer.
#[derive(Debug)]
struct Word {
    /// The first of them.
    at: usize,
    /// What their distances are measured from. No byte is on the other side of
    /// it, so that one subtraction does for all.
    from: u64,
    /// The bits that the distances take.
    mask: u64,
    /// The bits to move by 1, 2, 4, ... places, which brings all together.
    moves: [u64; 6],
    bits: u32,
}

impl Word {
    /// For the places from `at`, without any bits yet.
    fn new(at: usize, text: &Text, descending: bool) -> Self {
        // Nothing is known about the places behind the last one.
        let (ends, other) = match descending {
            true => (&text.largest, u8::MAX),
            false => (&text.least, 0),
        };
        let from = |k| ends.get(at + k).copied().unwrap_or(other);
        Self {
            at,
            from: u64::from_be_bytes(std::array::from_fn(from)),
            mask: 0,
            moves: [0; 6],
            bits: 0,
        }
    }

    /// Take `bits` of `place`, too.
    fn add(&mut self, place: usize, bits: u32) {
        self.mask |= ((1 << bits) - 1) << (56 - 8 * (place - self.at));
        self.bits += bits;
    }

    /// Find the moves. From Hacker's Delight, 7-4.
    fn finish(&mut self) {
        let mut mask = self.mask;
        let mut right = !mask << 1;
        for (by, moves) in self.moves.iter_mut().enumerate() {
            let odd = (0..6).fold(right, |odd, k| odd ^ odd << (1 << k));
            *moves = odd & mask;
            mask = (mask ^ *moves) | *moves >> (1 << by);
            right &= !odd;
        }
    }

    #[inline(always)]
    fn of(&self, string: &[u8], descending: bool) -> u64 {
        let word = eight(string, self.at);
        let distances = match descending {
            true => self.from.wrapping_sub(word),
            false => word.wrapping_sub(self.from),
        };
        let mut bits = distances & self.mask;
        for (by, moves) in self.moves.iter().enumerate() {
            let moved = bits & moves;
            bits = (bits ^ moved) | moved >> (1 << by);
        }
        bits
    }
}

/// The bytes of `string` from `at`, the first one highest. 0 behind the end.
#[inline(always)]
fn eight(string: &[u8], at: usize) -> u64 {
    if let Some(all) = string.get(at..).and_then(<[u8]>::first_chunk) {
        return u64::from_be_bytes(*all);
    }
    let left = string.len().saturating_sub(at) as u32;
    match string.last_chunk() {
        _ if left == 0 => 0,
        Some(last) => u64::from_be_bytes(*last) << (64 - 8 * left),
        None => {
            let bytes = string[at..].iter().zip((0..8).rev());
            bytes.fold(0, |word, (&byte, k)| word | u64::from(byte) << (8 * k))
        }
    }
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

/// Where in the sort expressions a layout starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Start {
    pub(super) column: usize,
    /// The place in its strings.
    place: usize,
}

/// How the sort expressions, from one of them on, become an integer.
#[derive(Debug)]
pub(super) struct Layout {
    start: Start,
    fields: Vec<Field>,
    /// Bits of the sort expressions.
    pub(super) bits: u32,
    /// Bits of a row's number within its chunk, and of the chunk's. They are
    /// the lowest, so that no two integers are equal.
    row_bits: u32,
    chunk_bits: u32,
    /// Where rows with equal bits can still differ.
    pub(super) tied: Option<Start>,
}

impl Layout {
    /// `chunks` has a column for each of `options`. `numbered` are some of them
    /// with what [`strings`] found in each chunk. The result has those whose
    /// strings are long, too.
    pub(super) fn new(
        chunks: &[&[Column]],
        options: &[SortOptions],
        numbered: Vec<(usize, Vec<Strings>)>,
    ) -> (Self, Vec<usize>) {
        let longest = chunks.iter().map(|c| c[0].array.len()).max().unwrap_or(0);
        let row_bits = bits(longest.saturating_sub(1) as u128);
        let chunk_bits = bits(chunks.len().saturating_sub(1) as u128);
        let number = (row_bits, chunk_bits);
        Self::from(Start::default(), chunks, options, number, numbered)
    }

    /// For the rows that are equal by this one. Its integers have no number.
    /// `None` when nothing more is known about their order.
    pub(super) fn next(&self, chunks: &[&[Column]], options: &[SortOptions]) -> Option<Self> {
        let start = self.tied?;
        let next = Self::from(start, chunks, options, (0, 0), vec![]).0;
        (next.bits > 0 && next.tied != Some(start)).then_some(next)
    }

    fn from(
        start: Start,
        chunks: &[&[Column]],
        options: &[SortOptions],
        (row_bits, chunk_bits): (u32, u32),
        mut numbered: Vec<(usize, Vec<Strings>)>,
    ) -> (Self, Vec<usize>) {
        let mut room = u128::BITS - 1 - row_bits - chunk_bits;
        let mut long = vec![];
        let mut fields = vec![];
        let mut tied = None;
        for (at, options) in options.iter().enumerate().skip(start.column) {
            let place = if at == start.column { start.place } else { 0 };
            let start = |place| Start { column: at, place };
            let column = chunks.iter().map(|c| &c[at]);
            let mut range = Values::Empty;
            column.clone().for_each(|c| range = range.and(c.values));
            // Each one is a multiple of the smaller ones.
            let step = column.clone().map(|c| c.step).min().unwrap_or(1);
            let nulls = column.clone().any(|c| c.nulls.is_some());
            let descending = options.descending;
            let nulls_first = nulls.then_some(options.nulls_first);
            if nulls {
                let Some(rest) = room.checked_sub(1) else {
                    tied = Some(start(place));
                    break;
                };
                room = rest;
            }
            let (encoding, bits, rest) = match numbered.iter().position(|(n, _)| *n == at) {
                Some(found) => {
                    let ranks = Ranks::new(column, numbered.swap_remove(found).1);
                    let bits = bits(ranks.count.saturating_sub(1) as u128);
                    (Encoding::Ranks(ranks), bits, (bits > room).then_some(0))
                }
                None => encoding(range, step, place, descending, room),
            };
            if matches!(range, Values::Text(_)) && (bits > FEW_BITS || rest.is_some()) {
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
            if let Some(place) = rest {
                tied = Some(start(place));
                break;
            }
        }
        let layout = Self {
            start,
            bits: fields.iter().map(Field::width).sum(),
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

    /// The bits below the first `count` sort expressions, if rows that are equal
    /// above them have equal values of these.
    pub(super) fn below(&self, count: usize) -> Option<u32> {
        let whole = self.tied.is_none_or(|tied| tied.column >= count);
        let others = self.fields.get(count..).filter(|_| whole)?;
        Some(self.number_bits() + others.iter().map(Field::width).sum::<u32>())
    }

    /// The chunk of a row, and where it is there.
    #[inline(always)]
    pub(super) fn row<K: Key>(&self, key: K) -> (usize, usize) {
        let number = key.low() & ((1 << self.number_bits()) - 1);
        let row = number & ((1 << self.row_bits) - 1);
        ((number >> self.row_bits) as usize, row as usize)
    }

    /// The integers of all rows of chunk number `chunk`.
    pub(super) fn numbered<K: Key>(&self, columns: &[Column], chunk: usize) -> Vec<K> {
        let mut keys = self.encode(columns, chunk);
        let chunk = (chunk as u64) << self.row_bits;
        for (row, key) in keys.iter_mut().enumerate() {
            *key = (*key << self.number_bits()) | K::new(chunk | row as u64);
        }
        keys
    }

    /// The sort expressions that this needs.
    pub(super) fn columns(&self) -> Range<usize> {
        self.start.column..self.start.column + self.fields.len()
    }

    /// The same without numbers, from only [`Self::columns`].
    pub(super) fn encode<K: Key>(&self, columns: &[Column], chunk: usize) -> Vec<K> {
        let mut keys = vec![K::default(); columns[0].array.len()];
        // Rows that are equal by another layout were in many places before.
        let scattered = self.start != Start::default();
        for (field, column) in self.fields.iter().zip(columns) {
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
            } else if let Values::Empty = column.values {
                field.push(&mut keys, nulls, std::iter::repeat(K::default()));
            } else {
                read(&column.array, Write(&mut keys, field, nulls, scattered));
            }
        }
        keys
    }
}

/// How the values between the ends of `range`, multiples of `step`, are stored
/// in at most `room` bits, how many they take, and where to go on if that is
/// not all of them. Strings start at `place`.
fn encoding(
    range: Values,
    step: u64,
    place: usize,
    descending: bool,
    room: u32,
) -> (Encoding, u32, Option<usize>) {
    let cut = |range: u128| {
        let bits = bits(range);
        (bits.saturating_sub(room), bits.min(room))
    };
    let rest = |cut: u32| (cut > 0).then_some(0);
    match range {
        Values::Empty => (Encoding::Nothing, 0, None),
        Values::Other => (Encoding::Nothing, 0, Some(0)),
        Values::Words(lo, hi) => {
            let (cut, bits) = cut(((hi - lo) / step).into());
            let from = if descending { hi } else { lo };
            match bits {
                0 => (Encoding::Nothing, 0, rest(cut)),
                _ => (Encoding::Words { from, step, cut }, bits, rest(cut)),
            }
        }
        Values::Wide(lo, hi) => {
            let (cut, bits) = cut(hi.wrapping_sub(lo) as u128);
            let from = if descending { hi } else { lo };
            match bits {
                0 => (Encoding::Nothing, 0, rest(cut)),
                _ => (Encoding::Wide { from, cut }, bits, rest(cut)),
            }
        }
        Values::Text(text) => {
            let ends = text.least.iter().zip(&text.largest).enumerate().skip(place);
            // Behind the last place, nothing is known.
            let (mut used, mut rest) = (0, text.unclear.then_some(PLACES));
            let mut words: Vec<Word> = vec![];
            for (place, (&least, &largest)) in ends.filter(|(_, (a, b))| a != b) {
                let bits = bits((largest - least).into());
                if used + bits > room {
                    rest = Some(place);
                    break;
                }
                used += bits;
                if words.last().is_none_or(|word| place - word.at >= 8) {
                    words.push(Word::new(place, &text, descending));
                }
                words.last_mut().unwrap().add(place, bits);
            }
            words.iter_mut().for_each(Word::finish);
            (Encoding::Places(words), used, rest)
        }
    }
}

impl Field {
    fn width(&self) -> u32 {
        self.bits + u32::from(self.nulls_first.is_some())
    }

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

/// Puts the values of a column behind the bits of the integers. The last one
/// says whether its strings lie in no order, so that each has to be waited for.
struct Write<'a, K>(&'a mut [K], &'a Field, Option<&'a NullBuffer>, bool);

impl<K: Key> Reader for Write<'_, K> {
    type Out = ();
    fn words<T: Copy>(self, values: &[T], word: impl Fn(T) -> u64 + Copy) {
        let Self(keys, field, nulls, _) = self;
        let values = values.iter().copied();
        // What is below a NULL can be anything.
        let distance = |from: u64, v| match field.descending {
            true => from.wrapping_sub(word(v)),
            false => word(v).wrapping_sub(from),
        };
        match field.encoding {
            Encoding::Words { from, step: 1, cut } => {
                let value = |v| K::new(distance(from, v) >> cut);
                field.push(keys, nulls, values.map(value));
            }
            Encoding::Words { from, step, cut } => {
                let value = |v| K::new((distance(from, v) / step) >> cut);
                field.push(keys, nulls, values.map(value));
            }
            _ => field.push(keys, nulls, values.map(|_| K::default())),
        }
    }
    fn wide(self, values: &[i128]) {
        let Self(keys, field, nulls, _) = self;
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
        let Self(keys, field, nulls, scattered) = self;
        let Encoding::Places(words) = &field.encoding else {
            return field.push(keys, nulls, std::iter::repeat(K::default()));
        };
        let (last, first) = (keys.len(), words.first().map_or(0, |word| word.at));
        let value = |row| {
            if scattered && row % AHEAD == 0 {
                let rows = row..last.min(row + AHEAD);
                let read = rows.map(|row| string(row).get(first).copied().unwrap_or(0));
                std::hint::black_box(read.fold(0, |all, byte| all ^ byte));
            }
            if nulls.is_some_and(|n| n.is_null(row)) {
                return K::default();
            }
            let string = string(row);
            words.iter().fold(K::default(), |value, word| {
                value << word.bits | K::new(word.of(string, field.descending))
            })
        };
        let rows = 0..keys.len();
        field.push(keys, nulls, rows.map(value));
    }
    fn other(self) {
        let Self(keys, field, nulls, _) = self;
        field.push(keys, nulls, std::iter::repeat(K::default()));
    }
}
