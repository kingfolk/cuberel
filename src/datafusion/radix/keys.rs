//! Group keys of one or more columns as arrays of words.
//!
//! Narrow columns and NULL flags are packed. A string takes the two words of
//! its Arrow view: its length with the first four bytes, then the other eight
//! bytes or, beyond 12 bytes, where its bytes are. Keys with a string start
//! with their hash, so that keys that differ are told apart without reading
//! those bytes.
use ::datafusion::{
    arrow::{
        array::{ArrayData, BooleanArray, make_array},
        compute::cast,
    },
    common::{Result, hash_utils::create_hashes},
    physical_plan::repartition::REPARTITION_RANDOM_STATE,
};
use arrow_array::{Array, ArrayRef, StringViewArray, cast::AsArray};
use arrow_buffer::{ArrowNativeType, BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::DataType;
use std::{ops::Deref, sync::Arc};

/// The widest key, in words.
pub(super) const MAX_WORDS: usize = 8;
/// Low bits of a hash word that hold NULL flags.
const FLAGS: u32 = 8;
/// Bytes a view holds itself.
const INLINE: u32 = 12;
/// Bytes of one arena chunk, unless a string is longer.
const CHUNK: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Repr {
    /// A value of this many bits, which share their word.
    Bits(u32),
    Boolean,
    /// 128 bits in two words.
    Wide,
    Text,
}

#[derive(Clone, Copy, Debug)]
struct Bit {
    word: usize,
    shift: u32,
}

#[derive(Debug)]
struct Column {
    data_type: DataType,
    repr: Repr,
    at: Bit,
    /// Set when the column is NULL, in which case its value is zero.
    null: Option<Bit>,
}

/// Where each key column goes.
#[derive(Debug)]
pub(super) struct Layout {
    columns: Vec<Column>,
    words: usize,
    /// The first word of each string.
    texts: Vec<usize>,
    /// The only column is a number and may be NULL: the caller keeps the NULL
    /// key's group apart, so that the key stays short.
    null_group: bool,
}

/// One batch's keys.
pub(super) struct Keys<const N: usize> {
    pub(super) rows: Vec<[u64; N]>,
    /// The hash DataFusion's repartition uses.
    pub(super) hashes: Vec<u64>,
    /// Rows of the NULL group, see [`Layout::null_group`].
    pub(super) nulls: Option<NullBuffer>,
    texts: Vec<StringViewArray>,
}

impl<const N: usize> Default for Keys<N> {
    fn default() -> Self {
        Self {
            rows: vec![],
            hashes: vec![],
            nulls: None,
            texts: vec![],
        }
    }
}

/// The bytes of long strings.
#[derive(Default)]
pub(super) struct Arena {
    chunks: Vec<Vec<u8>>,
}

impl Arena {
    /// The second word of a view of the copied `bytes`.
    pub(super) fn add(&mut self, bytes: &[u8]) -> u64 {
        let room = |c: &Vec<u8>| c.capacity() - c.len() >= bytes.len();
        if !self.chunks.last().is_some_and(room) {
            self.chunks.push(Vec::with_capacity(CHUNK.max(bytes.len())));
        }
        let index = self.chunks.len() as u64 - 1;
        let chunk = &mut self.chunks[index as usize];
        let offset = chunk.len() as u64;
        chunk.extend_from_slice(bytes);
        offset << 32 | index
    }
    pub(super) fn chunks(&self) -> &[Vec<u8>] {
        &self.chunks
    }
    pub(super) fn bytes(&self) -> usize {
        self.chunks.iter().map(Vec::capacity).sum()
    }
    pub(super) fn into_buffers(self) -> Vec<Buffer> {
        self.chunks.into_iter().map(Buffer::from_vec).collect()
    }
}

/// The bytes of a long string whose view is `head` and `tail`.
#[inline]
pub(super) fn bytes<B: Deref<Target = [u8]>>(buffers: &[B], head: u64, tail: u64) -> &[u8] {
    let at = (tail >> 32) as usize;
    &buffers[tail as u32 as usize][at..at + head as u32 as usize]
}

#[inline]
pub(super) fn long(head: u64) -> bool {
    head as u32 > INLINE
}

impl Layout {
    /// `None`: some type is not supported, or the key is too wide.
    pub(super) fn new(columns: impl IntoIterator<Item = (DataType, bool)>) -> Option<Self> {
        let columns: Vec<(DataType, bool, Repr)> = columns
            .into_iter()
            .map(|(data_type, nullable)| {
                let repr = match &data_type {
                    DataType::Boolean => Repr::Boolean,
                    DataType::Int8 | DataType::UInt8 => Repr::Bits(8),
                    DataType::Int16 | DataType::UInt16 => Repr::Bits(16),
                    DataType::Int32 | DataType::UInt32 | DataType::Date32 => Repr::Bits(32),
                    DataType::Int64 | DataType::UInt64 | DataType::Timestamp(..) => Repr::Bits(64),
                    DataType::Decimal128(..) => Repr::Wide,
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Repr::Text,
                    _ => return None,
                };
                Some((data_type, nullable, repr))
            })
            .collect::<Option<_>>()?;
        if columns.is_empty() {
            return None;
        }
        // Bits used of each word.
        let mut used: Vec<u32> = vec![];
        let text = columns.iter().any(|c| c.2 == Repr::Text);
        if text {
            used.push(64);
        }
        let mut place = |bits: u32| {
            if bits == 128 {
                used.extend([64, 64]);
                return Bit {
                    word: used.len() - 2,
                    shift: 0,
                };
            }
            let word = (used.iter().position(|u| u + bits <= 64)).unwrap_or_else(|| {
                used.push(0);
                used.len() - 1
            });
            let shift = used[word];
            used[word] += bits;
            Bit { word, shift }
        };
        let bits = |repr| match repr {
            Repr::Bits(bits) => bits,
            Repr::Boolean => 1,
            Repr::Wide | Repr::Text => 128,
        };
        // The widest first, so that no word is left with a gap another fills.
        let mut order: Vec<usize> = (0..columns.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(bits(columns[i].2)));
        let mut at = vec![Bit { word: 0, shift: 0 }; columns.len()];
        for i in order {
            at[i] = place(bits(columns[i].2));
        }
        let null_group = matches!(&columns[..], [(_, true, repr)] if *repr != Repr::Text);
        let mut flags = 0;
        let nulls: Vec<_> = columns
            .iter()
            .map(|&(_, nullable, _)| {
                (nullable && !null_group).then(|| {
                    if text && flags < FLAGS {
                        flags += 1;
                        return Bit {
                            word: 0,
                            shift: flags - 1,
                        };
                    }
                    place(1)
                })
            })
            .collect();
        let words = used.len();
        let columns: Vec<_> = (columns.into_iter().zip(at).zip(nulls))
            .map(|(((data_type, _, repr), at), null)| Column {
                data_type,
                repr,
                at,
                null,
            })
            .collect();
        (words <= MAX_WORDS).then(|| Self {
            texts: (columns.iter().filter(|c| c.repr == Repr::Text))
                .map(|c| c.at.word)
                .collect(),
            columns,
            words,
            null_group,
        })
    }

    pub(super) fn words(&self) -> usize {
        self.words
    }

    pub(super) fn texts(&self) -> usize {
        self.texts.len()
    }

    /// The keys of one batch.
    pub(super) fn encode<const N: usize>(
        &self,
        arrays: &[ArrayRef],
        keys: &mut Keys<N>,
    ) -> Result<()> {
        let rows = arrays[0].len();
        keys.rows.clear();
        keys.texts.clear();
        keys.nulls = None;
        keys.hashes.clear();
        keys.hashes.resize(rows, 0);
        create_hashes(
            arrays,
            REPARTITION_RANDOM_STATE.random_state(),
            &mut keys.hashes,
        )?;
        if let ([column], [array]) = (&self.columns[..], arrays)
            && column.repr == Repr::Bits(64)
            && (self.null_group || array.null_count() == 0)
        {
            let key = |&v: &u64| {
                let mut key = [0; N];
                key[0] = v;
                key
            };
            keys.rows.extend(values::<u64>(array).iter().map(key));
            keys.nulls = array.logical_nulls().filter(|n| n.null_count() > 0);
            return Ok(());
        }
        keys.rows.resize(rows, [0; N]);
        if self.has_text::<N>() {
            for (row, hash) in keys.rows.iter_mut().zip(&keys.hashes) {
                row[0] = hash >> FLAGS << FLAGS;
            }
        }
        for (array, column) in arrays.iter().zip(&self.columns) {
            let nulls = array.logical_nulls().filter(|n| n.null_count() > 0);
            let nulls = nulls.as_ref();
            let rows = &mut keys.rows;
            match column.repr {
                Repr::Bits(8) => put(rows, column.at, &values::<u8>(array), nulls),
                Repr::Bits(16) => put(rows, column.at, &values::<u16>(array), nulls),
                Repr::Bits(32) => put(rows, column.at, &values::<u32>(array), nulls),
                Repr::Bits(_) => put(rows, column.at, &values::<u64>(array), nulls),
                Repr::Boolean => {
                    let values: Vec<u8> =
                        array.as_boolean().values().iter().map(u8::from).collect();
                    put(rows, column.at, &values, nulls);
                }
                Repr::Wide => put_wide(rows, column.at, &values::<u128>(array), nulls),
                Repr::Text => {
                    let text = match array.data_type() {
                        DataType::Utf8View => array.as_string_view().clone(),
                        _ => cast(array, &DataType::Utf8View)?.as_string_view().clone(),
                    };
                    put_wide(rows, column.at, text.views(), nulls);
                    keys.texts.push(text);
                }
            }
            match (nulls, column.null) {
                (Some(nulls), Some(flag)) => {
                    for (row, valid) in rows.iter_mut().zip(nulls) {
                        row[flag.word] |= u64::from(!valid) << flag.shift;
                    }
                }
                (Some(nulls), None) if self.null_group => keys.nulls = Some(nulls.clone()),
                _ => (),
            }
        }
        Ok(())
    }

    /// Whether keys of `N` words have a string. Its hash and view take three.
    #[inline]
    pub(super) fn has_text<const N: usize>(&self) -> bool {
        N >= 3 && !self.texts.is_empty()
    }

    /// A hash whose high bits are good. Without strings, keys of one word have
    /// the same hash only if they are equal.
    #[inline]
    pub(super) fn hash<const N: usize>(&self, key: &[u64; N]) -> u64 {
        if self.has_text::<N>() {
            return key[0];
        }
        key.iter().fold(0, |hash: u64, word| {
            (hash.rotate_left(32) ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        })
    }

    /// Whether row `i` of a batch has the key `key` of `arena`.
    #[inline]
    pub(super) fn found<const N: usize>(
        &self,
        keys: &Keys<N>,
        i: usize,
        key: &[u64; N],
        arena: &Arena,
    ) -> bool {
        self.same(&keys.rows[i], key, |text, head, tail, other| {
            bytes(keys.texts[text].data_buffers(), head, tail) == bytes(&arena.chunks, head, other)
        })
    }

    /// Whether two keys over the same buffers are equal.
    #[inline]
    pub(super) fn equal<const N: usize, B: Deref<Target = [u8]>>(
        &self,
        a: &[u64; N],
        b: &[u64; N],
        buffers: &[B],
    ) -> bool {
        self.same(a, b, |_, head, tail, other| {
            tail == other || bytes(buffers, head, tail) == bytes(buffers, head, other)
        })
    }

    /// `text` compares long strings of the same length: which string column,
    /// the first word of both views, and the second of each.
    #[inline]
    fn same<const N: usize>(
        &self,
        a: &[u64; N],
        b: &[u64; N],
        text: impl Fn(usize, u64, u64, u64) -> bool,
    ) -> bool {
        if !self.has_text::<N>() {
            return a == b;
        }
        if a[0] != b[0] {
            return false;
        }
        // The second words of long strings say where, not what.
        let mut places = 0u32;
        for &word in &self.texts {
            places |= u32::from(long(a[word])) << (word + 1);
        }
        (0..N).all(|i| a[i] == b[i] || places >> i & 1 == 1)
            && (self.texts.iter().enumerate())
                .all(|(i, &w)| !long(a[w]) || text(i, a[w], a[w + 1], b[w + 1]))
    }

    /// Row `i` of a batch as a key whose long strings are in `arena`.
    pub(super) fn keep<const N: usize>(
        &self,
        keys: &Keys<N>,
        i: usize,
        arena: &mut Arena,
    ) -> [u64; N] {
        let mut key = keys.rows[i];
        for (text, &w) in self.texts.iter().enumerate() {
            if long(key[w]) {
                let buffers = keys.texts[text].data_buffers();
                key[w + 1] = arena.add(bytes(buffers, key[w], key[w + 1]));
            }
        }
        key
    }

    /// Move the long strings of `key` from one arena to another.
    pub(super) fn relocate<const N: usize>(
        &self,
        key: &mut [u64; N],
        from: &Arena,
        to: &mut Arena,
    ) {
        for &w in &self.texts {
            if long(key[w]) {
                key[w + 1] = to.add(bytes(&from.chunks, key[w], key[w + 1]));
            }
        }
    }

    /// `key` once its arena's chunks come after `base` others.
    #[inline]
    pub(super) fn rebase<const N: usize>(&self, key: &[u64; N], base: u32) -> [u64; N] {
        let mut key = *key;
        if self.has_text::<N>() {
            for &w in &self.texts {
                if long(key[w]) {
                    key[w + 1] += u64::from(base);
                }
            }
        }
        key
    }

    /// The key columns of `keys`, whose long strings are in `buffers`. The
    /// key at `null` is the NULL group's.
    pub(super) fn decode<const N: usize>(
        &self,
        keys: Vec<[u64; N]>,
        null: Option<u32>,
        buffers: &Arc<[Buffer]>,
    ) -> Result<Vec<ArrayRef>> {
        let rows = keys.len();
        let bits = |f: &dyn Fn(usize) -> bool| {
            Some(NullBuffer::new(BooleanBuffer::collect_bool(rows, f)))
                .filter(|n| n.null_count() > 0)
        };
        let array = |data_type: &DataType, values, nulls| {
            let data = ArrayData::builder(data_type.clone())
                .len(rows)
                .add_buffer(values)
                .nulls(nulls);
            Ok(make_array(data.build()?))
        };
        if N == 1
            && let [column] = &self.columns[..]
            && column.repr == Repr::Bits(64)
        {
            // The words are the values: no copy.
            let nulls = null.and_then(|null| bits(&|i| i != null as usize));
            let values = Buffer::from_vec(keys.into_flattened());
            return Ok(vec![array(&column.data_type, values, nulls)?]);
        }
        self.columns
            .iter()
            .map(|column| {
                let Bit { word, shift } = column.at;
                let nulls = match (column.null, null) {
                    (Some(flag), _) => bits(&|i| keys[i][flag.word] >> flag.shift & 1 == 0),
                    (None, Some(null)) => bits(&|i| i != null as usize),
                    (None, None) => None,
                };
                let narrow = keys.iter().map(|k| k[word] >> shift);
                let wide = keys
                    .iter()
                    .map(|k| u128::from(k[word + 1]) << 64 | u128::from(k[word]));
                let values = match column.repr {
                    Repr::Boolean => {
                        let values =
                            BooleanBuffer::collect_bool(rows, |i| keys[i][word] >> shift & 1 == 1);
                        return Ok(Arc::new(BooleanArray::new(values, nulls)) as ArrayRef);
                    }
                    Repr::Text => {
                        let views: Vec<u128> = wide.collect();
                        let buffers = match views.iter().any(|&v| long(v as u64)) {
                            true => buffers.clone(),
                            false => Arc::from([]),
                        };
                        // SAFETY: every view is of a valid string array's
                        // value, unchanged when it is short. The bytes of a
                        // long one were copied whole to where it points now.
                        let text =
                            unsafe { StringViewArray::new_unchecked(views.into(), buffers, nulls) };
                        return Ok(match column.data_type {
                            DataType::Utf8View => Arc::new(text),
                            _ => cast(&text, &column.data_type)?,
                        });
                    }
                    Repr::Bits(8) => Buffer::from_vec(narrow.map(|v| v as u8).collect()),
                    Repr::Bits(16) => Buffer::from_vec(narrow.map(|v| v as u16).collect()),
                    Repr::Bits(32) => Buffer::from_vec(narrow.map(|v| v as u32).collect()),
                    Repr::Bits(_) => Buffer::from_vec(narrow.collect::<Vec<u64>>()),
                    // Arrow aligns 128-bit integers like i128.
                    Repr::Wide => Buffer::from_vec(wide.map(|v| v as i128).collect()),
                };
                array(&column.data_type, values, nulls)
            })
            .collect()
    }
}

/// The values of a primitive array as unsigned integers of their width.
fn values<T: ArrowNativeType>(array: &ArrayRef) -> ScalarBuffer<T> {
    let data = array.to_data();
    ScalarBuffer::new(data.buffers()[0].clone(), data.offset(), data.len())
}

fn put<const N: usize, T: Copy + Into<u64>>(
    rows: &mut [[u64; N]],
    Bit { word, shift }: Bit,
    values: &[T],
    nulls: Option<&NullBuffer>,
) {
    let rows = rows.iter_mut().zip(values);
    match nulls {
        None => rows.for_each(|(row, &v)| row[word] |= v.into() << shift),
        Some(nulls) => {
            for ((row, &v), valid) in rows.zip(nulls) {
                row[word] |= (v.into() * u64::from(valid)) << shift;
            }
        }
    }
}

fn put_wide<const N: usize>(
    rows: &mut [[u64; N]],
    at: Bit,
    values: &[u128],
    nulls: Option<&NullBuffer>,
) {
    let word = at.word;
    for (i, (row, &v)) in rows.iter_mut().zip(values).enumerate() {
        if nulls.is_none_or(|n| n.is_valid(i)) {
            row[word] = v as u64;
            row[word + 1] = (v >> 64) as u64;
        }
    }
}
