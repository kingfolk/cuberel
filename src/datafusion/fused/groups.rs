//! The few groups of a fused aggregate: every key column's values get small
//! codes, and the codes of a row find its group in a table.
use super::kernel::BLOCK;
use ::datafusion::common::{Result, exec_err};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, GenericStringArray,
    LargeStringArray, OffsetSizeTrait, StringArray, StringViewArray,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type},
};
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;
use std::{collections::HashMap, sync::Arc};

/// Most groups held at once, and most codes of one key column. A block has at
/// most [`BLOCK`] rows, so it always fits an empty table.
pub(super) const MAX_GROUPS: usize = 4096;
const _: () = assert!(BLOCK < MAX_GROUPS);

/// No code or group yet.
const NONE: u16 = u16::MAX;
/// Strings up to here are their own key: the layout of a string view.
const INLINE: usize = 12;
/// Slots of the direct table from codes to groups, as a power of two.
const DIRECT_BITS: u32 = 14;

pub(super) fn supported(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::Date32
            | DataType::Decimal128(..)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
    )
}

/// The rows of a block: its first `n`, or those listed.
#[derive(Clone, Copy)]
pub(super) enum Rows<'a> {
    All(usize),
    Some(&'a [u32]),
}

impl Rows<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Some(rows) => rows.len(),
        }
    }
}

/// A part of the key of a block's rows.
pub(super) enum Part<'a> {
    /// The values of a column.
    Values(ArrayRef),
    /// The number of each of the rows asked for, small ones that tell the
    /// part's values apart.
    Numbers(&'a [u16; BLOCK]),
}

impl Part<'_> {
    fn values(&self) -> Option<&ArrayRef> {
        match self {
            Self::Values(values) => Some(values),
            Self::Numbers(_) => None,
        }
    }
}

/// The bits that hold every number below `numbers`.
pub(super) fn bits_for(numbers: usize) -> u32 {
    usize::BITS - numbers.saturating_sub(1).leading_zeros()
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Value {
    Null,
    Word(i128),
    Text(Box<str>),
}

#[derive(Clone, Copy)]
struct Slot {
    key: u128,
    code: u16,
}

const EMPTY: Slot = Slot { key: 0, code: NONE };

/// Codes of the values of one key column, in the order they were first seen.
struct Coder {
    /// Open addressing, never more than a quarter full.
    slots: Vec<Slot>,
    /// Strings that are not their own key.
    long: HashMap<Box<str>, u16>,
    null: u16,
    values: Vec<Value>,
    /// The strings of a column stored as codes, and the code here of each.
    stored: Option<(ArrayRef, [u16; 256])>,
}

#[inline(always)]
fn slot(key: u128, slots: usize) -> usize {
    let folded = (key as u64) ^ ((key >> 64) as u64).rotate_left(29);
    (folded.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & (slots - 1)
}

/// The key of a string of at most [`INLINE`] bytes: its string view.
fn inline(text: &[u8]) -> u128 {
    let mut view = [0; 16];
    view[..4].copy_from_slice(&(text.len() as u32).to_le_bytes());
    view[4..4 + text.len()].copy_from_slice(text);
    u128::from_le_bytes(view)
}

fn inlined(view: u128) -> Box<str> {
    let bytes = view.to_le_bytes();
    let text = &bytes[4..4 + (view as u32 as usize).min(INLINE)];
    String::from_utf8_lossy(text).into()
}

impl Coder {
    fn new() -> Self {
        Self {
            slots: vec![EMPTY; 64],
            long: HashMap::new(),
            null: NONE,
            values: vec![],
            stored: None,
        }
    }

    /// A code for `value`; `None` when there are too many.
    fn push(&mut self, value: Value) -> Option<u16> {
        if self.values.len() == MAX_GROUPS {
            return None;
        }
        self.values.push(value);
        Some(self.values.len() as u16 - 1)
    }

    /// The code of a `key` its slots do not hold.
    #[cold]
    fn insert(&mut self, key: u128, value: Value) -> Option<u16> {
        let code = self.push(value)?;
        if self.values.len() * 4 > self.slots.len() {
            let old = std::mem::take(&mut self.slots);
            self.slots = vec![EMPTY; old.len() * 4];
            for slot in old.into_iter().filter(|s| s.code != NONE) {
                self.place(slot);
            }
        }
        self.place(Slot { key, code });
        Some(code)
    }

    fn place(&mut self, new: Slot) {
        let mut at = slot(new.key, self.slots.len());
        while self.slots[at].code != NONE {
            at = (at + 1) & (self.slots.len() - 1);
        }
        self.slots[at] = new;
    }

    #[inline(always)]
    fn find(&self, key: u128) -> Option<u16> {
        let mut at = slot(key, self.slots.len());
        loop {
            let slot = self.slots[at];
            if slot.key == key && slot.code != NONE {
                return Some(slot.code);
            }
            if slot.code == NONE {
                return None;
            }
            at = (at + 1) & (self.slots.len() - 1);
        }
    }

    fn null(&mut self) -> Option<u16> {
        if self.null == NONE {
            self.null = self.push(Value::Null)?;
        }
        Some(self.null)
    }

    fn text(&mut self, text: &str) -> Option<u16> {
        if text.len() <= INLINE {
            let key = inline(text.as_bytes());
            return match self.find(key) {
                Some(code) => Some(code),
                None => self.insert(key, Value::Text(text.into())),
            };
        }
        if let Some(&code) = self.long.get(text) {
            return Some(code);
        }
        let code = self.push(Value::Text(text.into()))?;
        self.long.insert(text.into(), code);
        Some(code)
    }

    /// Codes of `rows`, whose `i`th row has `code(self, i)`; `None` when
    /// there are too many.
    #[inline(always)]
    fn each(
        &mut self,
        rows: Rows,
        nulls: Option<&NullBuffer>,
        out: &mut [u16; BLOCK],
        code: impl Fn(&mut Self, usize) -> Option<u16>,
    ) -> Option<()> {
        if let Some(nulls) = nulls {
            for (j, out) in out.iter_mut().enumerate().take(rows.len()) {
                let i = match rows {
                    Rows::All(_) => j,
                    Rows::Some(rows) => rows[j] as usize,
                };
                *out = if nulls.is_null(i) {
                    self.null()?
                } else {
                    code(self, i)?
                };
            }
            return Some(());
        }
        match rows {
            Rows::All(n) => {
                for (i, out) in out.iter_mut().enumerate().take(n) {
                    *out = code(self, i)?;
                }
            }
            Rows::Some(rows) => {
                for (out, &i) in out.iter_mut().zip(rows) {
                    *out = code(self, i as usize)?;
                }
            }
        }
        Some(())
    }

    fn words(
        &mut self,
        rows: Rows,
        nulls: Option<&NullBuffer>,
        out: &mut [u16; BLOCK],
        word: impl Fn(usize) -> i128,
    ) -> Option<()> {
        self.each(rows, nulls, out, |coder, i| {
            let word = word(i);
            match coder.find(word as u128) {
                Some(code) => Some(code),
                None => coder.insert(word as u128, Value::Word(word)),
            }
        })
    }

    fn texts<O: OffsetSizeTrait>(
        &mut self,
        array: &GenericStringArray<O>,
        rows: Rows,
        out: &mut [u16; BLOCK],
    ) -> Option<()> {
        self.each(rows, valid(array), out, |coder, i| {
            coder.text(array.value(i))
        })
    }

    /// Codes of strings that are stored as codes of other strings.
    fn recode(
        &mut self,
        array: &DictionaryArray<UInt8Type>,
        rows: Rows,
        out: &mut [u16; BLOCK],
    ) -> Option<()> {
        let texts = array.values().as_string_view();
        let mut stored = match self.stored.take() {
            Some(stored) if Arc::ptr_eq(&stored.0, array.values()) => stored.1,
            _ => [NONE; 256],
        };
        let codes = array.keys().values();
        // Those of the rows seen before, in one go.
        let mut new = array.keys().null_count() > 0;
        if !new {
            let mut code = |out: &mut u16, stored_as: u8| {
                *out = stored[usize::from(stored_as)];
                new |= *out == NONE;
            };
            match rows {
                Rows::All(n) => {
                    (out.iter_mut().zip(&codes[..n])).for_each(|(out, &c)| code(out, c));
                }
                Rows::Some(rows) => {
                    (out.iter_mut().zip(rows)).for_each(|(out, &r)| code(out, codes[r as usize]));
                }
            }
        }
        let mut done = Some(());
        if new {
            let codes_of = std::cell::RefCell::new(stored);
            done = self.each(rows, valid(array.keys()), out, |coder, i| {
                let at = usize::from(codes[i]);
                let mut codes_of = codes_of.borrow_mut();
                if codes_of[at] == NONE {
                    codes_of[at] = coder.text(texts.value(at))?;
                }
                Some(codes_of[at])
            });
            stored = codes_of.into_inner();
        }
        self.stored = Some((array.values().clone(), stored));
        done
    }

    /// Codes of `rows` of `array`, a block; false when there are too many.
    fn encode(&mut self, array: &dyn Array, rows: Rows, out: &mut [u16; BLOCK]) -> Result<bool> {
        let nulls = valid(array);
        macro_rules! words {
            ($t:ty) => {{
                let values = array.as_primitive::<$t>().values();
                self.words(rows, nulls, out, |i| i128::from(values[i]))
            }};
        }
        let done = match array.data_type() {
            DataType::Int8 => words!(Int8Type),
            DataType::Int16 => words!(Int16Type),
            DataType::Int32 => words!(Int32Type),
            DataType::Int64 => words!(Int64Type),
            DataType::Date32 => words!(Date32Type),
            DataType::Decimal128(..) => words!(Decimal128Type),
            DataType::Boolean => {
                let values = array.as_boolean().values();
                self.words(rows, nulls, out, |i| i128::from(values.value(i)))
            }
            DataType::Utf8 => self.texts(array.as_string::<i32>(), rows, out),
            DataType::LargeUtf8 => self.texts(array.as_string::<i64>(), rows, out),
            DataType::Utf8View => {
                let array = array.as_string_view();
                let views = array.views();
                self.each(rows, nulls, out, |coder, i| {
                    let view = views[i];
                    if view as u32 as usize > INLINE {
                        return coder.text(array.value(i));
                    }
                    match coder.find(view) {
                        Some(code) => Some(code),
                        None => coder.insert(view, Value::Text(inlined(view))),
                    }
                })
            }
            DataType::Dictionary(..) if array.as_dictionary_opt::<UInt8Type>().is_some() => {
                self.recode(array.as_dictionary(), rows, out)
            }
            other => return exec_err!("unexpected fused aggregate key {other}"),
        };
        Ok(done.is_some())
    }
}

/// The validity of an array that has NULLs.
fn valid(array: &dyn Array) -> Option<&NullBuffer> {
    array.nulls().filter(|n| n.null_count() > 0)
}

/// The groups seen so far, numbered from 1: 0 is for rows without a group.
pub(super) struct Groups {
    coders: Vec<Coder>,
    codes: Box<[u16; BLOCK]>,
    /// Every row's codes side by side.
    packed: Box<[u64; BLOCK]>,
    /// Bits of each column's codes in `packed`, and what they were at first.
    bits: Vec<u32>,
    least: Vec<u32>,
    /// The group of each packed code, while they fit [`DIRECT_BITS`].
    direct: Vec<u16>,
    /// All of them otherwise.
    map: HashMap<u64, u16>,
    /// The codes of each group.
    groups: Vec<Vec<u16>>,
    /// For keys that are all stored as codes, a way around all of the above.
    stored: Stored,
}

/// The groups of the stored codes of one or two columns.
#[derive(Default)]
struct Stored {
    /// What the codes stand for.
    values: Vec<ArrayRef>,
    /// The codes the last column may have.
    last: usize,
    /// The group of each pair, its length a power of two.
    groups: Vec<u16>,
}

impl Stored {
    /// Find the groups of the pairs of `columns`; the ones known are kept as
    /// long as the codes stand for the same.
    fn of<'a>(&mut self, columns: &'a [Part]) -> Option<[&'a [u8]; 2]> {
        let [first, rest @ ..] = columns else {
            return None;
        };
        let second = match rest {
            [] => None,
            [second] => Some(second),
            _ => return None,
        };
        let codes = |column: &'a Part| {
            let codes = column.values()?.as_dictionary_opt::<UInt8Type>()?;
            (codes.null_count() == 0).then_some(codes)
        };
        let first = codes(first)?;
        let second = match second {
            Some(second) => Some(codes(second)?),
            None => None,
        };
        let values = [Some(first), second].into_iter().flatten();
        let same = self.values.len() == columns.len()
            && (values.clone().zip(&self.values)).all(|(new, old)| Arc::ptr_eq(new.values(), old));
        if !same {
            let last = second.map_or(1, |second| second.values().len().max(1));
            let pairs = first.values().len() * last;
            if pairs > MAX_GROUPS {
                return None;
            }
            self.last = last;
            self.groups.clear();
            self.groups.resize(pairs.next_power_of_two(), NONE);
            self.values = values.map(|v| v.values().clone()).collect();
        }
        let words = |codes: &'a DictionaryArray<UInt8Type>| &codes.keys().values()[..];
        Some([words(first), second.map_or(&[], words)])
    }

    /// Give the pairs of `rows` their groups; false when one has none yet.
    fn find(&self, [first, second]: [&[u8]; 2], rows: Rows, out: &mut [u16; BLOCK]) -> bool {
        let mask = self.groups.len() - 1;
        let mut new = false;
        let mut group = |out: &mut u16, pair: usize| {
            *out = self.groups[pair & mask];
            new |= *out == NONE;
        };
        match rows {
            Rows::All(n) if second.is_empty() => {
                (out.iter_mut().zip(&first[..n])).for_each(|(out, &a)| group(out, a.into()));
            }
            Rows::All(n) => {
                for ((out, &a), &b) in out.iter_mut().zip(&first[..n]).zip(&second[..n]) {
                    group(out, usize::from(a) * self.last + usize::from(b));
                }
            }
            Rows::Some(_) => {
                let pairs = self.pairs([first, second], rows);
                (out.iter_mut().zip(pairs)).for_each(|(out, pair)| group(out, pair));
            }
        }
        !new
    }

    fn pairs(&self, [first, second]: [&[u8]; 2], rows: Rows) -> impl Iterator<Item = usize> {
        (0..rows.len()).map(move |j| {
            let row = match rows {
                Rows::All(_) => j,
                Rows::Some(rows) => rows[j] as usize,
            };
            let second = second.get(row).copied().unwrap_or(0);
            usize::from(first[row]) * self.last + usize::from(second)
        })
    }

    fn learn(&mut self, codes: [&[u8]; 2], rows: Rows, groups: &[u16; BLOCK]) {
        let pairs: Vec<usize> = self.pairs(codes, rows).collect();
        for (pair, &group) in pairs.into_iter().zip(groups) {
            self.groups[pair] = group;
        }
    }
}

/// The table of the groups by codes of these bits, while they fit
/// [`DIRECT_BITS`].
fn direct(bits: &[u32]) -> Vec<u16> {
    match bits.iter().sum::<u32>() {
        bits if bits <= DIRECT_BITS => vec![NONE; 1 << bits],
        _ => vec![],
    }
}

/// Key columns whose codes, of 12 bits each, fit a word.
pub(super) const MAX_KEYS: usize = 5;

impl Groups {
    pub(super) fn new(keys: usize) -> Self {
        Self::with_bits(vec![2; keys])
    }

    /// Of parts that take at least `bits` each: all that [`Part::Numbers`]
    /// have. `None` when they do not fit a word next to the most codes the
    /// others may need.
    pub(super) fn with_parts(bits: &[Option<u32>]) -> Option<Self> {
        let most = |bits: &Option<u32>| bits.unwrap_or(bits_for(MAX_GROUPS));
        let fits = bits.iter().map(most).sum::<u32>() <= u64::BITS;
        fits.then(|| Self::with_bits(bits.iter().map(|b| b.unwrap_or(2)).collect()))
    }

    fn with_bits(bits: Vec<u32>) -> Self {
        Self {
            coders: bits.iter().map(|_| Coder::new()).collect(),
            codes: Box::new([0; BLOCK]),
            packed: Box::new([0; BLOCK]),
            direct: direct(&bits),
            least: bits.clone(),
            bits,
            map: HashMap::new(),
            groups: vec![],
            stored: Stored::default(),
        }
    }

    /// Groups seen, and so the largest number of one.
    pub(super) fn len(&self) -> usize {
        self.groups.len()
    }

    pub(super) fn reset(&mut self) {
        *self = Self::with_bits(std::mem::take(&mut self.least));
    }

    /// The group of each of `rows` of a block's key `columns`; false when
    /// there are too many, which [`Self::reset`] helps.
    pub(super) fn assign(
        &mut self,
        columns: &[Part],
        rows: Rows,
        out: &mut [u16; BLOCK],
    ) -> Result<bool> {
        let Some(codes) = self.stored.of(columns) else {
            return self.look_up(columns, rows, out);
        };
        if self.stored.find(codes, rows, out) {
            return Ok(true);
        }
        let done = self.look_up(columns, rows, out)?;
        if done {
            self.stored.learn(codes, rows, out);
        }
        Ok(done)
    }

    fn look_up(&mut self, columns: &[Part], rows: Rows, out: &mut [u16; BLOCK]) -> Result<bool> {
        let n = rows.len();
        // Codes before `encode` gives out more keep their bits, so the first
        // column to outgrow its own starts the block again.
        'again: loop {
            self.packed[..n].fill(0);
            for (c, column) in columns.iter().enumerate() {
                let codes = match column {
                    Part::Numbers(numbers) => *numbers,
                    Part::Values(values) => {
                        let coder = &mut self.coders[c];
                        if !coder.encode(values.as_ref(), rows, &mut self.codes)? {
                            return Ok(false);
                        }
                        if coder.values.len() > 1 << self.bits[c] {
                            self.widen();
                            continue 'again;
                        }
                        &*self.codes
                    }
                };
                let bits = self.bits[c];
                for (packed, &code) in self.packed.iter_mut().zip(codes).take(n) {
                    *packed = *packed << bits | u64::from(code);
                }
            }
            break;
        }
        if self.direct.is_empty() {
            for (i, out) in out.iter_mut().enumerate().take(n) {
                let packed = self.packed[i];
                *out = match self.map.get(&packed) {
                    Some(&group) => group,
                    None => match self.push(packed) {
                        Some(group) => group,
                        None => return Ok(false),
                    },
                };
            }
            return Ok(true);
        }
        for (i, out) in out.iter_mut().enumerate().take(n) {
            let packed = self.packed[i];
            let mut group = self.direct[packed as usize];
            if group == NONE {
                let Some(new) = self.push(packed) else {
                    return Ok(false);
                };
                group = new;
            }
            *out = group;
        }
        Ok(true)
    }

    #[cold]
    fn push(&mut self, packed: u64) -> Option<u16> {
        if self.groups.len() == MAX_GROUPS {
            return None;
        }
        let mut rest = packed;
        let mut codes: Vec<u16> = (self.bits.iter().rev())
            .map(|&bits| {
                let code = rest & ((1 << bits) - 1);
                rest >>= bits;
                code as u16
            })
            .collect();
        codes.reverse();
        self.groups.push(codes);
        let group = self.groups.len() as u16;
        self.put(packed, group);
        Some(group)
    }

    fn put(&mut self, packed: u64, group: u16) {
        if self.direct.is_empty() {
            self.map.insert(packed, group);
        } else {
            self.direct[packed as usize] = group;
        }
    }

    /// Give every column the bits its codes need, and find the groups by
    /// their new packed codes.
    #[cold]
    fn widen(&mut self) {
        for (bits, coder) in self.bits.iter_mut().zip(&self.coders) {
            *bits = (*bits).max(bits_for(coder.values.len()));
        }
        self.direct = direct(&self.bits);
        self.map.clear();
        for (i, codes) in std::mem::take(&mut self.groups).into_iter().enumerate() {
            let packed = (codes.iter().zip(&self.bits))
                .fold(0, |packed, (&code, &bits)| packed << bits | u64::from(code));
            self.put(packed, i as u16 + 1);
            self.groups.push(codes);
        }
    }

    /// The numbers part `c` of `groups` was given.
    pub(super) fn numbers(&self, c: usize, groups: &[usize]) -> Vec<usize> {
        let number = |&g: &usize| self.groups[g - 1][c].into();
        groups.iter().map(number).collect()
    }

    /// Key column `c` of `groups`, as `data_type`.
    pub(super) fn array(
        &self,
        c: usize,
        data_type: &DataType,
        groups: &[usize],
    ) -> Result<ArrayRef> {
        let values = groups
            .iter()
            .map(|&g| &self.coders[c].values[usize::from(self.groups[g - 1][c])]);
        let words = values.clone().map(|v| match v {
            Value::Word(word) => Some(*word),
            _ => None,
        });
        let texts = values.map(|v| match v {
            Value::Text(text) => Some(&**text),
            _ => None,
        });
        Ok(match data_type {
            DataType::Utf8 => Arc::new(texts.collect::<StringArray>()),
            DataType::LargeUtf8 => Arc::new(texts.collect::<LargeStringArray>()),
            DataType::Utf8View => Arc::new(texts.collect::<StringViewArray>()),
            DataType::Boolean => {
                Arc::new(words.map(|w| w.map(|w| w != 0)).collect::<BooleanArray>())
            }
            DataType::Decimal128(..) => Arc::new(
                words
                    .collect::<Decimal128Array>()
                    .with_data_type(data_type.clone()),
            ),
            _ => {
                let nulls: NullBuffer = words.clone().map(|w| w.is_some()).collect();
                let words = words.map(|w| w.unwrap_or(0) as i64).collect();
                let nulls = (nulls.null_count() > 0).then_some(nulls);
                super::super::radix::array(data_type, words, nulls)?
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int16Array, Int64Array};
    use std::sync::Arc;

    fn parts(columns: &[ArrayRef]) -> Vec<Part<'static>> {
        columns.iter().cloned().map(Part::Values).collect()
    }

    #[test]
    fn numbers_are_parts_of_a_key() {
        let a: ArrayRef = Arc::new((0..9).map(|i| Some(i % 2)).collect::<Int64Array>());
        let mut b = [0; BLOCK];
        (b[0], b[3], b[4]) = (9, 700, 9);
        // Too wide for the direct table with what column values may need.
        for bits in [10, 16] {
            let mut groups = Groups::with_parts(&[None, Some(bits)]).unwrap();
            for _ in 0..2 {
                let mut out = [0; BLOCK];
                let parts = [Part::Values(a.clone()), Part::Numbers(&b)];
                let rows = [2, 3, 1, 5, 4];
                assert!(groups.assign(&parts, Rows::Some(&rows), &mut out).unwrap());
                // The first row and the last have the same key.
                assert_eq!(out[..5], [1, 2, 2, 3, 1]);
                assert_eq!(groups.numbers(1, &[3, 1, 2]), [700, 9, 0]);
                groups.reset();
            }
        }
        assert!(Groups::with_parts(&[Some(16); 4]).is_some());
        assert!(Groups::with_parts(&[Some(16), Some(16), Some(16), Some(16), Some(1)]).is_none());
    }

    /// Every row's keys can be read back from its group, and equal keys share
    /// one.
    fn check(columns: Vec<ArrayRef>, rows: Rows) -> Groups {
        let mut groups = Groups::new(columns.len());
        let mut out = [0; BLOCK];
        assert!(groups.assign(&parts(&columns), rows, &mut out).unwrap());
        let n = rows.len();
        let numbers: Vec<usize> = out[..n].iter().map(|&g| usize::from(g)).collect();
        assert!(numbers.iter().all(|&g| (1..=groups.len()).contains(&g)));
        for (c, column) in columns.iter().enumerate() {
            let read = groups.array(c, column.data_type(), &numbers).unwrap();
            assert_eq!(read.data_type(), column.data_type());
            for j in 0..n {
                let i = match rows {
                    Rows::All(_) => j,
                    Rows::Some(rows) => rows[j] as usize,
                };
                assert_eq!(read.slice(j, 1).as_ref(), column.slice(i, 1).as_ref());
            }
        }
        let mut again = [0; BLOCK];
        let seen = groups.len();
        assert!(groups.assign(&parts(&columns), rows, &mut again).unwrap());
        assert_eq!((again, groups.len()), (out, seen));
        groups
    }

    #[test]
    fn groups_keep_their_keys() {
        let n = 1500;
        let text = |i: usize| match i % 7 {
            0 => None,
            1 => Some(String::new()),
            2 => Some("A".into()),
            // Ends like the one before.
            3 => Some("A\0".into()),
            4 => Some("exactly 12 b".into()),
            5 => Some("more than twelve bytes".into()),
            _ => Some(format!("more than twelve bytes {}", i % 3)),
        };
        let texts: Vec<Option<String>> = (0..n).map(text).collect();
        let columns: Vec<ArrayRef> = vec![
            Arc::new(
                texts
                    .iter()
                    .map(Option::as_deref)
                    .collect::<StringViewArray>(),
            ),
            Arc::new(
                (0..n)
                    .map(|i| Some(i as i64 % 5 - 2))
                    .collect::<Int64Array>(),
            ),
            Arc::new(texts.iter().map(Option::as_deref).collect::<StringArray>()),
            Arc::new(
                (0..n)
                    .map(|i| (i % 4 > 0).then_some(i % 4 == 1))
                    .collect::<BooleanArray>(),
            ),
        ];
        let some: Vec<u32> = (0..n as u32).step_by(3).collect();
        for rows in [Rows::All(n), Rows::Some(&some), Rows::Some(&[])] {
            check(columns.clone(), rows);
            for column in &columns {
                check(vec![column.clone()], rows);
            }
        }
        // Strings stored as codes: with NULLs, and without them in one go.
        let codes = |from: usize, to: usize, values: usize| -> ArrayRef {
            let texts =
                (from..to).map(|i| (values == 7 || i % 7 != 0).then(|| (i % values).to_string()));
            super::super::super::narrow::narrow(
                &(Arc::new(texts.collect::<StringViewArray>()) as ArrayRef),
            )
        };
        let of = |a: &[ArrayRef]| {
            let types = a.iter().map(|a| a.data_type().clone());
            types.collect::<Vec<_>>()
        };
        for rows in [Rows::All(n), Rows::Some(&some), Rows::Some(&[])] {
            let mut groups = Groups::new(2);
            let mut numbers = HashMap::new();
            // Other codes for the same strings: the groups must stay.
            for (from, a, b) in [(0, 7, 7), (3, 7, 7), (5, 7, 5), (0, 7, 7)] {
                let columns = [codes(from, from + n, a), codes(from + 1, from + 1 + n, b)];
                assert!(
                    of(&columns)
                        .iter()
                        .all(|t| matches!(t, DataType::Dictionary(..)))
                );
                let mut out = [0; BLOCK];
                for _ in 0..2 {
                    assert!(groups.assign(&parts(&columns), rows, &mut out).unwrap());
                    for (j, &group) in out[..rows.len()].iter().enumerate() {
                        let i = match rows {
                            Rows::All(_) => j,
                            Rows::Some(rows) => rows[j] as usize,
                        };
                        let second = i + from + 1;
                        let second = (b == 7 || second % 7 != 0).then_some(second % b);
                        let key = ((i + from) % a, second);
                        assert_eq!(*numbers.entry(key).or_insert(group), group);
                    }
                }
            }
            let mut different: Vec<_> = numbers.values().collect();
            different.sort();
            different.dedup();
            assert_eq!(different.len(), numbers.len());
        }
        // 0 is a key, unlike an empty slot.
        assert_eq!(
            check(vec![Arc::new(Int64Array::from(vec![0; 9]))], Rows::All(9)).len(),
            1
        );
    }

    #[test]
    fn many_codes_leave_the_direct_table() {
        let n = BLOCK;
        let a: ArrayRef = Arc::new(
            (0..n)
                .map(|i| Some((i % 1000) as i16))
                .collect::<Int16Array>(),
        );
        let b: ArrayRef = Arc::new((0..n).map(|i| Some(i as i64 / 3)).collect::<Int64Array>());
        let mut groups = check(vec![a.clone(), b.clone()], Rows::All(n));
        assert!(groups.direct.is_empty());
        assert_eq!(groups.len(), n);
        // The next block's groups do not fit any more.
        let mut out = [0; BLOCK];
        let c: ArrayRef = Arc::new((0..n).map(|i| Some(-1 - i as i64)).collect::<Int64Array>());
        assert!(
            groups
                .assign(&parts(&[a.clone(), c.clone()]), Rows::All(n), &mut out)
                .unwrap()
        );
        let d: ArrayRef = Arc::new(
            (0..n)
                .map(|i| Some(1 << 40 | i as i64))
                .collect::<Int64Array>(),
        );
        assert!(
            !groups
                .assign(&parts(&[a.clone(), d.clone()]), Rows::All(n), &mut out)
                .unwrap()
        );
        groups.reset();
        assert!(
            groups
                .assign(&parts(&[a, d]), Rows::All(n), &mut out)
                .unwrap()
        );
        assert_eq!(groups.len(), n);
    }
}
