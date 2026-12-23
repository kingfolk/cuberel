//! The few groups of a fused aggregate: every key column's values get small
//! codes, and the codes of a row find its group in a table.
use super::kernel::BLOCK;
use ::datafusion::common::{Result, exec_err};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, GenericStringArray, LargeStringArray,
    OffsetSizeTrait, StringArray, StringViewArray,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Int8Type, Int16Type, Int32Type, Int64Type},
};
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;
use std::collections::HashMap;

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
    /// Bits of each column's codes in `packed`.
    bits: Vec<u32>,
    /// The group of each packed code, while they fit [`DIRECT_BITS`].
    direct: Vec<u16>,
    /// All of them otherwise.
    map: HashMap<u64, u16>,
    /// The codes of each group.
    groups: Vec<Vec<u16>>,
}

/// Key columns whose codes, of 12 bits each, fit a word.
pub(super) const MAX_KEYS: usize = 5;

impl Groups {
    pub(super) fn new(keys: usize) -> Self {
        Self {
            coders: (0..keys).map(|_| Coder::new()).collect(),
            codes: Box::new([0; BLOCK]),
            packed: Box::new([0; BLOCK]),
            bits: vec![2; keys],
            direct: vec![NONE; 1 << (2 * keys)],
            map: HashMap::new(),
            groups: vec![],
        }
    }

    /// Groups seen, and so the largest number of one.
    pub(super) fn len(&self) -> usize {
        self.groups.len()
    }

    pub(super) fn reset(&mut self) {
        *self = Self::new(self.coders.len());
    }

    /// The group of each of `rows` of a block's key `columns`; false when
    /// there are too many, which [`Self::reset`] helps.
    pub(super) fn assign(
        &mut self,
        columns: &[ArrayRef],
        rows: Rows,
        out: &mut [u16; BLOCK],
    ) -> Result<bool> {
        let n = rows.len();
        // Codes before `encode` gives out more keep their bits, so the first
        // column to outgrow its own starts the block again.
        'again: loop {
            self.packed[..n].fill(0);
            for (c, column) in columns.iter().enumerate() {
                let coder = &mut self.coders[c];
                if !coder.encode(column.as_ref(), rows, &mut self.codes)? {
                    return Ok(false);
                }
                if coder.values.len() > 1 << self.bits[c] {
                    self.widen();
                    continue 'again;
                }
                let bits = self.bits[c];
                for (packed, &code) in self.packed.iter_mut().zip(self.codes.iter()).take(n) {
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
            let codes = coder.values.len().max(1) as u32;
            *bits = (*bits).max(u32::BITS - (codes - 1).leading_zeros());
        }
        let bits: u32 = self.bits.iter().sum();
        self.direct = if bits <= DIRECT_BITS {
            vec![NONE; 1 << bits]
        } else {
            vec![]
        };
        self.map.clear();
        for (i, codes) in std::mem::take(&mut self.groups).into_iter().enumerate() {
            let packed = (codes.iter().zip(&self.bits))
                .fold(0, |packed, (&code, &bits)| packed << bits | u64::from(code));
            self.put(packed, i as u16 + 1);
            self.groups.push(codes);
        }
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
            DataType::Utf8 => std::sync::Arc::new(texts.collect::<StringArray>()),
            DataType::LargeUtf8 => std::sync::Arc::new(texts.collect::<LargeStringArray>()),
            DataType::Utf8View => std::sync::Arc::new(texts.collect::<StringViewArray>()),
            DataType::Boolean => {
                std::sync::Arc::new(words.map(|w| w.map(|w| w != 0)).collect::<BooleanArray>())
            }
            DataType::Decimal128(..) => std::sync::Arc::new(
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

    /// Every row's keys can be read back from its group, and equal keys share
    /// one.
    fn check(columns: Vec<ArrayRef>, rows: Rows) -> Groups {
        let mut groups = Groups::new(columns.len());
        let mut out = [0; BLOCK];
        assert!(groups.assign(&columns, rows, &mut out).unwrap());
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
        assert!(groups.assign(&columns, rows, &mut again).unwrap());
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
                .assign(&[a.clone(), c.clone()], Rows::All(n), &mut out)
                .unwrap()
        );
        let d: ArrayRef = Arc::new(
            (0..n)
                .map(|i| Some(1 << 40 | i as i64))
                .collect::<Int64Array>(),
        );
        assert!(
            !groups
                .assign(&[a.clone(), d.clone()], Rows::All(n), &mut out)
                .unwrap()
        );
        groups.reset();
        assert!(groups.assign(&[a, d], Rows::All(n), &mut out).unwrap());
        assert_eq!(groups.len(), n);
    }
}
