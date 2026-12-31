//! Snapshot dictionaries for string columns (B4). See `docs/design/sql-strings.md`.
//!
//! A string column of an immutable memory snapshot is encoded once into I32
//! codes: the distinct non-NULL values sorted by bytes get codes `0..n`, so
//! code order is DataFusion's string order, and NULL stays NULL. The device
//! only ever sees the codes. String predicates over one column are evaluated
//! by DataFusion itself on the dictionary (one row per distinct value), and
//! the matching codes become a few code ranges; grouped string keys are
//! decoded from the dictionary when the groups are output.
//!
//! # Why a cached encoding is the same input
//!
//! As for the [input cache](super::InputCache): the dictionary keeps clones
//! of the snapshot arrays it encoded, so their immutable buffers can neither
//! change nor be freed while it lives. An incoming array is recognized as a
//! slice of one of them only when its offsets (or views) buffer lies inside
//! that array's at a whole element, and its value buffers and validity are
//! the same buffers at the same position. Anything else is encoded by value
//! (binary search in the dictionary), so a lookup never guesses.
use super::{
    Unsupported,
    pool::{Charge, Evict, QueryPool, Rank},
    semi_pushdown::changes_between_reads,
};
use ::datafusion::datasource::source::DataSourceExec;
use ::datafusion::{
    common::tree_node::{Transformed, TreeNode},
    logical_expr::{ColumnarValue, Volatility},
    physical_expr::{PhysicalExpr, ScalarFunctionExpr, expressions::Column},
    physical_plan::ExecutionPlan,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int32Array, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, UInt8Array, cast::AsArray, new_null_array, types::UInt8Type,
};
use arrow_buffer::ScalarBuffer;
use arrow_schema::{DataType as ArrowType, Field, Schema};
use std::{
    cell::RefCell,
    collections::{BTreeSet, HashMap, VecDeque},
    pin::Pin,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

/// Most distinct values of one dictionary.
pub(crate) const MAX_DICTIONARY_VALUES: usize = 1 << 24;
/// Most code ranges one string predicate may become.
pub(crate) const MAX_CODE_RANGES: usize = 16;
/// Predicates whose code ranges a dictionary remembers.
const ANSWERS: usize = 16;
/// Dictionaries kept by one engine (least recently used are dropped).
const CACHE_ENTRIES: usize = 64;
/// Values [`DictionaryCache::get_repetitive`] samples.
const SAMPLE_VALUES: usize = 4096;

fn reject(code: &'static str, detail: impl Into<String>) -> Unsupported {
    Unsupported {
        code,
        detail: detail.into(),
    }
}

pub(crate) fn is_string(ty: &ArrowType) -> bool {
    matches!(
        ty,
        ArrowType::Utf8 | ArrowType::LargeUtf8 | ArrowType::Utf8View
    )
}

/// Whether an array of the type `stored` holds strings of `data_type`: as they
/// are, or as the codes of [`super::narrow`].
fn holds(stored: &ArrowType, data_type: &ArrowType) -> bool {
    match stored {
        ArrowType::Dictionary(codes, values) => {
            **codes == ArrowType::UInt8
                && **values == ArrowType::Utf8View
                && *values.as_ref() == *data_type
        }
        stored => stored == data_type,
    }
}

/// Borrowed string array of one of the accepted types.
#[derive(Clone, Copy)]
enum Strings<'a> {
    Utf8(&'a StringArray),
    Large(&'a LargeStringArray),
    View(&'a StringViewArray),
    /// Codes and what they stand for ([`super::narrow`]).
    Coded(&'a UInt8Array, &'a StringViewArray),
}
impl<'a> Strings<'a> {
    fn new(array: &'a dyn Array) -> Option<Self> {
        Some(match array.data_type() {
            ArrowType::Utf8 => Self::Utf8(array.as_string::<i32>()),
            ArrowType::LargeUtf8 => Self::Large(array.as_string::<i64>()),
            ArrowType::Utf8View => Self::View(array.as_string_view()),
            stored if holds(stored, &ArrowType::Utf8View) => {
                let array = array.as_dictionary::<UInt8Type>();
                Self::Coded(array.keys(), array.values().as_string_view())
            }
            _ => return None,
        })
    }
    fn value(self, row: usize) -> &'a [u8] {
        match self {
            Self::Utf8(a) => a.value(row).as_bytes(),
            Self::Large(a) => a.value(row).as_bytes(),
            Self::View(a) => a.value(row).as_bytes(),
            Self::Coded(codes, values) => values.value(codes.value(row).into()).as_bytes(),
        }
    }
    /// Address and element size of the per-row buffer (offsets, views or
    /// codes), at this array's first row.
    fn rows_buffer(self) -> (usize, usize) {
        fn at<T: arrow_buffer::ArrowNativeType>(b: &ScalarBuffer<T>) -> (usize, usize) {
            (b.as_ptr() as usize, std::mem::size_of::<T>())
        }
        match self {
            Self::Utf8(a) => at(a.offsets().inner()),
            Self::Large(a) => at(a.offsets().inner()),
            Self::View(a) => at(a.views()),
            Self::Coded(codes, _) => at(codes.values()),
        }
    }
    /// Addresses of the value bytes buffers, or of what codes stand for.
    fn value_buffers(self) -> Vec<usize> {
        match self {
            Self::Utf8(a) => vec![a.values().as_ptr() as usize],
            Self::Large(a) => vec![a.values().as_ptr() as usize],
            Self::View(a) => a
                .data_buffers()
                .iter()
                .map(|b| b.as_ptr() as usize)
                .collect(),
            Self::Coded(_, values) => vec![values.views().as_ptr() as usize],
        }
    }
}

/// Validity identity: buffer address and bit offset of the first row.
fn nulls_at(array: &dyn Array) -> Option<(usize, usize)> {
    array
        .nulls()
        .map(|n| (n.buffer().as_ptr() as usize, n.offset()))
}

/// Identity of one encoded snapshot array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ArrayKey {
    data_type: ArrowType,
    rows: (usize, usize),
    len: usize,
    values: Vec<usize>,
    nulls: Option<(usize, usize)>,
}
impl ArrayKey {
    fn new(array: &dyn Array) -> Option<Self> {
        let strings = Strings::new(array)?;
        Some(Self {
            data_type: array.data_type().clone(),
            rows: strings.rows_buffer(),
            len: array.len(),
            values: strings.value_buffers(),
            nulls: nulls_at(array),
        })
    }
}

struct Encoded {
    key: ArrayKey,
    codes: Int32Array,
    // Largest row-buffer end through this entry in base-address order.
    // Slices of one backing allocation may overlap or share their base.
    prefix_end: usize,
    /// Keeps the keyed buffers alive and immutable.
    _pin: ArrayRef,
}

/// Inclusive code ranges a predicate keeps, and its result for a NULL value
/// (`None` when that result is NULL).
pub(crate) type CodeRanges = (Vec<(i32, i32)>, Option<bool>);

/// One snapshot column's sorted distinct values and its encoded arrays.
pub(crate) struct Dictionary {
    data_type: ArrowType,
    /// Distinct non-NULL values in byte order: code `i` is row `i`.
    values: ArrayRef,
    encoded: Vec<Encoded>,
    misses: AtomicU64,
    /// Open-addressing hash index of `values` (code + 1, 0 empty), built on
    /// the first by-value encode: values that pass through joins and other
    /// gathers are not slices of the snapshot (G2).
    index: OnceLock<Vec<u32>>,
    /// What [`Self::evaluate`] found last, of the predicates by the only column
    /// of a batch.
    answers: Mutex<VecDeque<(Arc<dyn PhysicalExpr>, Answer)>>,
}
type Answer = Result<CodeRanges, Unsupported>;

impl std::fmt::Debug for Dictionary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dictionary")
            .field("data_type", &self.data_type)
            .field("values", &self.values.len())
            .field("arrays", &self.encoded.len())
            .finish()
    }
}

/// A value and its [`hash_bytes`], so maps hash it only once.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Hashed<'a>(u64, &'a [u8]);
impl std::hash::Hash for Hashed<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0);
    }
}
/// Of a map whose keys are hashes already.
#[derive(Default)]
pub(super) struct HashedHasher(u64);
impl std::hash::Hasher for HashedHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only a u64 is hashed");
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}
type Shard<'a> = HashMap<Hashed<'a>, i32, std::hash::BuildHasherDefault<HashedHasher>>;

/// Locks of the shared value table, so threads adding values rarely wait.
const SHARDS: usize = 64;
/// Slots of one thread's direct-mapped cache in front of the shared table:
/// a column with few distinct values almost never reaches the table.
const FRONT_SLOTS: usize = 4096;
/// Distinct values and their ids, in order of first insertion by any thread.
struct Interner<'a> {
    shards: Vec<Mutex<Shard<'a>>>,
    next: AtomicU64,
}
impl<'a> Interner<'a> {
    fn new() -> Self {
        Self {
            shards: (0..SHARDS).map(|_| Mutex::default()).collect(),
            next: AtomicU64::new(0),
        }
    }
    fn full(&self) -> bool {
        self.next.load(Ordering::Relaxed) > MAX_DICTIONARY_VALUES as u64
    }
    /// The id of `value`; only meaningful until the interner is
    /// [`full`](Self::full).
    fn id(&self, front: &mut [(&'a [u8], i32)], value: &'a [u8]) -> i32 {
        let hash = hash_bytes(value);
        let slot = &mut front[hash as usize % FRONT_SLOTS];
        if slot.1 >= 0 && slot.0 == value {
            return slot.1;
        }
        // Other bits than the map's buckets (low) and tags (high).
        let mut shard = self.shards[(hash >> 40) as usize % SHARDS]
            .lock()
            .expect("dictionary shard");
        let id = *shard
            .entry(Hashed(hash, value))
            .or_insert_with(|| self.next.fetch_add(1, Ordering::Relaxed) as i32);
        *slot = (value, id);
        id
    }
    fn values(self) -> Vec<(&'a [u8], i32)> {
        self.shards
            .into_iter()
            .flat_map(|s| s.into_inner().expect("dictionary shard"))
            .map(|(Hashed(_, value), id)| (value, id))
            .collect()
    }
}

/// One thread's caches in front of an [`Interner`], by value and, for views
/// that hold their whole value, by view.
struct Front<'a> {
    values: Vec<(&'a [u8], i32)>,
    views: Vec<(u128, i32)>,
}
impl<'a> Front<'a> {
    fn new() -> Self {
        Self {
            values: vec![(&[][..], -1); FRONT_SLOTS],
            views: vec![(0, -1); FRONT_SLOTS],
        }
    }
    /// Write the id of each value of `strings` from row `start` to `ids`, -1
    /// for NULL.
    fn intern(
        &mut self,
        interner: &Interner<'a>,
        strings: Strings<'a>,
        nulls: Option<&arrow_buffer::NullBuffer>,
        start: usize,
        ids: &mut [i32],
    ) {
        let valid = |row| nulls.is_none_or(|n| n.is_valid(row));
        if let Strings::Coded(codes, values) = strings {
            // Each value once: at most 256 of them.
            let mut known = [-1; 256];
            let codes = &codes.values()[start..start + ids.len()];
            for ((row, &code), id) in (start..).zip(codes).zip(ids) {
                *id = if valid(row) {
                    let known = &mut known[usize::from(code)];
                    if *known < 0 {
                        *known =
                            interner.id(&mut self.values, values.value(code.into()).as_bytes());
                    }
                    *known
                } else {
                    -1
                };
            }
            return;
        }
        if let Strings::View(array) = strings {
            let views = &array.views()[start..start + ids.len()];
            for ((row, view), id) in (start..).zip(views).zip(ids) {
                // The low word is the length; up to 12 bytes are inline,
                // padded with zeros, so equal views are equal values.
                let inline = *view as u32 <= 12;
                let slot = (*view as u64 ^ (view >> 64) as u64).wrapping_mul(HASH_FACTOR) >> 52;
                let seen = self.views[slot as usize % FRONT_SLOTS];
                *id = if !valid(row) {
                    -1
                } else if inline && seen.1 >= 0 && seen.0 == *view {
                    seen.1
                } else {
                    let id = interner.id(&mut self.values, strings.value(row));
                    if inline {
                        self.views[slot as usize % FRONT_SLOTS] = (*view, id);
                    }
                    id
                };
            }
            return;
        }
        for (row, id) in (start..).zip(ids) {
            *id = if valid(row) {
                interner.id(&mut self.values, strings.value(row))
            } else {
                -1
            };
        }
    }
}

impl Dictionary {
    /// Encode every array of one snapshot column, or refuse a non-string
    /// column or one with more than [`MAX_DICTIONARY_VALUES`] values.
    /// With `steps` as in [`spread`](super::scan::spread).
    async fn build(
        data_type: ArrowType,
        arrays: Vec<ArrayRef>,
        steps: bool,
    ) -> Result<Self, Unsupported> {
        if !is_string(&data_type) {
            return Err(reject("unsupported_type", "not a string column"));
        }
        let all: Vec<Strings> = arrays
            .iter()
            .map(|a| {
                holds(a.data_type(), &data_type)
                    .then(|| Strings::new(a.as_ref()))
                    .flatten()
                    .ok_or_else(|| reject("unsupported_type", "string snapshot types differ"))
            })
            .collect::<Result<_, _>>()?;
        // Every thread writes first-seen ids; they become codes once all
        // distinct values are known and sorted.
        let rows = arrays.iter().map(|a| a.len()).sum();
        let mut codes: Vec<Vec<i32>> = arrays.iter().map(|a| vec![0; a.len()]).collect();
        let interner = Interner::new();
        let mut pieces = Vec::new();
        for (i, codes) in codes.iter_mut().enumerate() {
            pieces.extend(super::scan::pieces_mut(codes).map(|(start, ids)| (i, start, ids)));
        }
        super::scan::spread(steps, rows, pieces, Front::new, |front, (i, start, ids)| {
            if !interner.full() {
                front.intern(&interner, all[i], arrays[i].nulls(), start, ids);
            }
        })
        .await;
        if interner.full() {
            return Err(reject(
                "dictionary_limit",
                "string column has more than 2^24 distinct values",
            ));
        }
        let mut sorted = interner.values();
        super::scan::sort(steps, &mut sorted).await;
        let mut code_of = vec![0i32; sorted.len()];
        for (code, (_, id)) in sorted.iter().enumerate() {
            code_of[*id as usize] = code as i32;
        }
        let pieces = codes.iter_mut().flat_map(|c| super::scan::pieces_mut(c));
        let pieces = pieces.map(|(_, ids)| ids).collect();
        super::scan::spread(
            steps,
            rows,
            pieces,
            || (),
            |_, ids: &mut [i32]| {
                for id in ids {
                    // NULL rows keep a canonical zero payload.
                    *id = usize::try_from(*id).map_or(0, |id| code_of[id]);
                }
            },
        )
        .await;
        let text = sorted
            .iter()
            .map(|(v, _)| std::str::from_utf8(v).expect("validated string array"));
        let values: ArrayRef = match data_type {
            ArrowType::Utf8 => Arc::new(StringArray::from_iter_values(text)),
            ArrowType::LargeUtf8 => Arc::new(LargeStringArray::from_iter_values(text)),
            _ => Arc::new(StringViewArray::from_iter_values(text)),
        };
        let mut encoded: Vec<Encoded> = arrays
            .iter()
            .zip(codes)
            .map(|(array, codes)| Encoded {
                key: ArrayKey::new(array.as_ref()).expect("string array"),
                prefix_end: 0,
                codes: Int32Array::new(codes.into(), array.nulls().cloned()),
                _pin: array.clone(),
            })
            .collect();
        encoded.sort_unstable_by_key(|e| e.key.rows.0);
        let mut end = 0;
        for e in &mut encoded {
            let (base, width) = e.key.rows;
            end = end.max(base.saturating_add(width.saturating_mul(e.key.len)));
            e.prefix_end = end;
        }
        Ok(Self {
            data_type,
            values,
            encoded,
            misses: AtomicU64::new(0),
            index: OnceLock::new(),
            answers: Mutex::default(),
        })
    }

    pub(crate) fn data_type(&self) -> &ArrowType {
        &self.data_type
    }

    /// Of the codes and the values, without the arrays they were made from.
    fn bytes(&self) -> u64 {
        let codes = self.encoded.iter().map(|e| e.codes.values().inner().len());
        (codes.sum::<usize>() + self.values.get_buffer_memory_size()) as u64
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    /// The part of the encoded rows whose value is longer than the 12 bytes
    /// that a string view holds itself, as a sample of them tells. Most rows
    /// may hold one short value, such as an empty string, and few of the values.
    pub(crate) fn long_rows(&self) -> f64 {
        const SAMPLES: usize = 1024;
        let rows: usize = self.encoded.iter().map(|e| e.codes.len()).sum();
        let Some(values) = Strings::new(&self.values).filter(|_| rows > 0) else {
            return 0.0;
        };
        let step = rows.div_ceil(SAMPLES);
        let (mut next, mut start, mut all, mut long) = (0, 0, 0usize, 0usize);
        for codes in self.encoded.iter().map(|e| &e.codes) {
            while next < start + codes.len() {
                let row = next - start;
                let length = |code: i32| values.value(code as usize).len();
                long += usize::from(codes.is_valid(row) && length(codes.value(row)) > 12);
                all += 1;
                next += step;
            }
            start += codes.len();
        }
        long as f64 / all as f64
    }

    /// Arrays encoded by value because they were not (slices of) the
    /// snapshot arrays.
    pub(crate) fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// The codes of a slice of an encoded snapshot array.
    fn cached(&self, array: &dyn Array) -> Option<Int32Array> {
        let strings = Strings::new(array)?;
        let (address, elem) = strings.rows_buffer();
        let values = strings.value_buffers();
        let nulls = nulls_at(array);
        // Only entries starting no later than this slice can contain it.
        // Check earlier overlapping ranges until even their furthest end
        // cannot cover the slice. Keep exact identity checks below.
        let end = address.checked_add(array.len().checked_mul(elem)?)?;
        let upper = self.encoded.partition_point(|e| e.key.rows.0 <= address);
        self.encoded[..upper]
            .iter()
            .rev()
            .take_while(|e| e.prefix_end >= end)
            .find_map(|e| {
                let (base, size) = e.key.rows;
                let start = address.checked_sub(base)?;
                if size != elem
                    || start % elem != 0
                    || e.key.data_type != *array.data_type()
                    || e.key.values != values
                {
                    return None;
                }
                let start = start / elem;
                if start + array.len() > e.key.len {
                    return None;
                }
                let same_nulls = match (e.key.nulls, nulls) {
                    (None, None) => true,
                    (Some((buffer, offset)), Some(at)) => at == (buffer, offset + start),
                    _ => false,
                };
                same_nulls.then(|| e.codes.slice(start, array.len()))
            })
    }

    /// The code of one value, if it is in the dictionary.
    fn code(&self, strings: &Strings<'_>, value: &[u8]) -> Option<i32> {
        let index = self.index.get_or_init(|| {
            let slots = (self.values.len() * 2).next_power_of_two().max(2);
            let mut index = vec![0u32; slots];
            for code in 0..self.values.len() {
                let mut slot = hash_bytes(strings.value(code)) as usize & (slots - 1);
                while index[slot] != 0 {
                    slot = (slot + 1) & (slots - 1);
                }
                index[slot] = code as u32 + 1;
            }
            index
        });
        let mask = index.len() - 1;
        let mut slot = hash_bytes(value) as usize & mask;
        loop {
            match index[slot] {
                0 => return None,
                code if strings.value(code as usize - 1) == value => {
                    return Some(code as i32 - 1);
                }
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    /// I32 codes of a string array of this column, NULL where it is NULL.
    /// A value outside the snapshot dictionary is an error: the snapshot the
    /// plan was proven on has changed.
    pub(crate) fn encode(&self, array: &ArrayRef) -> Result<ArrayRef, String> {
        if let Some(codes) = self.cached(array.as_ref()) {
            return Ok(Arc::new(codes));
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let strings = Strings::new(array.as_ref())
            .filter(|_| holds(array.data_type(), &self.data_type))
            .ok_or_else(|| "string column type differs from its dictionary".to_string())?;
        let dictionary = Strings::new(self.values.as_ref()).expect("string dictionary");
        let code = |row| {
            self.code(&dictionary, strings.value(row))
                .ok_or_else(|| "string value outside the snapshot dictionary".to_string())
        };
        // Equal views of an array are the same string, which most rows of a
        // column with few strings share with a row just before.
        let views = array.as_string_view_opt().map(|a| a.views());
        let mut seen = vec![(0, None); if views.is_some() { SEEN_VIEWS } else { 0 }];
        // Once: `array.is_valid(row)` is two indirect calls for each row.
        let nulls = array.nulls();
        let codes = (0..array.len())
            .map(|row| {
                if nulls.is_some_and(|nulls| nulls.is_null(row)) {
                    return Ok(0);
                }
                let Some(views) = views else {
                    return code(row);
                };
                let view = views[row];
                let folded = view as u64 ^ ((view >> 64) as u64).rotate_left(29);
                let slot = folded.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                let slot = &mut seen[slot as usize % SEEN_VIEWS];
                if let (last, Some(code)) = *slot
                    && last == view
                {
                    return Ok(code);
                }
                let code = code(row)?;
                *slot = (view, Some(code));
                Ok(code)
            })
            .collect::<Result<Vec<i32>, String>>()?;
        Ok(Arc::new(Int32Array::new(codes.into(), nulls.cloned())))
    }

    /// Strings of `codes` (NULL stays NULL), in the dictionary's type.
    pub(crate) fn decode(&self, codes: &[Option<i32>]) -> Result<ArrayRef, String> {
        let indices: arrow_array::UInt32Array = codes.iter().map(|c| c.map(|c| c as u32)).collect();
        if indices
            .iter()
            .flatten()
            .any(|i| i as usize >= self.values.len())
        {
            return Err("group key code outside its dictionary".into());
        }
        ::datafusion::arrow::compute::take(self.values.as_ref(), &indices, None)
            .map_err(|e| e.to_string())
    }

    /// Evaluate a Boolean `expr` whose only column is `column` (this
    /// dictionary's column, named `name` in the plan) on every distinct
    /// value and on NULL: the codes where it is TRUE, as sorted inclusive
    /// ranges, and its result for a NULL input. Refused when a value's
    /// result is NULL, or there are more than [`MAX_CODE_RANGES`] ranges.
    pub(crate) fn evaluate(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        column: usize,
        name: &str,
    ) -> Result<CodeRanges, Unsupported> {
        let rebound = expr
            .clone()
            .transform_up(|node| {
                if let Some(c) = node.downcast_ref::<Column>()
                    && c.index() == column
                {
                    return Ok(Transformed::yes(
                        Arc::new(Column::new(name, 0)) as Arc<dyn PhysicalExpr>
                    ));
                }
                Ok(Transformed::no(node))
            })
            .map_err(|e| reject("binding", e.to_string()))?
            .data;
        // A query planned again asks again, and there may be millions of values.
        let known = |answers: &VecDeque<(_, Answer)>| {
            let mut answers = answers.iter();
            answers.find_map(|(e, answer)| (*e == rebound).then(|| answer.clone()))
        };
        if changes_between_reads(&rebound) {
            return self.ranges(&rebound, name);
        }
        if let Some(answer) = known(&self.answers.lock().unwrap()) {
            return answer;
        }
        let answer = self.ranges(&rebound, name);
        let mut answers = self.answers.lock().unwrap();
        answers.truncate(ANSWERS - 1);
        answers.push_front((rebound, answer.clone()));
        answer
    }

    /// [`Self::evaluate`] of `expr`, whose only column is the first one.
    fn ranges(&self, expr: &Arc<dyn PhysicalExpr>, name: &str) -> Answer {
        let field = Field::new(name, self.data_type.clone(), true);
        let schema = Arc::new(Schema::new(vec![field]));
        let of = |values: ArrayRef| -> Result<BooleanArray, Unsupported> {
            let rows = values.len();
            let batch = RecordBatch::try_new(schema.clone(), vec![values])
                .map_err(|e| reject("binding", e.to_string()))?;
            let result = (expr.evaluate(&batch))
                .and_then(|v: ColumnarValue| v.into_array(rows))
                .map_err(|e| reject("semantic_mismatch", format!("dictionary evaluation: {e}")))?;
            let result = result.as_boolean_opt().cloned();
            result.ok_or_else(|| reject("semantic_mismatch", "string predicate is not Boolean"))
        };
        let result = of(self.values.clone())?;
        if result.null_count() > 0 {
            return Err(reject(
                "semantic_mismatch",
                "string predicate is NULL for a non-NULL value",
            ));
        }
        let mut ranges = Vec::new();
        for (start, end) in result.values().set_slices() {
            if ranges.len() == MAX_CODE_RANGES {
                return Err(reject(
                    "dictionary_ranges",
                    format!("string predicate matches more than {MAX_CODE_RANGES} code ranges"),
                ));
            }
            ranges.push((start as i32, end as i32 - 1));
        }
        let null = of(new_null_array(&self.data_type, 1))?;
        Ok((ranges, null.is_valid(0).then(|| null.value(0))))
    }
}

/// Whether `expr` is safe to evaluate once on a dictionary: deterministic.
pub(crate) fn deterministic(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let mut pending = vec![expr];
    while let Some(node) = pending.pop() {
        if let Some(f) = node.downcast_ref::<ScalarFunctionExpr>()
            && f.fun().signature().volatility != Volatility::Immutable
        {
            return false;
        }
        pending.extend(node.children());
    }
    true
}

/// Columns `expr` reads.
pub(crate) fn columns(expr: &Arc<dyn PhysicalExpr>) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    let mut pending = vec![expr];
    while let Some(node) = pending.pop() {
        if let Some(c) = node.downcast_ref::<Column>() {
            found.insert(c.index());
        }
        pending.extend(node.children());
    }
    found
}

const HASH_FACTOR: u64 = 0x9E37_79B9_7F4A_7C15;

/// A fast non-cryptographic hash of a string's bytes, 8 at a time.
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = HASH_FACTOR;
    let mut h = 0x243F_6A88_85A3_08D3 ^ bytes.len() as u64;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        h = (h ^ u64::from_le_bytes(*chunk))
            .wrapping_mul(K)
            .rotate_left(29);
    }
    let tail = tail
        .iter()
        .enumerate()
        .fold(0u64, |w, (i, &b)| w | (u64::from(b) << (8 * i)));
    h = (h ^ tail).wrapping_mul(K);
    h ^ (h >> 32)
}

/// The arrays of the immutable memory snapshot column that column `index` of
/// `plan` carries, as they are stored ([`super::narrow`]): through repartitions and coalesces that pass batches
/// unchanged, and through the operators of [`pass_through`].
pub(crate) fn snapshot_arrays(
    plan: &Arc<dyn ExecutionPlan>,
    mut index: usize,
) -> Option<Vec<ArrayRef>> {
    let mut plan = plan.clone();
    for _ in 0..64 {
        if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
            let (batches, columns) = super::narrow::stored(source)?;
            let column = *columns.get(index)?;
            return batches.iter().map(|b| b.get(column).cloned()).collect();
        }
        if super::lineage::passthrough(&plan) {
            plan = plan.children()[0].clone();
            continue;
        }
        let (next, column) = pass_through(&plan, index)?;
        plan = next;
        index = column;
    }
    None
}

/// The input and input column whose values output column `index` of `plan`
/// carries unchanged (a subset of its rows, plus NULLs): filters, plain-column
/// projections, device fragments, either side of a hash join, and plain-column
/// GROUP BY keys. Values of such a column are values of the snapshot column
/// it comes from, so that column's dictionary encodes them (G2).
fn pass_through(
    plan: &Arc<dyn ExecutionPlan>,
    index: usize,
) -> Option<(Arc<dyn ExecutionPlan>, usize)> {
    use super::{
        CubeExec, CubeGroupAggregateExec,
        lineage::{Origin, join_origins},
    };
    use ::datafusion::physical_plan::{
        aggregates::AggregateExec, filter::FilterExec, joins::HashJoinExec,
        projection::ProjectionExec,
    };
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let column = match filter.projection() {
            Some(p) => *p.get(index)?,
            None => index,
        };
        return Some((filter.input().clone(), column));
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let column = projection
            .expr()
            .get(index)?
            .expr
            .downcast_ref::<Column>()?;
        return Some((projection.input().clone(), column.index()));
    }
    if let Some(fragment) = plan.downcast_ref::<CubeExec>() {
        return Some((fragment.source_plan(), index));
    }
    if let Some(group) = plan.downcast_ref::<CubeGroupAggregateExec>() {
        return Some((group.source_plan(), index));
    }
    if let Some(clustered) = plan.downcast_ref::<super::clustered::ClusteredAggregateExec>() {
        return Some((clustered.source_plan(), index));
    }
    if let Some(radix) = plan.downcast_ref::<super::radix::RadixAggregateExec>() {
        return Some((radix.source_plan(), index));
    }
    if let Some(first) = plan.downcast_ref::<super::first_rows::FirstRowsExec>() {
        return Some((first.source_plan(), index));
    }
    if let Some(fused) = plan.downcast_ref::<super::fused::FusedAggregateExec>() {
        return Some((fused.source_plan(), index));
    }
    let join = super::lineage::hash_join(plan);
    if let Some(join) = join {
        let join: &HashJoinExec = join.downcast_ref()?;
        return match *join_origins(join).get(index)? {
            Origin::Left(i) => Some((join.left().clone(), i)),
            Origin::Right(i) => Some((join.right().clone(), i)),
            Origin::Mark => None,
        };
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let group = aggregate.group_expr();
        if !group.is_single() || index >= group.expr().len() {
            return None;
        }
        let column = group.expr()[index].0.downcast_ref::<Column>()?;
        return Some((aggregate.input().clone(), column.index()));
    }
    None
}

/// Strings whose codes [`Dictionary::encode`] keeps in mind.
const SEEN_VIEWS: usize = 1024;

/// The value type and the arrays of a snapshot column.
type Key = (ArrowType, Vec<ArrayKey>);
struct CacheEntry {
    key: Key,
    dictionary: Arc<Dictionary>,
    last_use: u64,
    _charge: Option<Charge>,
}
type Building = Pin<Box<dyn Future<Output = Result<Dictionary, Unsupported>> + Send>>;

/// Bounded per-engine cache of snapshot dictionaries. Clones share it.
#[derive(Clone, Default)]
pub(crate) struct DictionaryCache(Arc<Cached>);
#[derive(Default)]
struct Cached {
    entries: Mutex<Vec<CacheEntry>>,
    tick: AtomicU64,
    pool: OnceLock<QueryPool>,
    /// The last dictionary that [`plan_in_steps`] was dropped with.
    unfinished: Mutex<Option<(Key, Building)>>,
}

impl Cached {
    fn insert(&self, entries: &mut Vec<CacheEntry>, key: Key, dictionary: &Arc<Dictionary>) {
        let charge = match self.pool.get().map(|pool| pool.cache(dictionary.bytes())) {
            None => None,
            Some(Some(charge)) => Some(charge),
            // Queries need the memory more.
            Some(None) => return,
        };
        if entries.len() >= CACHE_ENTRIES
            && let Some(oldest) = oldest(entries, |_| true)
        {
            entries.swap_remove(oldest);
        }
        entries.push(CacheEntry {
            key,
            dictionary: dictionary.clone(),
            last_use: self.tick.fetch_add(1, Ordering::Relaxed),
            _charge: charge,
        });
    }
}

/// The entry of those that `may` go which was not used for longest.
fn oldest(entries: &[CacheEntry], may: impl Fn(&CacheEntry) -> bool) -> Option<usize> {
    let entries = entries.iter().enumerate().filter(|(_, entry)| may(entry));
    let oldest = entries.min_by_key(|(_, entry)| entry.last_use);
    oldest.map(|(i, _)| i)
}

impl Evict for Cached {
    fn evict(&self, bytes: u64) {
        let mut freed = 0;
        while freed < bytes {
            // Whoever holds the lock may be encoding a long column.
            let Ok(mut entries) = self.entries.try_lock() else {
                return;
            };
            let unused = |entry: &CacheEntry| Arc::strong_count(&entry.dictionary) == 1;
            let Some(oldest) = oldest(&entries, unused) else {
                return;
            };
            let entry = entries.swap_remove(oldest);
            drop(entries);
            freed += entry.dictionary.bytes();
        }
    }
}
impl std::fmt::Debug for DictionaryCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DictionaryCache")
    }
}
impl DictionaryCache {
    /// Count entries against the limit of `pool`; the first one attached stays.
    pub(crate) fn attach(&self, pool: &QueryPool) {
        if self.0.pool.set(pool.clone()).is_ok() {
            let cache: Weak<dyn Evict> = Arc::downgrade(&self.0) as _;
            pool.watch(Rank::Dictionary, cache);
        }
    }

    /// The dictionary of one snapshot column of `data_type`, building it on
    /// first use.
    /// [`get`](Self::get), unless the column looks nearly unique: an uncached
    /// dictionary is built only when at most half of a sample of its first
    /// [`SAMPLE_VALUES`] non-NULL values are distinct. Building one costs a
    /// hash of every snapshot value; a predicate over a nearly unique column
    /// (`o_comment NOT LIKE ...`) gains nothing from it (G3).
    pub(crate) fn get_repetitive(
        &self,
        data_type: &ArrowType,
        arrays: &[ArrayRef],
    ) -> Result<Arc<Dictionary>, Unsupported> {
        let cached = {
            let entries = self.0.entries.lock().expect("dictionary cache");
            let key = arrays
                .iter()
                .map(|a| ArrayKey::new(a.as_ref()))
                .collect::<Option<Vec<_>>>();
            key.is_some_and(|key| {
                let key = (data_type.clone(), key);
                entries.iter().any(|entry| entry.key == key)
            })
        };
        if !cached {
            let mut distinct = std::collections::HashSet::new();
            let mut sampled = 0;
            'sample: for array in arrays {
                let Some(strings) = Strings::new(array.as_ref()) else {
                    break;
                };
                for row in 0..array.len() {
                    if sampled == SAMPLE_VALUES {
                        break 'sample;
                    }
                    if array.is_valid(row) {
                        distinct.insert(strings.value(row));
                        sampled += 1;
                    }
                }
            }
            if sampled >= 64 && distinct.len() * 2 > sampled {
                return Err(reject(
                    "dictionary_cardinality",
                    format!(
                        "string column looks nearly unique ({} of {sampled} sampled values distinct)",
                        distinct.len()
                    ),
                ));
            }
        }
        self.get(data_type, arrays)
    }

    pub(crate) fn get(
        &self,
        data_type: &ArrowType,
        arrays: &[ArrayRef],
    ) -> Result<Arc<Dictionary>, Unsupported> {
        let key = arrays
            .iter()
            .map(|a| ArrayKey::new(a.as_ref()).filter(|k| holds(&k.data_type, data_type)))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| reject("unsupported_type", "not a string snapshot column"))?;
        let key = (data_type.clone(), key);
        let mut entries = self.0.entries.lock().expect("dictionary cache");
        if let Some(entry) = entries.iter_mut().find(|entry| entry.key == key) {
            entry.last_use = self.0.tick.fetch_add(1, Ordering::Relaxed);
            return Ok(entry.dictionary.clone());
        }
        if Uncoded::found(self, &key, arrays) {
            return Err(reject("dictionary_later", "encoded in steps"));
        }
        let mut building = self
            .unfinished(&key)
            .unwrap_or_else(|| Box::pin(Dictionary::build(key.0.clone(), arrays.to_vec(), false)));
        let dictionary = Arc::new(super::scan::finish(building.as_mut())?);
        self.0.insert(&mut entries, key, &dictionary);
        Ok(dictionary)
    }

    /// The dictionary for `key`, as far as it was built.
    fn unfinished(&self, key: &Key) -> Option<Building> {
        let mut unfinished = self.0.unfinished.lock().expect("dictionary cache");
        let (_, building) = unfinished.take_if(|(other, _)| other == key)?;
        Some(building)
    }
}

thread_local! {
    /// The columns that need a dictionary, while [`plan_in_steps`] plans.
    static FOUND: RefCell<Option<Vec<Uncoded>>> = const { RefCell::new(None) };
}

/// A long snapshot column to encode in steps.
struct Uncoded {
    cache: DictionaryCache,
    key: Key,
    arrays: Vec<ArrayRef>,
    /// Goes back to the cache if this is dropped before the end.
    building: Option<Building>,
}

impl Uncoded {
    /// Whether the column is to be encoded later, because it is long and
    /// [`plan_in_steps`] plans.
    fn found(cache: &DictionaryCache, key: &Key, arrays: &[ArrayRef]) -> bool {
        let rows: usize = arrays.iter().map(|a| a.len()).sum();
        FOUND.with_borrow_mut(|found| match found {
            Some(found) if rows > super::scan::PIECE_ROWS => {
                if found.iter().all(|other| other.key != *key) {
                    found.push(Self {
                        cache: cache.clone(),
                        key: key.clone(),
                        arrays: arrays.to_vec(),
                        building: None,
                    });
                }
                true
            }
            _ => false,
        })
    }

    async fn encode(mut self) -> Result<(), Unsupported> {
        let new = || {
            let work = Dictionary::build(self.key.0.clone(), self.arrays.clone(), true);
            Box::pin(work) as Building
        };
        let building = self.cache.unfinished(&self.key).unwrap_or_else(new);
        let building = self.building.insert(building);
        let built = std::future::poll_fn(|context| building.as_mut().poll(context)).await;
        self.building = None;
        let cached = &self.cache.0;
        let dictionary = Arc::new(built?);
        let mut entries = cached.entries.lock().expect("dictionary cache");
        // Another query may have needed it in the meantime.
        if entries.iter().all(|entry| entry.key != self.key) {
            cached.insert(&mut entries, self.key.clone(), &dictionary);
        }
        // Without room for it, planning would find the column again and again.
        match entries.iter().any(|entry| entry.key == self.key) {
            true => Ok(()),
            false => Err(reject("dictionary_memory", "no memory to keep it")),
        }
    }
}

impl Drop for Uncoded {
    fn drop(&mut self) {
        if let Some(building) = self.building.take() {
            let mut unfinished = self.cache.0.unfinished.lock().expect("dictionary cache");
            *unfinished = Some((self.key.clone(), building));
        }
    }
}

/// What `plan` makes, a physical plan, where the thread also has other things
/// to do. Planning finds the string columns that need a dictionary, and
/// encoding a long one takes a second for some million rows. This does it in
/// steps of some milliseconds, and then calls `plan` again. If it is dropped
/// on the way, the next call goes on from there.
pub async fn plan_in_steps<T>(plan: impl AsyncFn() -> T) -> T {
    struct End;
    impl Drop for End {
        fn drop(&mut self) {
            FOUND.set(None);
        }
    }
    // One column may only be needed once another has a dictionary.
    for _ in 0..CACHE_ENTRIES {
        let mut found = Vec::new();
        let made = {
            let mut work = std::pin::pin!(plan());
            // Only while `work` runs: other tasks plan on this thread, too.
            std::future::poll_fn(|context| {
                FOUND.set(Some(std::mem::take(&mut found)));
                let _end = End;
                let polled = work.as_mut().poll(context);
                found = FOUND.take().unwrap_or_default();
                polled
            })
            .await
        };
        if found.is_empty() {
            return made;
        }
        for column in found {
            if column.encode().await.is_err() {
                return plan().await;
            }
        }
    }
    plan().await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built(data_type: &ArrowType, arrays: &[ArrayRef]) -> Result<Dictionary, Unsupported> {
        let work = Dictionary::build(data_type.clone(), arrays.to_vec(), false);
        crate::datafusion::scan::finish(std::pin::pin!(work))
    }

    #[test]
    fn long_values_count_by_their_rows() {
        let long = |i: usize| format!("a value of its own, {i}");
        let part = |rows: std::ops::Range<usize>, every: usize| {
            let values = rows.map(|i| match i % every {
                0 => Some(long(i)),
                1 => None,
                _ => Some(String::new()),
            });
            Arc::new(values.collect::<StringViewArray>()) as ArrayRef
        };
        // Nearly all distinct values are long, and an eighth of the rows is.
        let some = built(
            &ArrowType::Utf8View,
            &[part(0..50_001, 8), part(50_001..80_000, 8)],
        )
        .unwrap();
        assert!(
            (some.long_rows() - 0.125).abs() < 0.04,
            "{}",
            some.long_rows()
        );
        let all: ArrayRef = Arc::new(StringViewArray::from_iter_values((0..5000).map(long)));
        assert_eq!(
            built(&ArrowType::Utf8View, &[all]).unwrap().long_rows(),
            1.0
        );
        let short: ArrayRef = Arc::new(StringViewArray::from(vec!["twelve bytes"; 10]));
        assert_eq!(
            built(&ArrowType::Utf8View, &[short]).unwrap().long_rows(),
            0.0
        );
        let none: ArrayRef = Arc::new(StringViewArray::from(Vec::<&str>::new()));
        assert_eq!(
            built(&ArrowType::Utf8View, &[none]).unwrap().long_rows(),
            0.0
        );
    }

    #[tokio::test]
    async fn group_bound_can_skip_a_later_dictionary_only_during_placement() {
        use crate::datafusion::global::{GlobalPlan, Prune};
        use ::datafusion::{
            physical_plan::aggregates::AggregateExec,
            prelude::{SessionConfig, SessionContext},
        };
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        let input = RecordBatch::try_from_iter([
            (
                "k",
                Arc::new(Int32Array::from(vec![1, 10, 20, 30])) as ArrayRef,
            ),
            (
                "s",
                Arc::new(StringArray::from(vec!["A", "B", "C", "D"])) as ArrayRef,
            ),
        ])
        .unwrap();
        ctx.register_batch("t", input).unwrap();
        let mut plan = ctx
            .sql("select k, s, count(*) from t group by k, s")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        while !plan.is::<AggregateExec>() {
            assert_eq!(plan.children().len(), 1);
            plan = plan.children()[0].clone();
        }
        // The first key alone has a domain wider than the input. The
        // smaller row bound still permits placement at exactly four.
        for limit in [3, 4, 0] {
            let cache = DictionaryCache::default();
            let prune = Prune {
                max_device_groups: limit,
                cost: None,
                cached: false,
                filter_order_rows: 0,
                device: None,
            };
            let result = GlobalPlan::compile_for(plan.clone(), true, Some(&cache), prune);
            if limit == 3 {
                assert!(matches!(result, Err(e) if e.code == "placement_policy"));
                assert!(cache.0.entries.lock().unwrap().is_empty());
            } else {
                assert_eq!(result.unwrap().groups_upper_bound, 4);
                assert_eq!(cache.0.entries.lock().unwrap().len(), 1);
            }
        }
    }

    /// `sql`'s topmost aggregate over a table `t(k, s)` of 4 rows, `s` not
    /// nullable.
    async fn aggregate(sql: &str) -> Arc<dyn ExecutionPlan> {
        use ::datafusion::{
            physical_plan::aggregates::AggregateExec,
            prelude::{SessionConfig, SessionContext},
        };
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        let k: ArrayRef = Arc::new(Int32Array::from(vec![1, 10, 20, 30]));
        let s: ArrayRef = Arc::new(StringArray::from(vec!["A", "B", "C", "D"]));
        let schema = Schema::new(vec![
            Field::new("k", ArrowType::Int32, false),
            Field::new("s", ArrowType::Utf8, false),
        ]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![k, s]).unwrap();
        ctx.register_batch("t", batch).unwrap();
        let mut plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        while !plan.is::<AggregateExec>() {
            assert_eq!(plan.children().len(), 1);
            plan = plan.children()[0].clone();
        }
        plan
    }

    #[tokio::test]
    async fn unsupported_string_aggregate_does_not_build_dictionary() {
        use crate::datafusion::global::GlobalPlan;
        let plan = aggregate("select s, min(s) from t where s <> 'A' group by s").await;
        let cache = DictionaryCache::default();
        let result = GlobalPlan::compile_with(plan, true, Some(&cache));
        assert!(matches!(result, Err(e) if e.code == "unsupported_type"));
        assert!(cache.0.entries.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_cost_refusal_builds_no_dictionary() {
        use crate::datafusion::{
            CostModel,
            cost::{GroupPoint, Linear, ScanSides},
            global::{COST, GlobalPlan, Prune},
        };
        let flat = |fixed_ms| Linear {
            fixed_ms,
            per_million: [0.0; 3],
        };
        // The device wins at and above eight groups only.
        let scan = |device| ScanSides {
            device: flat(device),
            resident: flat(device),
            cpu: flat(10.0),
            narrow: flat(10.0),
        };
        let point = |groups, device| GroupPoint {
            groups,
            sides: scan(device),
        };
        let model = CostModel {
            group: vec![point(4, 20.0), point(8, 1.0)],
            snapshot_global: scan(1.0),
            partitions: 1,
            ..CostModel::default()
        };
        let prune = Prune {
            max_device_groups: 0,
            cost: Some(&model),
            cached: false,
            filter_order_rows: 0,
            device: None,
        };
        for (sql, refused) in [
            // Four rows have at most four groups.
            ("select k, s, sum(k) from t group by k, s", true),
            ("select s, count(*) from t where s <> 'B' group by s", true),
            // A computed projection: both region boundaries are refused.
            (
                "select s, sum(v) from (select s, k + 1 as v from t) group by s",
                true,
            ),
            // A global aggregate has its own costs.
            ("select count(*) from t where s <> 'B'", false),
        ] {
            let plan = aggregate(sql).await;
            let grouped = sql.contains("group by");
            let cache = DictionaryCache::default();
            let got = GlobalPlan::compile_for(plan.clone(), grouped, Some(&cache), prune);
            match got {
                Err(e) => assert!(refused && e.code == COST, "{sql}: {e}"),
                Ok(_) => assert!(!refused, "{sql}"),
            }
            assert_eq!(cache.0.entries.lock().unwrap().is_empty(), refused, "{sql}");
            // Inspection and rebuilding still compile it.
            GlobalPlan::compile_with(plan, grouped, Some(&cache)).unwrap();
        }
    }

    #[tokio::test]
    async fn an_untranslatable_predicate_builds_no_dictionary() {
        use crate::datafusion::global::GlobalPlan;
        // Refused after its strings were translated.
        let sql = "select count(*) from t where substr(s, 1, 1) in ('A', 'B') or sqrt(k) > 4";
        let cache = DictionaryCache::default();
        let refused = GlobalPlan::compile_with(aggregate(sql).await, false, Some(&cache));
        assert_eq!(refused.unwrap_err().code, "unsupported_operator");
        assert!(cache.0.entries.lock().unwrap().is_empty());
    }

    #[test]
    fn encode_sorts_by_bytes_and_recognizes_slices() {
        let a: ArrayRef = Arc::new(StringArray::from(vec![
            Some("b"),
            None,
            Some("a"),
            Some("b"),
        ]));
        let b: ArrayRef = Arc::new(StringArray::from(vec![Some("c"), Some("A")]));
        let d = built(&ArrowType::Utf8, &[a.clone(), b.clone()]).unwrap();
        assert_eq!(d.len(), 4);
        let codes = d.encode(&a).unwrap();
        let codes = codes.as_any().downcast_ref::<Int32Array>().unwrap();
        // "A" < "a" < "b" < "c" bytewise.
        assert_eq!(
            codes.iter().collect::<Vec<_>>(),
            [Some(2), None, Some(1), Some(2)]
        );
        let slice = a.slice(1, 3);
        let codes = d.encode(&slice).unwrap();
        let codes = codes.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(codes.iter().collect::<Vec<_>>(), [None, Some(1), Some(2)]);
        assert_eq!(d.misses(), 0);
        // An equal array elsewhere is encoded by value.
        let copy: ArrayRef = Arc::new(StringArray::from(vec![Some("c"), None]));
        let codes = d.encode(&copy).unwrap();
        let codes = codes.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(codes.iter().collect::<Vec<_>>(), [Some(3), None]);
        assert_eq!(d.misses(), 1);
        let outside: ArrayRef = Arc::new(StringArray::from(vec!["z"]));
        assert!(d.encode(&outside).is_err());
        let decoded = d.decode(&[Some(3), None, Some(0)]).unwrap();
        assert_eq!(
            decoded.as_string::<i32>().iter().collect::<Vec<_>>(),
            [Some("c"), None, Some("A")]
        );
    }

    #[test]
    fn short_values_mix_with_nulls_and_longer_ones() {
        let a: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("z"),
            None,
            Some("\0"),
            Some("A"),
        ]));
        let arrays = [a.clone()];
        let d = built(&ArrowType::LargeUtf8, &arrays).unwrap();
        assert_eq!(d.len(), 3);
        let encoded = d.encode(&a).unwrap();
        assert_eq!(
            encoded
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(2), None, Some(0), Some(1)]
        );
        for value in ["", "é", "ab"] {
            let late: ArrayRef = Arc::new(LargeStringArray::from(vec![value]));
            let d = built(&ArrowType::LargeUtf8, &[a.clone(), late.clone()]).unwrap();
            assert_eq!(d.len(), 4);
            let code = d.encode(&late).unwrap();
            let code = code.as_any().downcast_ref::<Int32Array>().unwrap().value(0);
            assert_eq!(d.decode(&[Some(code)]).unwrap().as_ref(), late.as_ref());
        }
    }

    #[test]
    fn copies_of_views_are_coded_like_their_strings() {
        // More strings than `encode` keeps in mind, short and long, and a
        // view of the first array that is another string in the second.
        let value = |row: usize| {
            let v = row * 7 % (3 * SEEN_VIEWS);
            (row % 5 != 2).then(|| {
                if v.is_multiple_of(2) {
                    format!("{v}")
                } else {
                    format!("a long string {v}")
                }
            })
        };
        let array = |from: usize| -> ArrayRef {
            Arc::new(
                (from..from + 9 * SEEN_VIEWS)
                    .map(value)
                    .collect::<StringViewArray>(),
            )
        };
        let source = [array(0), array(1)];
        let d = built(&ArrowType::Utf8View, &source).unwrap();
        for (from, encoded) in source.iter().enumerate() {
            let copy = d.encode(&array(from)).unwrap();
            assert_eq!(copy.as_ref(), d.encode(encoded).unwrap().as_ref());
        }
        assert_eq!(d.misses(), 2);
    }

    #[test]
    fn parallel_build_codes_every_row_by_sorted_value() {
        // Several pieces per thread, NULLs, and enough distinct values for
        // the parallel sort; `repeat` values stay in the threads' caches.
        for distinct in [5usize, 150_000] {
            let value = |row: usize| {
                let v = (row * 7919) % distinct;
                (row % 11 != 3).then(|| format!("v{:x}", v.wrapping_mul(0x9E37_79B9) % (1 << 40)))
            };
            let rows = 400_000;
            let arrays: Vec<ArrayRef> = vec![
                Arc::new((0..10).map(value).collect::<StringViewArray>()),
                Arc::new((10..rows).map(value).collect::<StringViewArray>()),
            ];
            let d = built(&ArrowType::Utf8View, &arrays).unwrap();
            let steps = Dictionary::build(ArrowType::Utf8View, arrays.clone(), true);
            let steps = crate::datafusion::scan::finish(std::pin::pin!(steps)).unwrap();
            assert_eq!(&steps.values, &d.values);
            for array in &arrays {
                assert_eq!(&steps.encode(array).unwrap(), &d.encode(array).unwrap());
            }
            let sorted: BTreeSet<String> = (0..rows).filter_map(value).collect();
            assert!(d.values.as_string_view().iter().flatten().eq(sorted.iter()));
            let mut row = 0;
            for array in &arrays {
                let codes = d.encode(array).unwrap();
                let codes: &Int32Array = codes.as_any().downcast_ref().unwrap();
                for code in codes {
                    let code = code.map(|c| d.values.as_string_view().value(c as usize).to_owned());
                    assert_eq!(code, value(row));
                    row += 1;
                }
            }
            assert_eq!((row, d.misses()), (rows, 0));
        }
    }

    #[test]
    fn dictionaries_leave_when_memory_is_needed() {
        let pool = QueryPool::new(1 << 20);
        let cache = DictionaryCache::default();
        cache.attach(&pool);
        let get = |value: &str| {
            let column: ArrayRef = Arc::new(StringArray::from(vec![value; 100]));
            let weak = Arc::downgrade(&column);
            (cache.get(&ArrowType::Utf8, &[column]).unwrap(), weak)
        };
        let (used, _) = get("a");
        let (dictionary, column) = get("b");
        let one = dictionary.bytes();
        assert!(one >= 400);
        assert_eq!(pool.stats().cached_bytes, 2 * one);
        drop(dictionary);
        assert_eq!(column.strong_count(), 1);
        // The one that a plan uses stays, and a third does not fit next to it.
        assert!(pool.evict_users());
        assert_eq!((column.strong_count(), pool.stats().cached_bytes), (0, one));
        assert!(!pool.evict_users());
        let _query = pool.cache((1 << 20) - one).unwrap();
        let (dictionary, column) = get("c");
        drop(dictionary);
        assert_eq!(column.strong_count(), 0);
        assert_eq!(cache.0.entries.lock().unwrap().len(), 1);
        drop(used);
    }

    #[test]
    fn long_columns_are_encoded_in_steps_that_go_on_later() {
        let column = |factor: usize| -> ArrayRef {
            let value = |row: usize| Some(format!("v{}", row * factor % 100_003));
            Arc::new((0..400_000).map(value).collect::<StringArray>())
        };
        let (a, b) = (column(7), column(11));
        let short: ArrayRef = Arc::new(StringArray::from(vec!["x"]));
        let cache = DictionaryCache::default();
        let get = |a: &ArrayRef| cache.get(&ArrowType::Utf8, std::slice::from_ref(a)).ok();
        // `b` is only looked at once `a` has a dictionary.
        let plan = async || {
            assert!(get(&short).is_some());
            get(&a).and_then(|_| get(&b))
        };
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let mut steps = |most: usize| {
            let mut work = std::pin::pin!(plan_in_steps(plan));
            for step in 0..most {
                if let std::task::Poll::Ready(made) = work.as_mut().poll(&mut context) {
                    assert!(made.is_some());
                    return step;
                }
            }
            most
        };
        assert_eq!(steps(3), 3);
        assert!(cache.0.unfinished.lock().unwrap().is_some());
        assert_eq!(cache.0.entries.lock().unwrap().len(), 1);
        let rest = steps(usize::MAX);
        assert!(cache.0.unfinished.lock().unwrap().is_none());
        assert_eq!(cache.0.entries.lock().unwrap().len(), 3);
        assert_eq!(steps(usize::MAX), 0);
        // As many steps as without a stop, but for those that were done.
        cache.0.entries.lock().unwrap().clear();
        assert_eq!(steps(usize::MAX), rest + 3);
        // A query that cannot wait uses what is there.
        cache.0.entries.lock().unwrap().clear();
        assert_eq!(steps(3), 3);
        assert!(get(&a).is_some());
        assert!(cache.0.unfinished.lock().unwrap().is_none());
    }

    #[test]
    fn index_finds_an_earlier_overlapping_slice_and_checks_identity() {
        let base: ArrayRef = Arc::new(StringArray::from(vec!["ab", "cd", "ef", "gh", "ij", "kl"]));
        let d = built(
            &ArrowType::Utf8,
            &[
                base.slice(2, 1),
                base.clone(),
                base.slice(1, 2),
                base.slice(0, 2),
            ],
        )
        .unwrap();
        let long = base.slice(2, 4);
        let actual = d.encode(&long).unwrap();
        assert_eq!(
            actual
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .as_ref(),
            &[2, 3, 4, 5]
        );
        assert_eq!(d.misses(), 0);
        let source = base.as_string::<i32>();
        let changed: ArrayRef = Arc::new(StringArray::new(
            source.offsets().clone(),
            source.values().clone(),
            Some(arrow_buffer::NullBuffer::new_null(6)),
        ));
        assert_eq!(d.encode(&changed).unwrap().null_count(), 6);
        assert_eq!(d.misses(), 1);
        let other: ArrayRef = Arc::new(StringArray::new(
            source.offsets().clone(),
            arrow_buffer::Buffer::from_slice_ref(b"klijghefcdab"),
            None,
        ));
        assert_eq!(
            d.encode(&other)
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            5
        );
        assert_eq!(d.misses(), 2);
    }

    #[test]
    fn view_arrays() {
        let long = "a string longer than twelve bytes";
        let a: ArrayRef = Arc::new(StringViewArray::from(vec![Some(long), Some("x"), None]));
        let d = built(&ArrowType::Utf8View, std::slice::from_ref(&a)).unwrap();
        let codes = d.encode(&a.slice(1, 2)).unwrap();
        let codes = codes.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(codes.iter().collect::<Vec<_>>(), [Some(1), None]);
        assert_eq!(d.misses(), 0);
        assert_eq!(
            d.decode(&[Some(0)]).unwrap().data_type(),
            &ArrowType::Utf8View
        );
    }
}
