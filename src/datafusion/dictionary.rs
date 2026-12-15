//! Snapshot dictionaries for string columns (B4). See `docs/sql-strings.md`.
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
use super::Unsupported;
use ::datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
use ::datafusion::{
    arrow::compute::concat,
    common::tree_node::{Transformed, TreeNode},
    logical_expr::{ColumnarValue, Volatility},
    physical_expr::{PhysicalExpr, ScalarFunctionExpr, expressions::Column},
    physical_plan::{
        ExecutionPlan, coalesce_partitions::CoalescePartitionsExec, repartition::RepartitionExec,
    },
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int32Array, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, cast::AsArray, new_null_array,
};
use arrow_buffer::ScalarBuffer;
use arrow_schema::{DataType as ArrowType, Field, Schema};
use std::{
    collections::{BTreeSet, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// Most distinct values of one dictionary.
pub(crate) const MAX_DICTIONARY_VALUES: usize = 1 << 24;
/// Most code ranges one string predicate may become.
pub(crate) const MAX_CODE_RANGES: usize = 16;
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

/// Borrowed string array of one of the accepted types.
#[derive(Clone, Copy)]
enum Strings<'a> {
    Utf8(&'a StringArray),
    Large(&'a LargeStringArray),
    View(&'a StringViewArray),
}
impl<'a> Strings<'a> {
    fn new(array: &'a dyn Array) -> Option<Self> {
        Some(match array.data_type() {
            ArrowType::Utf8 => Self::Utf8(array.as_string::<i32>()),
            ArrowType::LargeUtf8 => Self::Large(array.as_string::<i64>()),
            ArrowType::Utf8View => Self::View(array.as_string_view()),
            _ => return None,
        })
    }
    fn value(self, row: usize) -> &'a [u8] {
        match self {
            Self::Utf8(a) => a.value(row).as_bytes(),
            Self::Large(a) => a.value(row).as_bytes(),
            Self::View(a) => a.value(row).as_bytes(),
        }
    }
    /// Address and element size of the per-row buffer (offsets or views),
    /// at this array's first row.
    fn rows_buffer(self) -> (usize, usize) {
        fn at<T: arrow_buffer::ArrowNativeType>(b: &ScalarBuffer<T>) -> (usize, usize) {
            (b.as_ptr() as usize, std::mem::size_of::<T>())
        }
        match self {
            Self::Utf8(a) => at(a.offsets().inner()),
            Self::Large(a) => at(a.offsets().inner()),
            Self::View(a) => at(a.views()),
        }
    }
    /// Addresses of the value bytes buffers.
    fn value_buffers(self) -> Vec<usize> {
        match self {
            Self::Utf8(a) => vec![a.values().as_ptr() as usize],
            Self::Large(a) => vec![a.values().as_ptr() as usize],
            Self::View(a) => a
                .data_buffers()
                .iter()
                .map(|b| b.as_ptr() as usize)
                .collect(),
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
    index: std::sync::OnceLock<Vec<u32>>,
}

impl std::fmt::Debug for Dictionary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dictionary")
            .field("data_type", &self.data_type)
            .field("values", &self.values.len())
            .field("arrays", &self.encoded.len())
            .finish()
    }
}

// For single-byte strings the entire domain fits in a small direct map.
// Keep a borrowed representative per byte so the normal Arrow dictionary
// and decoder are identical. A late non-byte value rejects the whole path.
fn byte_domain<'a>(all: &[Strings<'a>], arrays: &[ArrayRef]) -> Option<Vec<&'a [u8]>> {
    let mut values = [None; 256];
    for (strings, array) in all.iter().zip(arrays) {
        for row in 0..array.len() {
            if array.is_valid(row) {
                let value = strings.value(row);
                let [byte] = value else { return None };
                values[*byte as usize] = Some(value);
            }
        }
    }
    Some(values.into_iter().flatten().collect())
}

impl Dictionary {
    /// Encode every array of one snapshot column, or refuse a non-string
    /// column or one with more than [`MAX_DICTIONARY_VALUES`] values.
    fn build(data_type: &ArrowType, arrays: &[ArrayRef]) -> Result<Self, Unsupported> {
        if !is_string(data_type) {
            return Err(reject("unsupported_type", "not a string column"));
        }
        let data_type = data_type.clone();
        let all: Vec<Strings> = arrays
            .iter()
            .map(|a| {
                (a.data_type() == &data_type)
                    .then(|| Strings::new(a.as_ref()))
                    .flatten()
                    .ok_or_else(|| reject("unsupported_type", "string snapshot types differ"))
            })
            .collect::<Result<_, _>>()?;
        let mut distinct: HashMap<&[u8], i32> = HashMap::new();
        let short = byte_domain(&all, arrays);
        let byte_codes = short.is_some();
        let mut direct = [0i32; 256];
        let sorted = if let Some(values) = short {
            for (code, value) in values.iter().enumerate() {
                direct[value[0] as usize] = code as i32;
            }
            values
        } else {
            for (strings, array) in all.iter().zip(arrays) {
                for row in 0..array.len() {
                    if array.is_valid(row) {
                        distinct.entry(strings.value(row)).or_insert(0);
                        if distinct.len() > MAX_DICTIONARY_VALUES {
                            return Err(reject(
                                "dictionary_limit",
                                "string column has more than 2^24 distinct values",
                            ));
                        }
                    }
                }
            }
            let mut sorted: Vec<&[u8]> = distinct.keys().copied().collect();
            sorted.sort_unstable();
            for (code, value) in sorted.iter().enumerate() {
                *distinct.get_mut(value).expect("distinct value") = code as i32;
            }
            sorted
        };
        let text = sorted
            .iter()
            .map(|v| std::str::from_utf8(v).expect("validated string array"));
        let values: ArrayRef = match data_type {
            ArrowType::Utf8 => Arc::new(StringArray::from_iter_values(text)),
            ArrowType::LargeUtf8 => Arc::new(LargeStringArray::from_iter_values(text)),
            _ => Arc::new(StringViewArray::from_iter_values(text)),
        };
        let mut encoded: Vec<Encoded> = all
            .iter()
            .zip(arrays)
            .map(|(strings, array)| {
                let codes: Vec<i32> = (0..array.len())
                    .map(|row| {
                        if array.is_valid(row) {
                            if byte_codes {
                                direct[strings.value(row)[0] as usize]
                            } else {
                                distinct[strings.value(row)]
                            }
                        } else {
                            0
                        }
                    })
                    .collect();
                Encoded {
                    key: ArrayKey::new(array.as_ref()).expect("string array"),
                    prefix_end: 0,
                    codes: Int32Array::new(codes.into(), array.nulls().cloned()),
                    _pin: array.clone(),
                }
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
            index: std::sync::OnceLock::new(),
        })
    }

    pub(crate) fn data_type(&self) -> &ArrowType {
        &self.data_type
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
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
            .filter(|_| array.data_type() == &self.data_type)
            .ok_or_else(|| "string column type differs from its dictionary".to_string())?;
        let dictionary = Strings::new(self.values.as_ref()).expect("string dictionary");
        let codes = (0..array.len())
            .map(|row| {
                if array.is_valid(row) {
                    self.code(&dictionary, strings.value(row))
                        .ok_or_else(|| "string value outside the snapshot dictionary".to_string())
                } else {
                    Ok(0)
                }
            })
            .collect::<Result<Vec<i32>, String>>()?;
        Ok(Arc::new(Int32Array::new(
            codes.into(),
            array.nulls().cloned(),
        )))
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
        let rows = concat(&[
            self.values.as_ref(),
            new_null_array(&self.data_type, 1).as_ref(),
        ])
        .map_err(|e| reject("binding", e.to_string()))?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            name,
            self.data_type.clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![rows])
            .map_err(|e| reject("binding", e.to_string()))?;
        let result = rebound
            .evaluate(&batch)
            .and_then(|v: ColumnarValue| v.into_array(batch.num_rows()))
            .map_err(|e| reject("semantic_mismatch", format!("dictionary evaluation: {e}")))?;
        let result: &BooleanArray = result
            .as_boolean_opt()
            .ok_or_else(|| reject("semantic_mismatch", "string predicate is not Boolean"))?;
        let n = self.values.len();
        let mut ranges: Vec<(i32, i32)> = Vec::new();
        for code in 0..n {
            if !result.is_valid(code) {
                return Err(reject(
                    "semantic_mismatch",
                    "string predicate is NULL for a non-NULL value",
                ));
            }
            if result.value(code) {
                match ranges.last_mut() {
                    Some((_, end)) if *end + 1 == code as i32 => *end = code as i32,
                    _ => ranges.push((code as i32, code as i32)),
                }
            }
        }
        if ranges.len() > MAX_CODE_RANGES {
            return Err(reject(
                "dictionary_ranges",
                format!("string predicate matches {} code ranges", ranges.len()),
            ));
        }
        let null = result.is_valid(n).then(|| result.value(n));
        Ok((ranges, null))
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

/// A fast non-cryptographic hash of a string's bytes, 8 at a time.
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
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
/// `plan` carries: through repartitions and coalesces that pass batches
/// unchanged, and through the operators of [`pass_through`].
pub(crate) fn snapshot_arrays(
    plan: &Arc<dyn ExecutionPlan>,
    mut index: usize,
) -> Option<Vec<ArrayRef>> {
    let mut plan = plan.clone();
    for _ in 0..64 {
        if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
            let memory = source.data_source().downcast_ref::<MemorySourceConfig>()?;
            let column = match memory.projection() {
                Some(projection) => *projection.get(index)?,
                None => index,
            };
            return memory
                .partitions()
                .iter()
                .flatten()
                .map(|batch| (column < batch.num_columns()).then(|| batch.column(column).clone()))
                .collect();
        }
        if plan.is::<RepartitionExec>()
            || plan.is::<CoalescePartitionsExec>()
            || plan.is::<super::CachedJoinResultExec>()
            || plan.is::<super::SharedSubplanExec>()
        {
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
        join::CubeHashJoinExec,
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
    let join = plan
        .downcast_ref::<CubeHashJoinExec>()
        .map(CubeHashJoinExec::source_plan)
        .or_else(|| plan.is::<HashJoinExec>().then(|| plan.clone()));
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

/// A cached dictionary, its key (value type and snapshot arrays) and last use.
type CacheEntry = ((ArrowType, Vec<ArrayKey>), Arc<Dictionary>, u64);

/// Bounded per-engine cache of snapshot dictionaries.
#[derive(Default)]
pub(crate) struct DictionaryCache {
    entries: Mutex<Vec<CacheEntry>>,
    tick: AtomicU64,
}
impl std::fmt::Debug for DictionaryCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DictionaryCache")
    }
}
impl DictionaryCache {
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
            let entries = self.entries.lock().expect("dictionary cache");
            let key = arrays
                .iter()
                .map(|a| ArrayKey::new(a.as_ref()))
                .collect::<Option<Vec<_>>>();
            key.is_some_and(|key| {
                let key = (data_type.clone(), key);
                entries.iter().any(|(k, ..)| *k == key)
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
            .map(|a| ArrayKey::new(a.as_ref()).filter(|k| &k.data_type == data_type))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| reject("unsupported_type", "not a string snapshot column"))?;
        let key = (data_type.clone(), key);
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let mut entries = self.entries.lock().expect("dictionary cache");
        if let Some(entry) = entries.iter_mut().find(|(k, ..)| *k == key) {
            entry.2 = tick;
            return Ok(entry.1.clone());
        }
        let dictionary = Arc::new(Dictionary::build(data_type, arrays)?);
        if entries.len() >= CACHE_ENTRIES
            && let Some(oldest) = entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.2)
                .map(|(i, _)| i)
        {
            entries.swap_remove(oldest);
        }
        entries.push((key, dictionary.clone(), tick));
        Ok(dictionary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn group_bound_can_skip_a_later_dictionary_only_during_placement() {
        use crate::datafusion::global::GlobalPlan;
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
            let result = GlobalPlan::compile_with_limit(plan.clone(), true, Some(&cache), limit);
            if limit == 3 {
                assert!(matches!(result, Err(e) if e.code == "placement_policy"));
                assert!(cache.entries.lock().unwrap().is_empty());
            } else {
                assert_eq!(result.unwrap().groups_upper_bound, 4);
                assert_eq!(cache.entries.lock().unwrap().len(), 1);
            }
        }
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
        let d = Dictionary::build(&ArrowType::Utf8, &[a.clone(), b.clone()]).unwrap();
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
    fn byte_domain_preserves_nulls_and_falls_back_on_a_late_long_value() {
        let a: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("z"),
            None,
            Some("\0"),
            Some("A"),
        ]));
        let arrays = [a.clone()];
        let d = Dictionary::build(&ArrowType::LargeUtf8, &arrays).unwrap();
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
            let d = Dictionary::build(&ArrowType::LargeUtf8, &[a.clone(), late.clone()]).unwrap();
            assert_eq!(d.len(), 4);
            let code = d.encode(&late).unwrap();
            let code = code.as_any().downcast_ref::<Int32Array>().unwrap().value(0);
            assert_eq!(d.decode(&[Some(code)]).unwrap().as_ref(), late.as_ref());
        }
    }

    #[test]
    fn index_finds_an_earlier_overlapping_slice_and_checks_identity() {
        let base: ArrayRef = Arc::new(StringArray::from(vec!["ab", "cd", "ef", "gh", "ij", "kl"]));
        let d = Dictionary::build(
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
        let d = Dictionary::build(&ArrowType::Utf8View, std::slice::from_ref(&a)).unwrap();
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
