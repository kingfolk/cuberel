//! GROUP BY with many groups, on the CPU.
//!
//! DataFusion aggregates each input partition into a hash table of its own,
//! repartitions the partial groups and aggregates them again. With millions
//! of groups neither table fits a cache, and most of the time goes to cache
//! misses. [`RadixAggregateExec`] replaces the whole
//! `FinalPartitioned(Repartition(Partial(input)))`:
//!
//! 1. One task per input partition assigns rows to partial groups through a
//!    direct-mapped table of recent keys that fits the L1 cache. A key that
//!    is not there starts a new partial group: the same key may have many,
//!    and groups that repeat nearby (a key the data is clustered by, or few
//!    groups) collapse here. Every [`BLOCK`] partial groups are scattered by
//!    key hash into [`SPLITS`] parts. Every [`COMPACT`] blocks, a few parts
//!    tell whether keys repeat across them; if so the blocks are merged into
//!    one, which bounds the memory by the groups rather than by the rows.
//! 2. Every output partition merges its parts one after another, each in a
//!    table small enough for the L2 cache.
//!
//! The output partition of a key is the one DataFusion's repartition gives
//! it, so parents that rely on the hash partitioning keep it.
//!
//! A key is an array of words ([`keys`]), over which the first step, the parts
//! and the merge are compiled per length.
//!
//! The partial groups are held in memory (reserved in the query's pool) and
//! never spilled. A query with a memory limit that may not hold them runs the
//! DataFusion aggregate, which can spill.
use super::{
    QueryPool,
    checked::{CheckedSum, is_sum, out_of_range},
    early_groups::few_groups,
    exec::with_children,
};
use ::datafusion::{
    arrow::compute::cast,
    common::{
        DataFusionError, Result, exec_datafusion_err, exec_err,
        runtime::JoinSet,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{
        TaskContext,
        memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation},
    },
    functions_aggregate::{
        average::Avg,
        count::Count,
        min_max::{Max, Min},
        stddev::{Stddev, StddevPop},
        variance::{VariancePopulation, VarianceSample},
    },
    physical_expr::{PhysicalExpr, expressions::CastExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        PlanProperties, SendableRecordBatchStream,
        aggregates::{AggregateExec, AggregateMode, GroupClusteringMode},
        metrics::{BaselineMetrics, Count as Counter, ExecutionPlanMetricsSet, MetricBuilder},
        metrics::{MetricsSet, Time},
        repartition::RepartitionExec,
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, Date32Array, Decimal128Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, RecordBatch, RecordBatchOptions, StringViewArray,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type},
};
use arrow_buffer::{Buffer, NullBuffer};
use arrow_schema::{DataType, SchemaRef};
use futures::{
    FutureExt, StreamExt, TryFutureExt, TryStreamExt,
    future::{BoxFuture, Shared},
};
use keys::{Arena, Keys, Layout};
use std::{
    fmt,
    ops::{Deref, Range},
    sync::{Arc, Mutex, Weak},
};
use text::{Pinned, Text};

mod keys;
mod text;

/// Partial groups collected before they are scattered.
const BLOCK: usize = 1 << 16;
/// The same when their strings, which are wider than other states, would not fit
/// the cache and hardly any key repeats.
const TEXT_BLOCK: usize = 1 << 14;
/// Blocks of [`BLOCK`] after which a task looks for keys that repeat across them.
const COMPACT: usize = 16;
/// Recent keys one task finds again, as a power of two: 16 bytes each.
const RECENT_BITS: u32 = 12;
/// At most, for keys that repeat but miss the recent ones.
const MAX_RECENT_BITS: u32 = 16;
/// Parts over all output partitions: 15M groups leave 30K per part.
const SPLITS: usize = 512;
/// The largest sum of magnitudes one partial group may take.
const HEADROOM: u128 = 1 << 62;
const EMPTY: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Count,
    /// Exact over decimals of at most 18 digits.
    Sum,
    /// Int64, wrapping like DataFusion.
    WrappingSum,
    /// Int64, exact, and an error if the total does not fit.
    CheckedSum,
    /// Float64, whose word has the bits.
    FloatSum,
    /// What the variance of Float64 needs, in [`States::moments`].
    Moments,
    Min,
    Max,
    /// The least string, in [`States::texts`].
    Least,
    /// The same of the greatest.
    Greatest,
}

impl Kind {
    fn is_text(self) -> bool {
        matches!(self, Self::Least | Self::Greatest)
    }
}

/// A state and how its value is computed.
#[derive(Clone, Debug)]
struct Aggregate {
    kind: Kind,
    /// `None` counts rows.
    arg: Option<Arc<dyn PhysicalExpr>>,
    output: DataType,
}

/// What an output column is made of.
#[derive(Clone, Copy, Debug)]
enum Output {
    Aggregate(usize),
    /// The mean of integers, from their sum and their count.
    Mean(usize, usize),
    /// The same of Float64.
    FloatMean(usize, usize),
    /// The same of decimals, cut off after so many more digits.
    DecimalMean(usize, usize, u32),
    Spread {
        moments: usize,
        /// Of a sample, or else of all there is.
        sample: bool,
        /// The standard deviation, or else the variance.
        root: bool,
    },
}

#[derive(Debug)]
struct Aggregates {
    states: Vec<Aggregate>,
    outputs: Vec<Output>,
}

/// An integer that fits a word, as MIN/MAX arguments must.
fn word_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => true,
        DataType::Date32 => true,
        DataType::Decimal128(precision, _) => *precision <= 18,
        _ => false,
    }
}

/// The values of `array` as words; a NULL's word is unspecified but cannot
/// fail.
fn words(array: &dyn Array, out: &mut Vec<i64>) -> Result<()> {
    fn extend<T: ArrowPrimitiveType<Native: Into<i64>>>(array: &dyn Array, out: &mut Vec<i64>) {
        let values = array.as_primitive::<T>().values();
        out.extend(values.iter().map(|&v| v.into()));
    }
    out.clear();
    match array.data_type() {
        DataType::Int8 => extend::<Int8Type>(array, out),
        DataType::Int16 => extend::<Int16Type>(array, out),
        DataType::Int32 => extend::<Int32Type>(array, out),
        DataType::Date32 => extend::<Date32Type>(array, out),
        DataType::Int64 => out.extend_from_slice(array.as_primitive::<Int64Type>().values()),
        DataType::Float64 => {
            let values = array.as_primitive::<Float64Type>().values();
            out.extend(values.iter().map(|v| v.to_bits() as i64));
        }
        DataType::Decimal128(..) => {
            let values = array.as_primitive::<Decimal128Type>().values();
            out.extend(values.iter().map(|&v| v as i64));
            let wide = |(&v, &w): (&i128, &i64)| v != i128::from(w);
            // A fold without an exit vectorizes.
            let any = values
                .iter()
                .zip(&*out)
                .fold(false, |any, pair| any | wide(pair));
            if any {
                let valid = |i: usize| array.is_valid(i);
                if (0..values.len()).any(|i| valid(i) && wide((&values[i], &out[i]))) {
                    return exec_err!("decimal value exceeds its {} precision", array.data_type());
                }
            }
        }
        other => return exec_err!("unexpected radix aggregate input {other}"),
    }
    Ok(())
}

/// `words` as an array of `data_type`.
pub(super) fn array(
    data_type: &DataType,
    words: Vec<i64>,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    Ok(match data_type {
        DataType::Int64 => Arc::new(Int64Array::try_new(words.into(), nulls)?),
        DataType::Float64 => {
            let values: Vec<f64> = words.iter().map(|&v| float(v)).collect();
            Arc::new(Float64Array::try_new(values.into(), nulls)?)
        }
        DataType::Int8 => {
            let values: Vec<i8> = words.iter().map(|&v| v as i8).collect();
            Arc::new(Int8Array::try_new(values.into(), nulls)?)
        }
        DataType::Int16 => {
            let values: Vec<i16> = words.iter().map(|&v| v as i16).collect();
            Arc::new(Int16Array::try_new(values.into(), nulls)?)
        }
        DataType::Int32 => {
            let values: Vec<i32> = words.iter().map(|&v| v as i32).collect();
            Arc::new(Int32Array::try_new(values.into(), nulls)?)
        }
        DataType::Date32 => {
            let values: Vec<i32> = words.iter().map(|&v| v as i32).collect();
            Arc::new(Date32Array::try_new(values.into(), nulls)?)
        }
        DataType::Decimal128(..) => {
            let values: Vec<i128> = words.iter().map(|&v| i128::from(v)).collect();
            Arc::new(
                Decimal128Array::try_new(values.into(), nulls)?.with_data_type(data_type.clone()),
            )
        }
        other => return exec_err!("unexpected radix aggregate output {other}"),
    })
}

fn float(word: i64) -> f64 {
    f64::from_bits(word as u64)
}

/// What some values leave for their variance, by Welford's method as in
/// DataFusion.
#[derive(Clone, Copy, Default)]
struct Moments {
    count: f64,
    mean: f64,
    /// The sum of the squared distances from the mean.
    squares: f64,
}

impl Moments {
    fn add(&mut self, value: f64) {
        let distance = value - self.mean;
        self.count += 1.0;
        self.mean += distance / self.count;
        self.squares += distance * (value - self.mean);
    }

    fn merge(&mut self, other: &Self) {
        if self.count == 0.0 || other.count == 0.0 {
            if self.count == 0.0 {
                *self = *other;
            }
            return;
        }
        let count = self.count + other.count;
        let distance = self.mean - other.mean;
        self.mean = self.mean * self.count / count + other.mean * other.count / count;
        self.squares += other.squares + distance * distance * self.count * other.count / count;
        self.count = count;
    }

    /// NULL without enough values.
    fn spread(&self, sample: bool, root: bool) -> Option<f64> {
        let count = self.count - f64::from(u8::from(sample));
        let variance = self.squares / count;
        (count > 0.0).then(|| if root { variance.sqrt() } else { variance })
    }
}

/// Whether each group saw a non-NULL argument; `None`: all did.
type Seen = Option<Vec<bool>>;

/// One aggregate's partial states.
#[derive(Default)]
struct States {
    words: Vec<i64>,
    /// How often each checked sum's word wrapped around upwards, if any did.
    high: Option<Vec<i64>>,
    seen: Seen,
    /// Instead of the others, for [`Kind::Moments`].
    moments: Vec<Moments>,
    /// The same for strings.
    texts: Vec<Text>,
}

/// Partial groups ordered by part.
struct Block<const N: usize> {
    keys: Vec<[u64; N]>,
    states: Vec<States>,
    /// Where each part starts, then the total.
    offsets: Vec<u32>,
    /// The NULL group, see [`Keys::nulls`].
    null: Option<u32>,
    /// Bound on the magnitude of any exact sum.
    used: u128,
}

/// What one input partition left.
struct Partial<const N: usize> {
    blocks: Vec<Block<N>>,
    /// The long strings of its keys.
    buffers: Vec<Buffer>,
    _reservation: MemoryReservation,
}

#[derive(Clone, Copy)]
struct Recent {
    hash: u64,
    group: u32,
}

/// Groups up to which DataFusion's two phases are faster, from here to twice as
/// many with more rows. On an Apple M1, the mean of doubles over 6M rows took
/// 31 ms here and 22 ms there with 50,000 groups, and 33 ms and 36 ms with
/// 70,000. Over 900,000 rows, both took 10 ms with 33,000. No more than that
/// for strings: often most rows have the same one, such as the empty one, and
/// samples then show far fewer groups than there are.
const FEW_GROUPS: f64 = (1 << 15) as f64;
/// Rows for each of them, between those two.
const FEW_ROWS: f64 = 96.0;
const NONE: Recent = Recent {
    hash: 0,
    group: EMPTY,
};

/// Aggregates one input partition into [`Block`]s.
struct Builder<'a, const N: usize> {
    layout: &'a Layout,
    aggregates: &'a [Aggregate],
    partitions: usize,
    recent: Vec<Recent>,
    keys: Vec<[u64; N]>,
    /// The part of every key, when its hash is at hand.
    parts: Vec<u32>,
    arena: Arena,
    /// The strings of the open block's states.
    pinned: Pinned,
    null: Option<u32>,
    states: Vec<States>,
    /// Bound on the magnitude of any exact sum in the open block.
    used: u128,
    groups: Vec<u32>,
    blocks: Vec<Block<N>>,
    /// Partial groups from which to close a block.
    block: usize,
    /// The blocks at which to look for repeated keys next.
    compact_at: usize,
    merger: Merger,
}

/// One batch's argument of one aggregate.
struct Argument {
    words: Vec<i64>,
    /// Instead of the words, for strings.
    text: Option<StringViewArray>,
    nulls: Option<NullBuffer>,
    /// The largest magnitude, for an exact sum.
    largest: u64,
}

/// The part of a key, by its hash in DataFusion's repartition.
#[inline]
fn part(hash: u64, partitions: u64, splits: u32) -> u32 {
    (hash % partitions) as u32 * splits + (hash >> 40) as u32 % splits
}

impl<'a, const N: usize> Builder<'a, N> {
    fn new(layout: &'a Layout, aggregates: &'a [Aggregate], partitions: usize) -> Self {
        Self {
            layout,
            aggregates,
            partitions,
            recent: vec![NONE; 1 << RECENT_BITS],
            keys: vec![],
            parts: vec![],
            arena: Arena::default(),
            pinned: Pinned::default(),
            null: None,
            states: aggregates.iter().map(|_| States::default()).collect(),
            used: 0,
            groups: vec![],
            blocks: vec![],
            compact_at: COMPACT,
            block: BLOCK,
            merger: Merger::default(),
        }
    }

    fn push(&mut self, keys: &Keys<N>, arguments: &[Argument], rows: Range<usize>) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let largest = arguments.iter().map(|a| a.largest).max().unwrap_or(0);
        let need = u128::from(largest) * rows.len() as u128;
        if rows.len() > 1 && (need > HEADROOM || rows.len() > self.block) {
            let middle = rows.start + rows.len() / 2;
            self.push(keys, arguments, rows.start..middle)?;
            return self.push(keys, arguments, middle..rows.end);
        }
        if self.keys.len() + rows.len() > self.block || self.used + need > HEADROOM {
            self.flush()?;
        }
        self.used += need;
        self.assign(keys, rows.clone());
        for (i, ((aggregate, states), argument)) in
            (self.aggregates.iter().zip(&mut self.states).zip(arguments)).enumerate()
        {
            let nulls = argument
                .nulls
                .as_ref()
                .map(|n| n.slice(rows.start, rows.len()));
            if let Some(text) = &argument.text {
                let greatest = aggregate.kind == Kind::Greatest;
                states.texts.resize(self.keys.len(), Text::none(greatest));
                self.pinned.update(
                    i,
                    greatest,
                    &mut states.texts,
                    &self.groups,
                    &text.slice(rows.start, rows.len()),
                    nulls.as_ref(),
                );
                continue;
            }
            let words = if aggregate.arg.is_some() && aggregate.kind != Kind::Count {
                &argument.words[rows.clone()]
            } else {
                &[]
            };
            states.update(
                aggregate.kind,
                &self.groups,
                self.keys.len(),
                words,
                nulls.as_ref(),
            );
        }
        Ok(())
    }

    /// The partial group of every key, in `self.groups`.
    fn assign(&mut self, keys: &Keys<N>, rows: Range<usize>) {
        self.groups.clear();
        let text = self.layout.has_text::<N>();
        let (partitions, splits) = (self.partitions as u64, splits(self.partitions) as u32);
        let shift = 64 - self.recent.len().trailing_zeros();
        let nulls = keys.nulls.as_ref();
        for i in rows {
            if nulls.is_some_and(|n| n.is_null(i)) {
                let group = *self.null.get_or_insert_with(|| {
                    self.parts.push(part(keys.hashes[i], partitions, splits));
                    self.keys.push([0; N]);
                    self.keys.len() as u32 - 1
                });
                self.groups.push(group);
                continue;
            }
            let hash = self.layout.hash(&keys.rows[i]);
            let recent = &mut self.recent[(hash >> shift) as usize];
            let found = recent.hash == hash
                && recent.group != EMPTY
                // Keys of one word have their own hash.
                && (N == 1
                    || self.layout.found(keys, i, &self.keys[recent.group as usize], &self.arena));
            if !found {
                *recent = Recent {
                    hash,
                    group: self.keys.len() as u32,
                };
                self.parts.push(part(keys.hashes[i], partitions, splits));
                if text {
                    self.keys.push(self.layout.keep(keys, i, &mut self.arena));
                } else {
                    self.keys.push(keys.rows[i]);
                }
            }
            self.groups.push(recent.group);
        }
    }

    /// Scatter the open block by part.
    fn flush(&mut self) -> Result<()> {
        let n = self.keys.len();
        let used = std::mem::take(&mut self.used);
        if n == 0 {
            return Ok(());
        }
        let splits = splits(self.partitions);
        let mut offsets = vec![0u32; self.partitions * splits + 1];
        for &p in &self.parts {
            offsets[p as usize + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut next = offsets.clone();
        let targets: Vec<u32> = self
            .parts
            .iter()
            .map(|&p| {
                let at = next[p as usize];
                next[p as usize] += 1;
                at
            })
            .collect();
        let states = self
            .states
            .iter_mut()
            .map(|s| {
                // Before they are scattered: the strings of an open block do not
                // fit the caches, and are read in their order this way.
                self.pinned.keep(&mut s.texts, &mut self.arena);
                let texts = match s.texts.first() {
                    Some(&any) => scatter(&s.texts, &targets, any),
                    None => vec![],
                };
                let states = States {
                    texts,
                    words: scatter(&s.words, &targets, 0),
                    high: s.high.take().map(|high| scatter(&high, &targets, 0)),
                    seen: s.seen.take().map(|seen| scatter(&seen, &targets, false)),
                    moments: scatter(&s.moments, &targets, Moments::default()),
                };
                s.words.clear();
                s.moments.clear();
                s.texts.clear();
                states
            })
            .collect();
        self.pinned.clear();
        self.blocks.push(Block {
            keys: scatter(&self.keys, &targets, [0; N]),
            states,
            offsets,
            null: self.null.take().map(|null| targets[null as usize]),
            used,
        });
        self.keys.clear();
        self.parts.clear();
        self.recent.fill(NONE);
        if self.blocks.len() == 1 {
            self.resize_recent();
        }
        if self.blocks.len() >= self.compact_at {
            self.compact();
        }
        Ok(())
    }

    /// Make the recent keys fit the distinct keys of the first block, when
    /// fewer than a quarter of its partial groups. More of them only miss
    /// the recent ones; a larger table is slower to fill. Blocks with strings
    /// are then smaller.
    fn resize_recent(&mut self) {
        let parts = self.partitions * splits(self.partitions);
        let block = &self.blocks[0];
        let (mut partial, mut distinct) = (0, 0);
        let step = parts.div_ceil(8);
        for part in (0..parts).step_by(step) {
            let slices = slices([(block, 0)], part);
            partial += slices.iter().map(|s| s.rows.len()).sum::<usize>();
            distinct += (self.merger)
                .keys(self.layout, &slices, self.arena.chunks())
                .0
                .len();
        }
        let distinct = distinct * step;
        if partial == 0 || distinct * 4 > partial * step {
            if self.aggregates.iter().any(|a| a.kind.is_text()) {
                self.block = TEXT_BLOCK;
                self.compact_at = COMPACT * BLOCK / TEXT_BLOCK;
            }
            return;
        }
        let bits = (distinct * 2).next_power_of_two().trailing_zeros();
        let bits = bits.clamp(RECENT_BITS, MAX_RECENT_BITS);
        if bits > self.recent.len().trailing_zeros() {
            self.recent = vec![NONE; 1 << bits];
        }
    }

    /// Merge the blocks into one when that at least halves them.
    fn compact(&mut self) {
        let parts = self.partitions * splits(self.partitions);
        let used: u128 = self.blocks.iter().map(|b| b.used).sum();
        let (mut partial, mut groups) = (0, 0);
        for part in (0..parts).step_by(parts.div_ceil(4)) {
            let slices = slices(self.blocks.iter().map(|b| (b, 0)), part);
            partial += slices.iter().map(|s| s.rows.len()).sum::<usize>();
            let keys = (self.merger).keys(self.layout, &slices, self.arena.chunks());
            groups += keys.0.len();
        }
        // The merged sums must still fit their words.
        if groups * 2 > partial || used > HEADROOM {
            self.compact_at = self.blocks.len() * 2;
            return;
        }
        let mut merged = Block {
            keys: vec![],
            states: self.states.iter().map(|_| States::default()).collect(),
            offsets: vec![0],
            null: None,
            used,
        };
        let mut arena = Arena::default();
        for part in 0..parts {
            let slices = slices(self.blocks.iter().map(|b| (b, 0)), part);
            let (mut keys, null) = (self.merger).keys(self.layout, &slices, self.arena.chunks());
            if self.layout.texts() > 0 {
                for key in &mut keys {
                    self.layout.relocate(key, &self.arena, &mut arena);
                }
            }
            let before = merged.keys.len();
            merged.null = merged.null.or(null.map(|null| before as u32 + null));
            merged.keys.extend(&keys);
            for (i, aggregate) in self.aggregates.iter().enumerate() {
                let parts = self.merger.states(&slices, i);
                let states = &mut merged.states[i];
                if aggregate.kind.is_text() {
                    let from = self.arena.chunks();
                    let mut texts = merge_texts(aggregate.kind, &slices, parts, keys.len(), from);
                    text::relocate(&mut texts, &self.arena, &mut arena);
                    states.texts.extend(texts);
                    continue;
                }
                if aggregate.kind == Kind::Moments {
                    states.moments.extend(merge_moments(parts, keys.len()));
                    continue;
                }
                let seen = if aggregate.kind == Kind::CheckedSum {
                    let (sums, seen) = merge_sums(parts, keys.len());
                    states.words.extend(sums.iter().map(|&sum| sum as i64));
                    let high = |sum: &i128| ((sum - i128::from(*sum as i64)) >> 64) as i64;
                    if states.high.is_some() || sums.iter().any(|sum| high(sum) != 0) {
                        let all = states.high.get_or_insert_with(|| vec![0; before]);
                        all.extend(sums.iter().map(high));
                    }
                    seen
                } else {
                    let (words, seen) = merge_words(aggregate.kind, parts, keys.len());
                    states.words.extend(words);
                    seen
                };
                if let Some(seen) = seen {
                    let all = states.seen.get_or_insert_with(|| vec![true; before]);
                    all.extend(seen);
                } else if let Some(all) = &mut states.seen {
                    all.resize(before + keys.len(), true);
                }
            }
            merged.offsets.push(merged.keys.len() as u32);
        }
        self.blocks = vec![merged];
        self.arena = arena;
        self.compact_at = COMPACT * BLOCK / self.block;
    }
}

/// Parts per output partition.
fn splits(partitions: usize) -> usize {
    (SPLITS / partitions).max(1)
}

fn scatter<T: Copy>(values: &[T], targets: &[u32], zero: T) -> Vec<T> {
    let mut out = vec![zero; values.len()];
    for (&v, &t) in values.iter().zip(targets) {
        out[t as usize] = v;
    }
    out
}

impl States {
    /// Add one row per entry of `groups`, whose count of groups is now
    /// `total`.
    fn update(
        &mut self,
        kind: Kind,
        groups: &[u32],
        total: usize,
        words: &[i64],
        nulls: Option<&NullBuffer>,
    ) {
        if kind == Kind::Moments {
            self.moments.resize(total, Moments::default());
            let rows = groups.iter().zip(words);
            let mut add = |(&g, &v)| self.moments[g as usize].add(float(v));
            match nulls {
                None => rows.for_each(add),
                Some(nulls) => {
                    let rows = rows.zip(nulls).filter(|(_, valid)| *valid);
                    rows.for_each(|(row, _)| add(row));
                }
            }
            return;
        }
        let before = self.words.len();
        self.words.resize(total, initial(kind));
        if let Some(high) = &mut self.high {
            high.resize(total, 0);
        }
        if kind == Kind::Count {
            match nulls {
                None => groups.iter().for_each(|&g| self.words[g as usize] += 1),
                Some(nulls) => {
                    for (&g, valid) in groups.iter().zip(nulls) {
                        self.words[g as usize] += i64::from(valid);
                    }
                }
            }
            return;
        }
        if nulls.is_some() && self.seen.is_none() {
            // Every group so far was started by a row that counts.
            self.seen = Some(vec![true; before]);
        }
        if let Some(seen) = &mut self.seen {
            seen.resize(total, false);
            match nulls {
                None => groups.iter().for_each(|&g| seen[g as usize] = true),
                Some(nulls) => {
                    for (&g, valid) in groups.iter().zip(nulls) {
                        seen[g as usize] |= valid;
                    }
                }
            }
        }
        let states = &mut self.words[..];
        if kind == Kind::CheckedSum {
            let high = &mut self.high;
            let mut add = |g: u32, v: i64| {
                let s = &mut states[g as usize];
                let (sum, over) = s.overflowing_add(v);
                *s = sum;
                if over {
                    high.get_or_insert_with(|| vec![0; total])[g as usize] += v.signum();
                }
            };
            let rows = groups.iter().zip(words);
            match nulls {
                None => rows.for_each(|(&g, &v)| add(g, v)),
                Some(nulls) => rows
                    .zip(nulls)
                    .filter(|(_, valid)| *valid)
                    .for_each(|((&g, &v), _)| add(g, v)),
            }
            return;
        }
        match nulls {
            None => {
                let rows = groups.iter().zip(words);
                match kind {
                    Kind::Min => rows.for_each(|(&g, &v)| {
                        let s = &mut states[g as usize];
                        *s = (*s).min(v);
                    }),
                    Kind::Max => rows.for_each(|(&g, &v)| {
                        let s = &mut states[g as usize];
                        *s = (*s).max(v);
                    }),
                    Kind::FloatSum => rows.for_each(|(&g, &v)| {
                        let s = &mut states[g as usize];
                        *s = combine(kind, *s, v);
                    }),
                    _ => rows.for_each(|(&g, &v)| {
                        let s = &mut states[g as usize];
                        *s = s.wrapping_add(v);
                    }),
                }
            }
            Some(nulls) => {
                for ((&g, &v), valid) in groups.iter().zip(words).zip(nulls) {
                    if valid {
                        let s = &mut states[g as usize];
                        *s = combine(kind, *s, v);
                    }
                }
            }
        }
    }
}

fn initial(kind: Kind) -> i64 {
    match kind {
        Kind::Min => i64::MAX,
        Kind::Max => i64::MIN,
        _ => 0,
    }
}

fn combine(kind: Kind, a: i64, b: i64) -> i64 {
    match kind {
        Kind::Min => a.min(b),
        Kind::Max => a.max(b),
        Kind::FloatSum => (float(a) + float(b)).to_bits() as i64,
        _ => a.wrapping_add(b),
    }
}

/// Merges parts, one at a time.
#[derive(Default)]
struct Merger {
    /// Group numbers by key, open addressed.
    table: Vec<u32>,
    groups: Vec<u32>,
}

/// The rows of one part in one block, whose strings' buffers come after `base`
/// others.
struct Slice<'a, const N: usize> {
    block: &'a Block<N>,
    rows: Range<usize>,
    base: u32,
}

fn slices<'a, const N: usize>(
    blocks: impl IntoIterator<Item = (&'a Block<N>, u32)>,
    part: usize,
) -> Vec<Slice<'a, N>> {
    blocks
        .into_iter()
        .map(|(block, base)| Slice {
            block,
            rows: block.offsets[part] as usize..block.offsets[part + 1] as usize,
            base,
        })
        .filter(|s| !s.rows.is_empty())
        .collect()
}

/// What all input partitions left, whatever the length of the keys.
trait Parts: Send + Sync {
    /// Part `part` as one output batch.
    fn merge(
        &self,
        merger: &mut Merger,
        part: usize,
        aggregates: &Aggregates,
        schema: &SchemaRef,
    ) -> Result<Option<RecordBatch>>;
}

struct Partials<const N: usize> {
    layout: Arc<Layout>,
    partials: Vec<Partial<N>>,
    /// The buffers of all partials.
    buffers: Arc<[Buffer]>,
}

impl<const N: usize> Parts for Partials<N> {
    fn merge(
        &self,
        merger: &mut Merger,
        part: usize,
        aggregates: &Aggregates,
        schema: &SchemaRef,
    ) -> Result<Option<RecordBatch>> {
        let mut base = 0;
        let blocks = self.partials.iter().flat_map(|p| {
            let start = base;
            base += p.buffers.len() as u32;
            p.blocks.iter().map(move |b| (b, start))
        });
        let slices = slices(blocks, part);
        let (keys, null) = merger.keys(&self.layout, &slices, &self.buffers);
        let total = keys.len();
        if total == 0 {
            return Ok(None);
        }
        let mut columns = self.layout.decode(keys, null, &self.buffers)?;
        let words = |i: usize| {
            let kind = aggregates.states[i].kind;
            merge_words(kind, merger.states(&slices, i), total).0
        };
        let means = |means: Vec<f64>, counts: &[i64]| -> ArrayRef {
            Arc::new(Float64Array::new(means.into(), counted(counts)))
        };
        for output in &aggregates.outputs {
            columns.push(match *output {
                Output::Aggregate(i) if aggregates.states[i].kind.is_text() => {
                    let Aggregate { kind, output, .. } = &aggregates.states[i];
                    let states = merger.states(&slices, i);
                    let texts = merge_texts(*kind, &slices, states, total, &self.buffers);
                    let texts = text::array(&texts, &self.buffers);
                    match output {
                        DataType::Utf8View => texts,
                        _ => cast(&texts, output)?,
                    }
                }
                Output::Aggregate(i) => {
                    merge_states(&aggregates.states[i], || merger.states(&slices, i), total)?
                }
                Output::Mean(sum, count) => {
                    let (sums, counts) = (words(sum), words(count));
                    // Exact while a sum stays below 2^53, like DataFusion's.
                    let rows = sums.iter().zip(&counts);
                    means(rows.map(|(&s, &n)| s as f64 / n as f64).collect(), &counts)
                }
                Output::FloatMean(sum, count) => {
                    let (sums, counts) = (words(sum), words(count));
                    let rows = sums.iter().zip(&counts);
                    means(rows.map(|(&s, &n)| float(s) / n as f64).collect(), &counts)
                }
                Output::DecimalMean(sum, count, digits) => {
                    let (sums, _) = merge_sums(merger.states(&slices, sum), total);
                    let counts = words(count);
                    // Neither the product nor the mean can be too large: the sum
                    // is one of 18 digits for each of far fewer than 10^16 rows.
                    let rows = sums.iter().zip(&counts);
                    let scale = 10i128.pow(digits);
                    let means = rows.map(|(&s, &n)| s * scale / i128::from(n.max(1)));
                    let means = Decimal128Array::new(means.collect(), counted(&counts));
                    let output = &aggregates.states[sum].output;
                    Arc::new(means.with_data_type(output.clone()))
                }
                Output::Spread {
                    moments,
                    sample,
                    root,
                } => {
                    let groups = merge_moments(merger.states(&slices, moments), total);
                    let spreads = groups.iter().map(|group| group.spread(sample, root));
                    Arc::new(spreads.collect::<Float64Array>())
                }
            });
        }
        let options = RecordBatchOptions::new().with_row_count(Some(total));
        Ok(Some(RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &options,
        )?))
    }
}

impl Merger {
    /// The distinct keys of one part and the NULL group, if any; leaves the
    /// group of every partial group in `self.groups`.
    fn keys<const N: usize, B: Deref<Target = [u8]>>(
        &mut self,
        layout: &Layout,
        slices: &[Slice<N>],
        buffers: &[B],
    ) -> (Vec<[u64; N]>, Option<u32>) {
        let rows: usize = slices.iter().map(|s| s.rows.len()).sum();
        let capacity = (rows * 2).next_power_of_two().max(2);
        let shift = 64 - capacity.trailing_zeros();
        self.table.clear();
        self.table.resize(capacity, EMPTY);
        self.groups.clear();
        let mut keys: Vec<[u64; N]> = Vec::with_capacity(rows);
        let mut null = None;
        for slice in slices {
            let null_at = slice.block.null.map(|n| n as usize);
            for i in slice.rows.clone() {
                if null_at == Some(i) {
                    let group = *null.get_or_insert_with(|| {
                        keys.push([0; N]);
                        keys.len() as u32 - 1
                    });
                    self.groups.push(group);
                    continue;
                }
                let key = layout.rebase(&slice.block.keys[i], slice.base);
                let mut slot = (layout.hash(&key) >> shift) as usize;
                let group = loop {
                    let group = self.table[slot];
                    if group == EMPTY {
                        self.table[slot] = keys.len() as u32;
                        keys.push(key);
                        break keys.len() as u32 - 1;
                    }
                    if layout.equal(&keys[group as usize], &key, buffers) {
                        break group;
                    }
                    slot = (slot + 1) & (capacity - 1);
                };
                self.groups.push(group);
            }
        }
        (keys, null)
    }

    /// Aggregate `i`'s states in each slice, with the groups [`Self::keys`]
    /// gave them.
    fn states<'a, const N: usize>(
        &'a self,
        slices: &'a [Slice<'a, N>],
        i: usize,
    ) -> impl Iterator<Item = (&'a States, Range<usize>, &'a [u32])> {
        let mut at = 0;
        slices.iter().map(move |s| {
            let groups = &self.groups[at..at + s.rows.len()];
            at += s.rows.len();
            (&s.block.states[i], s.rows.clone(), groups)
        })
    }
}

/// The states of `total` groups as words, and which saw a non-NULL argument
/// when some partial group did not.
fn merge_words<'a>(
    kind: Kind,
    parts: impl Iterator<Item = (&'a States, Range<usize>, &'a [u32])>,
    total: usize,
) -> (Vec<i64>, Seen) {
    let mut values = vec![initial(kind); total];
    let mut seen = Merge::new(total);
    for (states, range, groups) in parts {
        for (&g, &v) in groups.iter().zip(&states.words[range.clone()]) {
            let s = &mut values[g as usize];
            *s = combine(kind, *s, v);
        }
        seen.add(states, range, groups);
    }
    (values, seen.finish())
}

/// The least or greatest strings of `total` groups, over `buffers`.
fn merge_texts<'a, const N: usize, B: Deref<Target = [u8]>>(
    kind: Kind,
    slices: &'a [Slice<'a, N>],
    parts: impl Iterator<Item = (&'a States, Range<usize>, &'a [u32])>,
    total: usize,
    buffers: &[B],
) -> Vec<Text> {
    let parts = (slices.iter().zip(parts))
        .map(|(slice, (states, range, groups))| (&states.texts[range], groups, slice.base));
    text::merge(kind == Kind::Greatest, parts, total, buffers)
}

fn merge_moments<'a>(
    parts: impl Iterator<Item = (&'a States, Range<usize>, &'a [u32])>,
    total: usize,
) -> Vec<Moments> {
    let mut moments = vec![Moments::default(); total];
    for (states, range, groups) in parts {
        for (&g, other) in groups.iter().zip(&states.moments[range]) {
            moments[g as usize].merge(other);
        }
    }
    moments
}

/// NULL for the groups without a value.
fn counted(counts: &[i64]) -> Option<NullBuffer> {
    let nulls: NullBuffer = counts.iter().map(|&n| n > 0).collect();
    Some(nulls).filter(|n| n.null_count() > 0)
}

/// [`merge_words`] of exact sums.
fn merge_sums<'a>(
    parts: impl Iterator<Item = (&'a States, Range<usize>, &'a [u32])>,
    total: usize,
) -> (Vec<i128>, Seen) {
    let mut sums = vec![0i128; total];
    let mut seen = Merge::new(total);
    for (states, range, groups) in parts {
        for (&g, &v) in groups.iter().zip(&states.words[range.clone()]) {
            sums[g as usize] += i128::from(v);
        }
        if let Some(high) = &states.high {
            for (&g, &v) in groups.iter().zip(&high[range.clone()]) {
                sums[g as usize] += i128::from(v) << 64;
            }
        }
        seen.add(states, range, groups);
    }
    (sums, seen.finish())
}

/// Merges [`States::seen`].
struct Merge {
    seen: Vec<bool>,
    missing: bool,
}

impl Merge {
    fn new(total: usize) -> Self {
        Self {
            seen: vec![false; total],
            missing: false,
        }
    }
    fn add(&mut self, states: &States, range: Range<usize>, groups: &[u32]) {
        match &states.seen {
            None => groups.iter().for_each(|&g| self.seen[g as usize] = true),
            Some(partial) => {
                for (&g, &valid) in groups.iter().zip(&partial[range]) {
                    self.seen[g as usize] |= valid;
                    self.missing |= !valid;
                }
            }
        }
    }
    fn finish(self) -> Seen {
        self.missing.then_some(self.seen)
    }
}

/// The final values of one aggregate over `total` groups.
fn merge_states<'a, I>(
    aggregate: &Aggregate,
    parts: impl Fn() -> I,
    total: usize,
) -> Result<ArrayRef>
where
    I: Iterator<Item = (&'a States, Range<usize>, &'a [u32])>,
{
    let nulls = |seen: Seen| seen.map(NullBuffer::from).filter(|n| n.null_count() > 0);
    if aggregate.kind == Kind::CheckedSum {
        let (sums, seen) = merge_sums(parts(), total);
        let words = (sums.iter())
            .map(|&s| i64::try_from(s).map_err(|_| out_of_range(s, &aggregate.output)))
            .collect::<Result<_>>()?;
        return array(&aggregate.output, words, nulls(seen));
    }
    if aggregate.kind != Kind::Sum {
        let (values, seen) = merge_words(aggregate.kind, parts(), total);
        return array(&aggregate.output, values, nulls(seen));
    }
    // The total of exact sums may need more than a word.
    let (sums, seen) = merge_sums(parts(), total);
    let sums = Decimal128Array::try_new(sums.into(), nulls(seen))?;
    Ok(Arc::new(sums.with_data_type(aggregate.output.clone())))
}

type Merging = Shared<BoxFuture<'static, Result<Arc<dyn Parts>, Arc<DataFusionError>>>>;

/// One execution of the first step, which every output partition awaits.
struct Round {
    task: Weak<TaskContext>,
    opened: Vec<bool>,
    partials: Merging,
}

/// See the module documentation.
pub(crate) struct RadixAggregateExec {
    /// The DataFusion aggregate it replaces, over the same input.
    source: Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    layout: Arc<Layout>,
    aggregates: Arc<Aggregates>,
    /// Bound on the bytes the first step may hold; `None` when unknown.
    bytes: Option<u64>,
    /// Estimate of them.
    likely: Option<f64>,
    rounds: Mutex<Vec<Round>>,
    metrics: ExecutionPlanMetricsSet,
}

/// The partial aggregate below `last`'s hash repartition.
pub(super) fn partial(last: &AggregateExec) -> Option<&AggregateExec> {
    let exchange = last.input().downcast_ref::<RepartitionExec>()?;
    if !matches!(exchange.partitioning(), Partitioning::Hash(..)) || exchange.preserve_order() {
        return None;
    }
    let partial = exchange.input().downcast_ref::<AggregateExec>()?;
    (*partial.mode() == AggregateMode::Partial
        && *partial.group_clustering_mode() == GroupClusteringMode::None)
        .then_some(partial)
}

impl RadixAggregateExec {
    /// `plan` as one radix aggregate, when it has the supported shape.
    pub(crate) fn try_new(plan: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Option<Self> {
        let last = plan.downcast_ref::<AggregateExec>()?;
        if *last.mode() != AggregateMode::FinalPartitioned {
            return None;
        }
        let first = partial(last)?;
        let group = first.group_expr();
        if group.expr().is_empty()
            || !group.null_expr().is_empty()
            || group.groups().len() > 1
            || [last, first].iter().any(|a| {
                a.limit_options().is_some() || !a.dynamic_expressions_produced().is_empty()
            })
            || first.aggr_expr() != last.aggr_expr()
            || first.filter_expr().iter().any(Option::is_some)
        {
            return None;
        }
        let schema = first.input_schema();
        let keys: Vec<_> = group.expr().iter().map(|(key, _)| key.clone()).collect();
        let types = keys
            .iter()
            .map(|k| Ok((k.data_type(&schema)?, k.nullable(&schema)?)))
            .collect::<Result<Vec<_>>>()
            .ok()?;
        let layout = Layout::new(types)?;
        let mut states = vec![];
        let outputs = first
            .aggr_expr()
            .iter()
            .map(|a| {
                if a.is_distinct() || !a.order_bys().is_empty() || a.ignore_nulls() {
                    return None;
                }
                let udf = a.fun().inner();
                let args = a.expressions();
                let [arg] = &args[..] else {
                    return None;
                };
                let output = a.field().data_type().clone();
                let input = arg.data_type(&schema).ok()?;
                let mut add = |kind, arg: Option<&Arc<dyn PhysicalExpr>>, output| {
                    let same = |s: &Aggregate| {
                        s.kind == kind && s.arg.as_ref() == arg && s.output == output
                    };
                    if let Some(known) = states.iter().position(same) {
                        return known;
                    }
                    states.push(Aggregate {
                        kind,
                        arg: arg.cloned(),
                        output,
                    });
                    states.len() - 1
                };
                let floats = (&input, &output) == (&DataType::Float64, &DataType::Float64);
                let counted = arg.nullable(&schema).ok()?.then_some(arg);
                if udf.is::<Avg>() {
                    if let (DataType::Decimal128(p, s), DataType::Decimal128(_, t)) =
                        (&input, &output)
                    {
                        let digits = u32::try_from(t.checked_sub(*s)?).ok()?;
                        return (*p <= 18 && digits <= 4).then(|| {
                            Output::DecimalMean(
                                // The sum is only used for the mean, which has this type.
                                add(Kind::Sum, Some(arg), output.clone()),
                                add(Kind::Count, counted, DataType::Int64),
                                digits,
                            )
                        });
                    }
                    if !floats {
                        return None;
                    }
                    let integer = arg.downcast_ref::<CastExpr>().map(CastExpr::expr);
                    let integer = integer.filter(|e| {
                        let kind = e.data_type(&schema);
                        matches!(kind, Ok(DataType::Int8 | DataType::Int16 | DataType::Int32))
                    });
                    return Some(match integer {
                        Some(integer) => Output::Mean(
                            add(Kind::WrappingSum, Some(integer), DataType::Int64),
                            add(Kind::Count, counted.map(|_| integer), DataType::Int64),
                        ),
                        None => Output::FloatMean(
                            add(Kind::FloatSum, Some(arg), DataType::Float64),
                            add(Kind::Count, counted, DataType::Int64),
                        ),
                    });
                }
                let spread = if udf.is::<Stddev>() {
                    Some((true, true))
                } else if udf.is::<StddevPop>() {
                    Some((false, true))
                } else if udf.is::<VarianceSample>() {
                    Some((true, false))
                } else if udf.is::<VariancePopulation>() {
                    Some((false, false))
                } else {
                    None
                };
                if let Some((sample, root)) = spread {
                    return floats.then(|| Output::Spread {
                        moments: add(Kind::Moments, Some(arg), DataType::Float64),
                        sample,
                        root,
                    });
                }
                let kind = if udf.is::<Count>() {
                    Kind::Count
                } else if udf.is::<Min>() && word_type(&input) && input == output {
                    Kind::Min
                } else if udf.is::<Max>() && word_type(&input) && input == output {
                    Kind::Max
                } else if udf.is::<Min>() && input.is_string() && input == output {
                    Kind::Least
                } else if udf.is::<Max>() && input.is_string() && input == output {
                    Kind::Greatest
                } else if is_sum(udf) {
                    match (&input, &output) {
                        (DataType::Int64, DataType::Int64) if udf.is::<CheckedSum>() => {
                            Kind::CheckedSum
                        }
                        (DataType::Int64, DataType::Int64) => Kind::WrappingSum,
                        (DataType::Float64, DataType::Float64) => Kind::FloatSum,
                        (DataType::Decimal128(p, s), DataType::Decimal128(_, t))
                            if *p <= 18 && s == t =>
                        {
                            Kind::Sum
                        }
                        _ => return None,
                    }
                } else {
                    return None;
                };
                let literal = arg.is::<::datafusion::physical_expr::expressions::Literal>();
                let rows = kind == Kind::Count && literal && !arg.nullable(&schema).ok()?;
                Some(Output::Aggregate(add(kind, (!rows).then_some(arg), output)))
            })
            .collect::<Option<Vec<_>>>()?;
        // A guess for the bytes of a long string.
        let bytes = |s: &Aggregate| match s.kind {
            Kind::Moments => 24,
            Kind::Least | Kind::Greatest => 48,
            _ => 9,
        };
        let bytes: usize = states.iter().map(bytes).sum();
        let texts = layout.texts() > 0 || states.iter().any(|s| s.kind.is_text());
        let width = (layout.words() * 8 + layout.texts() * 32 + bytes) as u64;
        let rows = super::global::row_bound(first.input(), 0).ok();
        if rows.is_some_and(|rows| rows < min_rows) {
            return None;
        }
        let likely = super::estimate::rows(first.input());
        let few = match likely {
            Some(rows) if layout.texts() == 0 => rows / FEW_ROWS,
            _ => FEW_GROUPS,
        };
        let few = few.clamp(FEW_GROUPS, 2.0 * FEW_GROUPS);
        // With a lower least number of rows, a part of that.
        let part = min_rows as f64 / super::THROUGHPUT_RADIX_AGGREGATE_ROWS as f64;
        // DataFusion allocates each string: 17 to 31 ms for 6M rows with 100 to
        // 10,000 groups, here 7 to 18. But not for keys that are long strings too:
        // 1.5M rows with 1000 of them took 10 ms there and 16 ms here.
        let strings = states.iter().any(|s| s.kind.is_text()) && layout.texts() == 0;
        if !strings && few_groups(first.input(), &keys, (few * part.min(1.0)).floor()) {
            return None;
        }
        Some(Self {
            source: plan.clone(),
            input: first.input().clone(),
            // Nothing bounds the strings.
            bytes: rows
                .filter(|_| !texts)
                .and_then(|rows| rows.checked_mul(width)),
            likely: likely.map(|rows| rows * width as f64),
            keys,
            layout: Arc::new(layout),
            aggregates: Arc::new(Aggregates { states, outputs }),
            rounds: Mutex::default(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    pub(crate) fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.source.clone()
    }

    fn partitions(&self) -> usize {
        self.source.output_partitioning().partition_count()
    }

    /// Whether to try holding the partial groups in `task`'s memory pool.
    fn fits(&self, task: &TaskContext) -> bool {
        match task.memory_pool().memory_limit() {
            MemoryLimit::Infinite => true,
            // A query that runs out starts over with DataFusion's aggregate,
            // so the bound, often far too high, need not fit.
            MemoryLimit::Finite(limit) if task.memory_pool().is::<QueryPool>() => {
                self.likely.is_none_or(|b| b <= limit as f64 / 2.0)
            }
            MemoryLimit::Finite(limit) => self.bytes.is_some_and(|b| b <= limit as u64 / 2),
            MemoryLimit::Unknown => false,
        }
    }

    /// The first step of `task`, started by its first output partition.
    fn partials(&self, partition: usize, task: &Arc<TaskContext>) -> Result<Merging> {
        let mut rounds = self.rounds.lock().unwrap();
        rounds.retain(|r| r.task.strong_count() > 0);
        let mine = |r: &Round| r.task.as_ptr() == Arc::as_ptr(task);
        if let Some(i) = rounds.iter().position(|r| mine(r) && !r.opened[partition]) {
            rounds[i].opened[partition] = true;
            // After the last partition only the streams hold the partial
            // groups: they are freed with them, not with the plan.
            return Ok(if rounds[i].opened.iter().all(|o| *o) {
                rounds.swap_remove(i).partials
            } else {
                rounds[i].partials.clone()
            });
        }
        let partitions = self.partitions();
        let partials = match self.layout.words() {
            1 => self.start::<1>(task),
            2 => self.start::<2>(task),
            3 => self.start::<3>(task),
            4 => self.start::<4>(task),
            5 => self.start::<5>(task),
            6 => self.start::<6>(task),
            7 => self.start::<7>(task),
            8 => self.start::<{ keys::MAX_WORDS }>(task),
            words => exec_err!("unexpected radix aggregate key of {words} words"),
        }?;
        let mut opened = vec![false; partitions];
        opened[partition] = true;
        // A partition opened twice starts this task's input again.
        rounds.retain(|r| !mine(r));
        if partitions > 1 {
            rounds.push(Round {
                task: Arc::downgrade(task),
                opened,
                partials: partials.clone(),
            });
        }
        Ok(partials)
    }

    /// Spawn the first step for every input partition.
    fn start<const N: usize>(&self, task: &Arc<TaskContext>) -> Result<Merging> {
        let mut tasks = JoinSet::new();
        let merged = MetricBuilder::new(&self.metrics).global_counter("partial_groups");
        for p in 0..self.input.output_partitioning().partition_count() {
            let input = self.input.execute(p, task.clone())?;
            let reservation = MemoryConsumer::new(format!("RadixAggregateExec[{p}]"))
                .register(task.memory_pool());
            tasks.spawn(aggregate::<N>(
                input,
                self.keys.clone(),
                self.layout.clone(),
                self.aggregates.clone(),
                self.partitions(),
                reservation,
                MetricBuilder::new(&self.metrics).subset_time("partial_time", p),
                merged.clone(),
            ));
        }
        let layout = self.layout.clone();
        Ok(async move {
            let mut partials = vec![];
            while let Some(done) = tasks.join_next().await {
                let done = done.map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)));
                partials.push(done.and_then(|partial| partial).map_err(Arc::new)?);
            }
            let buffers = partials.iter().flat_map(|p: &Partial<N>| &p.buffers);
            Ok(Arc::new(Partials {
                buffers: buffers.cloned().collect(),
                layout,
                partials,
            }) as Arc<dyn Parts>)
        }
        .boxed()
        .shared())
    }
}

/// The first step for one input partition.
async fn aggregate<const N: usize>(
    mut input: SendableRecordBatchStream,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    layout: Arc<Layout>,
    aggregates: Arc<Aggregates>,
    partitions: usize,
    reservation: MemoryReservation,
    time: Time,
    groups: Counter,
) -> Result<Partial<N>> {
    let aggregates = &aggregates.states;
    let mut builder = Builder::<N>::new(&layout, aggregates, partitions);
    let mut encoded = Keys::default();
    let mut arguments: Vec<Argument> = aggregates
        .iter()
        .map(|_| Argument {
            words: vec![],
            text: None,
            nulls: None,
            largest: 0,
        })
        .collect();
    while let Some(batch) = input.next().await {
        let batch = batch?;
        let _timer = time.timer();
        let rows = batch.num_rows();
        let evaluated = keys
            .iter()
            .map(|key| key.evaluate(&batch)?.into_array(rows))
            .collect::<Result<Vec<_>>>()?;
        layout.encode(&evaluated, &mut encoded)?;
        for (aggregate, argument) in aggregates.iter().zip(&mut arguments) {
            let Some(arg) = &aggregate.arg else {
                continue;
            };
            let values = arg.evaluate(&batch)?.into_array(rows)?;
            argument.nulls = values.logical_nulls().filter(|n| n.null_count() > 0);
            if aggregate.kind.is_text() {
                argument.text = Some(match values.data_type() {
                    DataType::Utf8View => values.as_string_view().clone(),
                    _ => cast(&values, &DataType::Utf8View)?.as_string_view().clone(),
                });
            } else if aggregate.kind != Kind::Count {
                words(&values, &mut argument.words)?;
            }
            if aggregate.kind == Kind::Sum {
                let magnitudes = argument.words.iter().map(|w| w.unsigned_abs());
                // What lies under a NULL may be anything.
                argument.largest = match &argument.nulls {
                    None => magnitudes.fold(0, u64::max),
                    Some(nulls) => magnitudes
                        .zip(nulls)
                        .map(|(m, valid)| if valid { m } else { 0 })
                        .fold(0, u64::max),
                };
            }
        }
        builder.push(&encoded, &arguments, 0..rows)?;
        let held = builder.bytes();
        if held != reservation.size() {
            reservation.try_resize(held)?;
        }
    }
    let _timer = time.timer();
    builder.flush()?;
    reservation.try_resize(builder.bytes())?;
    groups.add(builder.blocks.iter().map(|b| b.keys.len()).sum());
    Ok(Partial {
        blocks: builder.blocks,
        buffers: builder.arena.into_buffers(),
        _reservation: reservation,
    })
}

impl<const N: usize> Builder<'_, N> {
    /// What it holds, but for the open block.
    fn bytes(&self) -> usize {
        self.arena.bytes() + self.blocks.iter().map(Block::bytes).sum::<usize>()
    }
}

impl<const N: usize> Block<N> {
    fn bytes(&self) -> usize {
        let states = |s: &States| {
            (s.words.len() + s.high.as_ref().map_or(0, Vec::len)) * 8
                + s.seen.as_ref().map_or(0, Vec::len)
                + size_of_val(&s.moments[..])
                + size_of_val(&s.texts[..])
        };
        self.keys.len() * N * 8
            + self.offsets.len() * 4
            + self.states.iter().map(states).sum::<usize>()
    }
}

impl fmt::Debug for RadixAggregateExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RadixAggregateExec")
            .field("source", &self.source)
            .finish()
    }
}

impl DisplayAs for RadixAggregateExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RadixAggregateExec: ")?;
        self.source.fmt_as(t, f)
    }
}

impl ExecutionPlan for RadixAggregateExec {
    fn name(&self) -> &'static str {
        "RadixAggregateExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let args = self.aggregates.states.iter().filter_map(|a| a.arg.as_ref());
        for expr in self.keys.iter().chain(args) {
            if f(expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let source = replace_input(&self.source, children[0].clone())?;
        // An input with other properties may leave the supported shape.
        Ok(match Self::try_new(&source, 0) {
            Some(exec) => Arc::new(exec),
            None => source,
        })
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if !self.fits(&context) {
            return self.source.execute(partition, context);
        }
        let partials = self.partials(partition, &context)?;
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let schema = self.source.schema();
        let aggregates = self.aggregates.clone();
        let splits = splits(self.partitions());
        let batch_size = context.session_config().batch_size();
        let merged = schema.clone();
        // Operators that reserve their input count every string this one
        // holds once per batch.
        let limited = !matches!(context.memory_pool().memory_limit(), MemoryLimit::Infinite);
        let stream = async move {
            let partials = partials.await.map_err(|e| DataFusionError::from(&e))?;
            let mut merger = Merger::default();
            let batches = futures::stream::iter(partition * splits..(partition + 1) * splits)
                .map(move |part| {
                    let _timer = metrics.elapsed_compute().timer();
                    let mut batch = partials.merge(&mut merger, part, &aggregates, &merged)?;
                    if limited {
                        batch = batch.map(compact).transpose()?;
                    }
                    let rows = batch.as_ref().map_or(0, RecordBatch::num_rows);
                    metrics.record_output(rows);
                    let slices = batch.into_iter().flat_map(move |batch| {
                        (0..rows)
                            .step_by(batch_size)
                            .map(move |at| batch.slice(at, batch_size.min(rows - at)))
                    });
                    Ok::<_, DataFusionError>(futures::stream::iter(slices.map(Ok)))
                })
                .try_flatten();
            Ok::<_, DataFusionError>(batches)
        }
        .try_flatten_stream();
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

/// `batch` with string views over only their own bytes.
pub(super) fn compact(batch: RecordBatch) -> Result<RecordBatch> {
    let columns = batch.columns().iter().map(|c| match c.data_type() {
        DataType::Utf8View => Arc::new(StringViewArray::gc(c.as_string_view())),
        _ => c.clone(),
    });
    Ok(RecordBatch::try_new(batch.schema(), columns.collect())?)
}

/// `source` with `input` below its partial aggregate.
fn replace_input(
    source: &Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let child = match source.downcast_ref::<AggregateExec>() {
        Some(a) if *a.mode() == AggregateMode::Partial => input,
        _ => {
            let child = source.children().first().copied().cloned();
            let child = child.ok_or_else(|| exec_datafusion_err!("no partial aggregate"))?;
            replace_input(&child, input)?
        }
    };
    with_children(source.clone(), vec![child])
}

/// Replace every supported aggregate left on the CPU.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan
        .transform_down(|plan| {
            Ok(match RadixAggregateExec::try_new(&plan, min_rows) {
                Some(exec) => Transformed::yes(Arc::new(exec) as Arc<dyn ExecutionPlan>),
                None => Transformed::no(plan),
            })
        })?
        .data)
}
