//! GROUP BY on one integer key with many groups, on the CPU.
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
//! The partial groups are held in memory (reserved in the query's pool) and
//! never spilled. A query with a memory limit that may not hold them runs the
//! DataFusion aggregate, which can spill.
use super::QueryPool;
use ::datafusion::{
    common::{
        DataFusionError, Result, exec_datafusion_err, exec_err,
        hash_utils::create_hashes,
        runtime::JoinSet,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{
        TaskContext,
        memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation},
    },
    functions_aggregate::{
        count::Count,
        min_max::{Max, Min},
        sum::Sum,
    },
    physical_expr::PhysicalExpr,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, InputOrderMode, Partitioning, PlanProperties,
        ReplaceChildrenOptions, SendableRecordBatchStream,
        aggregates::{AggregateExec, AggregateMode},
        metrics::{BaselineMetrics, Count as Counter, ExecutionPlanMetricsSet, MetricBuilder},
        metrics::{MetricsSet, Time},
        repartition::{REPARTITION_RANDOM_STATE, RepartitionExec},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{
    Array, ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch,
    cast::AsArray,
    types::{Date32Type, Decimal128Type, Int32Type, Int64Type},
};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use arrow_schema::{DataType, SchemaRef};
use futures::{
    FutureExt, StreamExt, TryFutureExt, TryStreamExt,
    future::{BoxFuture, Shared},
};
use std::{
    fmt,
    ops::Range,
    sync::{Arc, Mutex, Weak},
};

/// Partial groups collected before they are scattered.
const BLOCK: usize = 1 << 16;
/// Blocks after which a task looks for keys that repeat across them.
const COMPACT: usize = 16;
/// Recent keys one task finds again, as a power of two: 16 bytes each.
const RECENT_BITS: u32 = 12;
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
    Min,
    Max,
}

#[derive(Clone, Debug)]
struct Aggregate {
    kind: Kind,
    /// `None` counts rows.
    arg: Option<Arc<dyn PhysicalExpr>>,
    output: DataType,
}

/// An integer that fits a word, as keys and MIN/MAX arguments must.
fn word_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Int32 | DataType::Int64 | DataType::Date32 => true,
        DataType::Decimal128(precision, _) => *precision <= 18,
        _ => false,
    }
}

/// The values of `array` as words; a NULL's word is unspecified but cannot
/// fail.
fn words(array: &dyn Array, out: &mut Vec<i64>) -> Result<()> {
    out.clear();
    match array.data_type() {
        DataType::Int32 => {
            let values = array.as_primitive::<Int32Type>().values();
            out.extend(values.iter().map(|&v| i64::from(v)));
        }
        DataType::Date32 => {
            let values = array.as_primitive::<Date32Type>().values();
            out.extend(values.iter().map(|&v| i64::from(v)));
        }
        DataType::Int64 => out.extend_from_slice(array.as_primitive::<Int64Type>().values()),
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
fn array(data_type: &DataType, words: Vec<i64>, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
    Ok(match data_type {
        DataType::Int64 => Arc::new(Int64Array::try_new(words.into(), nulls)?),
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

/// Whether each group saw a non-NULL argument; `None`: all did.
type Seen = Option<Vec<bool>>;

/// One aggregate's partial states.
#[derive(Default)]
struct States {
    words: Vec<i64>,
    seen: Seen,
}

/// Partial groups ordered by part.
struct Block {
    keys: Vec<i64>,
    states: Vec<States>,
    /// Where each part starts, then the total.
    offsets: Vec<u32>,
    /// The group of the NULL key, whose word is meaningless.
    null: Option<u32>,
    /// Bound on the magnitude of any exact sum.
    used: u128,
}

/// What one input partition left.
struct Partial {
    blocks: Vec<Block>,
    _reservation: MemoryReservation,
}

#[derive(Clone, Copy)]
struct Recent {
    key: i64,
    group: u32,
}

fn mix(key: i64) -> u64 {
    (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Aggregates one input partition into [`Block`]s.
struct Builder<'a> {
    aggregates: &'a [Aggregate],
    key_type: DataType,
    partitions: usize,
    recent: Vec<Recent>,
    keys: Vec<i64>,
    null: Option<u32>,
    states: Vec<States>,
    /// Bound on the magnitude of any exact sum in the open block.
    used: u128,
    groups: Vec<u32>,
    blocks: Vec<Block>,
    /// The blocks at which to look for repeated keys next.
    compact_at: usize,
    merger: Merger,
}

/// One batch's argument of one aggregate.
struct Argument {
    words: Vec<i64>,
    nulls: Option<NullBuffer>,
    /// The largest magnitude, for an exact sum.
    largest: u64,
}

impl<'a> Builder<'a> {
    fn new(aggregates: &'a [Aggregate], key_type: DataType, partitions: usize) -> Self {
        Self {
            aggregates,
            key_type,
            partitions,
            recent: vec![
                Recent {
                    key: 0,
                    group: EMPTY
                };
                1 << RECENT_BITS
            ],
            keys: vec![],
            null: None,
            states: aggregates.iter().map(|_| States::default()).collect(),
            used: 0,
            groups: vec![],
            blocks: vec![],
            compact_at: COMPACT,
            merger: Merger::default(),
        }
    }

    fn push(
        &mut self,
        keys: &[i64],
        nulls: Option<&NullBuffer>,
        arguments: &[Argument],
        rows: Range<usize>,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let largest = arguments.iter().map(|a| a.largest).max().unwrap_or(0);
        let need = u128::from(largest) * rows.len() as u128;
        if rows.len() > 1 && (need > HEADROOM || rows.len() > BLOCK) {
            let middle = rows.start + rows.len() / 2;
            self.push(keys, nulls, arguments, rows.start..middle)?;
            return self.push(keys, nulls, arguments, middle..rows.end);
        }
        if self.keys.len() + rows.len() > BLOCK || self.used + need > HEADROOM {
            self.flush()?;
        }
        self.used += need;
        self.assign(&keys[rows.clone()], nulls, rows.start);
        for ((aggregate, states), argument) in
            self.aggregates.iter().zip(&mut self.states).zip(arguments)
        {
            let words = if aggregate.arg.is_some() && aggregate.kind != Kind::Count {
                &argument.words[rows.clone()]
            } else {
                &[]
            };
            let nulls = argument
                .nulls
                .as_ref()
                .map(|n| n.slice(rows.start, rows.len()));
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
    fn assign(&mut self, keys: &[i64], nulls: Option<&NullBuffer>, start: usize) {
        self.groups.clear();
        for (i, &key) in keys.iter().enumerate() {
            if nulls.is_some_and(|n| n.is_null(start + i)) {
                let group = *self.null.get_or_insert_with(|| {
                    self.keys.push(0);
                    self.keys.len() as u32 - 1
                });
                self.groups.push(group);
                continue;
            }
            let recent = &mut self.recent[(mix(key) >> (64 - RECENT_BITS)) as usize];
            if recent.key != key || recent.group == EMPTY {
                *recent = Recent {
                    key,
                    group: self.keys.len() as u32,
                };
                self.keys.push(key);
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
        // The hash of the keys as DataFusion's repartition sees them.
        let nulls = self
            .null
            .map(|null| NullBuffer::new(BooleanBuffer::collect_bool(n, |i| i as u32 != null)));
        let keys = array(&self.key_type, self.keys.clone(), nulls)?;
        let mut hashes = vec![0u64; n];
        create_hashes(
            [&keys],
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hashes,
        )?;
        let partitions = self.partitions as u64;
        let parts: Vec<u32> = hashes
            .iter()
            .map(|h| {
                ((h % partitions) as usize * splits) as u32 + ((h >> 40) as u32 % splits as u32)
            })
            .collect();
        let mut offsets = vec![0u32; self.partitions * splits + 1];
        for &p in &parts {
            offsets[p as usize + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut next = offsets.clone();
        let targets: Vec<u32> = parts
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
                let states = States {
                    words: scatter(&s.words, &targets),
                    seen: s.seen.take().map(|seen| scatter(&seen, &targets)),
                };
                s.words.clear();
                states
            })
            .collect();
        self.blocks.push(Block {
            keys: scatter(&self.keys, &targets),
            states,
            offsets,
            null: self.null.take().map(|null| targets[null as usize]),
            used,
        });
        self.keys.clear();
        self.recent.fill(Recent {
            key: 0,
            group: EMPTY,
        });
        if self.blocks.len() >= self.compact_at {
            self.compact();
        }
        Ok(())
    }

    /// Merge the blocks into one when that at least halves them.
    fn compact(&mut self) {
        let parts = self.partitions * splits(self.partitions);
        let used: u128 = self.blocks.iter().map(|b| b.used).sum();
        let (mut partial, mut groups) = (0, 0);
        for part in (0..parts).step_by(parts.div_ceil(4)) {
            let slices = slices(&self.blocks, part);
            partial += slices.iter().map(|(_, r)| r.len()).sum::<usize>();
            groups += self.merger.keys(&slices).0.len();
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
        for part in 0..parts {
            let slices = slices(&self.blocks, part);
            let (keys, null) = self.merger.keys(&slices);
            let before = merged.keys.len();
            merged.null = merged.null.or(null.map(|null| before as u32 + null));
            merged.keys.extend(&keys);
            for (i, aggregate) in self.aggregates.iter().enumerate() {
                let parts = self.merger.states(&slices, i);
                let (words, seen) = merge_words(aggregate.kind, parts, keys.len());
                let states = &mut merged.states[i];
                states.words.extend(words);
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
        self.compact_at = COMPACT;
    }
}

/// Parts per output partition.
fn splits(partitions: usize) -> usize {
    (SPLITS / partitions).max(1)
}

fn scatter<T: Copy + Default>(values: &[T], targets: &[u32]) -> Vec<T> {
    let mut out = vec![T::default(); values.len()];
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
        let before = self.words.len();
        self.words.resize(total, initial(kind));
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

/// A part's range in each block that has some of it.
type Slices<'a> = [(&'a Block, Range<usize>)];

fn slices<'a>(
    blocks: impl IntoIterator<Item = &'a Block>,
    part: usize,
) -> Vec<(&'a Block, Range<usize>)> {
    blocks
        .into_iter()
        .map(|b| (b, b.offsets[part] as usize..b.offsets[part + 1] as usize))
        .filter(|(_, r)| !r.is_empty())
        .collect()
}

impl Merger {
    /// Part `part` of `partials` as one output batch.
    fn merge(
        &mut self,
        partials: &[Partial],
        part: usize,
        key_type: &DataType,
        aggregates: &[Aggregate],
        schema: &SchemaRef,
    ) -> Result<Option<RecordBatch>> {
        let slices = slices(partials.iter().flat_map(|p| &p.blocks), part);
        let (keys, null) = self.keys(&slices);
        let total = keys.len();
        if total == 0 {
            return Ok(None);
        }
        let nulls = null.map(|null| {
            NullBuffer::new(BooleanBuffer::collect_bool(total, |i| i != null as usize))
        });
        let mut columns = vec![array(key_type, keys, nulls)?];
        for (i, aggregate) in aggregates.iter().enumerate() {
            columns.push(merge_states(aggregate, || self.states(&slices, i), total)?);
        }
        Ok(Some(RecordBatch::try_new(schema.clone(), columns)?))
    }

    /// The distinct keys of one part and the NULL key's group; leaves the
    /// group of every partial group in `self.groups`.
    fn keys(&mut self, slices: &Slices) -> (Vec<i64>, Option<u32>) {
        let rows: usize = slices.iter().map(|(_, r)| r.len()).sum();
        let capacity = (rows * 2).next_power_of_two().max(2);
        let shift = 64 - capacity.trailing_zeros();
        self.table.clear();
        self.table.resize(capacity, EMPTY);
        self.groups.clear();
        let mut keys: Vec<i64> = Vec::with_capacity(rows);
        let mut null = None;
        for (block, range) in slices {
            let null_at = block.null.map(|n| n as usize);
            for (i, &key) in range.clone().zip(&block.keys[range.clone()]) {
                if null_at == Some(i) {
                    let group = *null.get_or_insert_with(|| {
                        keys.push(0);
                        keys.len() as u32 - 1
                    });
                    self.groups.push(group);
                    continue;
                }
                let mut slot = (mix(key) >> shift) as usize;
                let group = loop {
                    let group = self.table[slot];
                    if group == EMPTY {
                        self.table[slot] = keys.len() as u32;
                        keys.push(key);
                        break keys.len() as u32 - 1;
                    }
                    if keys[group as usize] == key {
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
    fn states<'a>(
        &'a self,
        slices: &'a Slices<'a>,
        i: usize,
    ) -> impl Iterator<Item = (&'a States, Range<usize>, &'a [u32])> {
        let mut at = 0;
        slices.iter().map(move |(block, range)| {
            let groups = &self.groups[at..at + range.len()];
            at += range.len();
            (&block.states[i], range.clone(), groups)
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
    if aggregate.kind != Kind::Sum {
        let (values, seen) = merge_words(aggregate.kind, parts(), total);
        return array(&aggregate.output, values, nulls(seen));
    }
    // The total of exact sums may need more than a word.
    let mut sums = vec![0i128; total];
    let mut seen = Merge::new(total);
    for (states, range, groups) in parts() {
        for (&g, &v) in groups.iter().zip(&states.words[range.clone()]) {
            sums[g as usize] += i128::from(v);
        }
        seen.add(states, range, groups);
    }
    let sums = Decimal128Array::try_new(sums.into(), nulls(seen.finish()))?;
    Ok(Arc::new(sums.with_data_type(aggregate.output.clone())))
}

type Partials = Shared<BoxFuture<'static, Result<Arc<Vec<Partial>>, Arc<DataFusionError>>>>;

/// One execution of the first step, which every output partition awaits.
struct Round {
    task: Weak<TaskContext>,
    opened: Vec<bool>,
    partials: Partials,
}

/// See the module documentation.
pub(crate) struct RadixAggregateExec {
    /// The DataFusion aggregate it replaces, over the same input.
    source: Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
    key: Arc<dyn PhysicalExpr>,
    aggregates: Arc<[Aggregate]>,
    /// Bound on the bytes the first step may hold; `None` when unknown.
    bytes: Option<u64>,
    /// Estimate of them.
    likely: Option<f64>,
    rounds: Mutex<Vec<Round>>,
    metrics: ExecutionPlanMetricsSet,
}

/// The partial aggregate below `last`'s hash repartition.
fn partial(last: &AggregateExec) -> Option<&AggregateExec> {
    let exchange = last.input().downcast_ref::<RepartitionExec>()?;
    if !matches!(exchange.partitioning(), Partitioning::Hash(..)) || exchange.preserve_order() {
        return None;
    }
    let partial = exchange.input().downcast_ref::<AggregateExec>()?;
    (*partial.mode() == AggregateMode::Partial
        && *partial.input_order_mode() == InputOrderMode::Linear)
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
        if group.expr().len() != 1
            || !group.null_expr().is_empty()
            || group.groups().len() > 1
            || [last, first].iter().any(|a| {
                a.limit_options().is_some() || !a.dynamic_expressions_produced().is_empty()
            })
            || first.aggr_expr().is_empty()
            || first.aggr_expr() != last.aggr_expr()
            || first.filter_expr().iter().any(Option::is_some)
        {
            return None;
        }
        let schema = first.input_schema();
        let key = group.expr()[0].0.clone();
        if !matches!(
            key.data_type(&schema).ok()?,
            DataType::Int32 | DataType::Int64 | DataType::Date32
        ) {
            return None;
        }
        let aggregates = first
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
                let kind = if udf.is::<Count>() {
                    Kind::Count
                } else if udf.is::<Min>() && word_type(&input) && input == output {
                    Kind::Min
                } else if udf.is::<Max>() && word_type(&input) && input == output {
                    Kind::Max
                } else if udf.is::<Sum>() {
                    match (&input, &output) {
                        (DataType::Int64, DataType::Int64) => Kind::WrappingSum,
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
                Some(Aggregate {
                    kind,
                    arg: (!rows).then(|| arg.clone()),
                    output,
                })
            })
            .collect::<Option<Arc<[_]>>>()?;
        let width = 8 + 9 * aggregates.len() as u64;
        let rows = super::global::row_bound(first.input(), 0).ok();
        if rows.is_some_and(|rows| rows < min_rows) {
            return None;
        }
        Some(Self {
            source: plan.clone(),
            input: first.input().clone(),
            key,
            aggregates,
            bytes: rows.and_then(|rows| rows.checked_mul(width)),
            likely: super::estimate::rows(first.input()).map(|rows| rows * width as f64),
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
    fn partials(&self, partition: usize, task: &Arc<TaskContext>) -> Result<Partials> {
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
        let mut tasks = JoinSet::new();
        let partitions = self.partitions();
        let key_type = self.key.data_type(&self.input.schema())?;
        let merged = MetricBuilder::new(&self.metrics).global_counter("partial_groups");
        for p in 0..self.input.output_partitioning().partition_count() {
            let input = self.input.execute(p, task.clone())?;
            let reservation = MemoryConsumer::new(format!("RadixAggregateExec[{p}]"))
                .register(task.memory_pool());
            tasks.spawn(aggregate(
                input,
                self.key.clone(),
                key_type.clone(),
                self.aggregates.clone(),
                partitions,
                reservation,
                MetricBuilder::new(&self.metrics).subset_time("partial_time", p),
                merged.clone(),
            ));
        }
        let partials = async move {
            let mut partials = vec![];
            while let Some(done) = tasks.join_next().await {
                let done = done.map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)));
                partials.push(done.and_then(|partial| partial).map_err(Arc::new)?);
            }
            Ok(Arc::new(partials))
        }
        .boxed()
        .shared();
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
}

/// The first step for one input partition.
#[allow(clippy::too_many_arguments)]
async fn aggregate(
    mut input: SendableRecordBatchStream,
    key: Arc<dyn PhysicalExpr>,
    key_type: DataType,
    aggregates: Arc<[Aggregate]>,
    partitions: usize,
    reservation: MemoryReservation,
    time: Time,
    groups: Counter,
) -> Result<Partial> {
    let mut builder = Builder::new(&aggregates, key_type, partitions);
    let mut keys = vec![];
    let mut arguments: Vec<Argument> = aggregates
        .iter()
        .map(|_| Argument {
            words: vec![],
            nulls: None,
            largest: 0,
        })
        .collect();
    while let Some(batch) = input.next().await {
        let batch = batch?;
        let _timer = time.timer();
        let rows = batch.num_rows();
        let evaluated = key.evaluate(&batch)?.into_array(rows)?;
        words(&evaluated, &mut keys)?;
        for (aggregate, argument) in aggregates.iter().zip(&mut arguments) {
            let Some(arg) = &aggregate.arg else {
                continue;
            };
            let values = arg.evaluate(&batch)?.into_array(rows)?;
            argument.nulls = values.logical_nulls().filter(|n| n.null_count() > 0);
            if aggregate.kind != Kind::Count {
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
        let nulls = evaluated.logical_nulls().filter(|n| n.null_count() > 0);
        builder.push(&keys, nulls.as_ref(), &arguments, 0..rows)?;
        let held = builder.blocks.iter().map(Block::bytes).sum();
        if held != reservation.size() {
            reservation.try_resize(held)?;
        }
    }
    let _timer = time.timer();
    builder.flush()?;
    reservation.try_resize(builder.blocks.iter().map(Block::bytes).sum())?;
    groups.add(builder.blocks.iter().map(|b| b.keys.len()).sum());
    Ok(Partial {
        blocks: builder.blocks,
        _reservation: reservation,
    })
}

impl Block {
    fn bytes(&self) -> usize {
        let states = |s: &States| s.words.len() * 8 + s.seen.as_ref().map_or(0, Vec::len);
        self.keys.len() * 8 + self.offsets.len() * 4 + self.states.iter().map(states).sum::<usize>()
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
        let args = self.aggregates.iter().filter_map(|a| a.arg.as_ref());
        for expr in [&self.key].into_iter().chain(args) {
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
        let key_type = schema.field(0).data_type().clone();
        let splits = splits(self.partitions());
        let batch_size = context.session_config().batch_size();
        let merged = schema.clone();
        let stream = async move {
            let partials = partials.await.map_err(|e| DataFusionError::from(&e))?;
            let mut merger = Merger::default();
            let batches = futures::stream::iter(partition * splits..(partition + 1) * splits)
                .map(move |part| {
                    let _timer = metrics.elapsed_compute().timer();
                    let batch = merger.merge(&partials, part, &key_type, &aggregates, &merged)?;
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
    source.clone().replace_children(
        vec![child],
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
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
