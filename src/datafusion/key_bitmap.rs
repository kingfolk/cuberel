//! Drop probe rows without a match before a hash join looks at them
//! (`docs/experiments/roadmap-2026-12.md`, Q7).
//!
//! DataFusion's hash join hashes every probe row, and a filter below it first
//! copies every row it keeps. When few of them match, both are wasted: TPC-H
//! Q7 probes 60M lineitem rows to keep 1.5M, then 15M orders to keep 1.3M.
//! [`KeyBitmapJoinExec`] notes the build's keys in a bitmap as the join
//! collects them, one bit per value of their range, and tests the probe's
//! keys there together with the filter's predicate. Only the rows that pass
//! both are copied and probed. The join itself is DataFusion's.
//!
//! [`push`] takes the test through inner joins, and through the stages of a
//! filter (`filter_order`), to the scan the key comes from: Q7's orders scan
//! drops the orders of other nations' customers. That leaves
//! fewer orders than the lineitem rows they are joined with, so [`turned`]
//! builds on the orders, whose own bitmap then reaches the lineitem scan. A
//! scan below another join's build may start before the bitmap is complete;
//! its first rows then pass untested, and the join drops them.
//!
//! The probe side must not be preserved by the join, and a NULL key must
//! match nothing.
//!
//! [`KeyFilterExec`] also reads columns that are stored narrow
//! ([`super::narrow`]) as they are, and widens the rows that pass. A filter
//! over such a scan becomes one without tests: DataFusion's would get every
//! row widened first.
use super::{
    BalancedScanExec, estimate,
    exec::{execution, with_children},
    lineage::{Origin, join_origins},
    narrow::{self, Chunk},
    semi_pushdown::{changes_between_reads, reads_dynamic_filter},
};
use ::datafusion::{
    arrow::compute::{BatchCoalescer, FilterBuilder, filter_record_batch},
    common::{
        JoinType, NullEquality, Result,
        cast::as_boolean_array,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::source::DataSourceExec,
    execution::{
        SendableRecordBatchStream, TaskContext,
        memory_pool::{MemoryConsumer, MemoryReservation},
    },
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, ExecutionPlanProperties,
        Partitioning, PlanProperties,
        coalesce_partitions::CoalescePartitionsExec,
        filter::FilterExec,
        joins::{HashJoinExec, PartitionMode},
        metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, RecordBatch,
    cast::AsArray,
    types::{Int32Type, Int64Type},
};
use arrow_buffer::{BooleanBuffer, Buffer};
use arrow_schema::{DataType, SchemaRef};
use futures::TryStreamExt;
use std::{
    fmt,
    sync::{Arc, OnceLock, Weak},
};

/// Largest key range noted: a 32 MB bitmap.
const MAX_RANGE: u64 = 256 << 20;
/// Largest fraction of the probe rows estimated to match.
const MAX_MATCHED: f64 = 0.5;
/// Rows a probe partition tests before it judges the bitmap, and the passing
/// fraction from which it stops testing.
const TRIAL_ROWS: usize = 64 << 10;
const USELESS: f64 = 0.7;
/// The passing fraction up to which the keys are tested before the filter.
const SELECTIVE: f64 = 0.125;
/// How many times fewer bytes the other input must have to build on it.
const TURN_GAIN: f64 = 1.5;

// --- The bitmap --------------------------------------------------------------

/// The build's keys, one bit per value from `low`; the last word is zero.
struct Bitmap {
    low: i64,
    range: u64,
    words: Vec<u64>,
    _memory: MemoryReservation,
}

/// Set once the build is collected: the task it was collected for, and the
/// bitmap unless its keys span too much.
#[derive(Clone, Default)]
struct Cell(Arc<OnceLock<(Weak<TaskContext>, Option<Bitmap>)>>);

impl Cell {
    /// The bitmap, if `task` collected it: another execution may have had
    /// another build.
    fn get(&self, task: &Arc<TaskContext>) -> Option<&Bitmap> {
        let (owner, bitmap) = self.0.get()?;
        (owner.as_ptr() == Arc::as_ptr(task))
            .then_some(bitmap.as_ref())
            .flatten()
    }
}

impl fmt::Debug for Cell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Cell(set: {})", self.0.get().is_some())
    }
}

/// A key column and the bitmap it is tested against.
#[derive(Clone, Debug)]
struct KeyTest {
    key: usize,
    cell: Cell,
}

fn supported(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Int32 | DataType::Int64)
}

/// Calls `$f` with the values of `$keys`, an array of a supported type.
macro_rules! with_keys {
    ($keys:expr, $f:expr) => {
        match $keys.data_type() {
            DataType::Int32 => $f($keys.as_primitive::<Int32Type>().values()),
            _ => $f($keys.as_primitive::<Int64Type>().values()),
        }
    };
}

/// The value range of the non-NULL keys.
fn bounds<T: Copy + Into<i64>>(values: &[T], keys: &dyn Array) -> Option<(i64, i64)> {
    let mut range: Option<(i64, i64)> = None;
    let nulls = keys.nulls();
    for (i, &v) in values.iter().enumerate() {
        if nulls.is_none_or(|nulls| nulls.is_valid(i)) {
            let v = v.into();
            range = Some(range.map_or((v, v), |(l, h)| (l.min(v), h.max(v))));
        }
    }
    range
}

impl Bitmap {
    /// `None` when the range is too wide or its memory is not granted: the
    /// join runs without the bitmap then.
    fn new(keys: &[ArrayRef], memory: MemoryReservation) -> Option<Self> {
        let range = keys
            .iter()
            .filter_map(|k| with_keys!(k, |v: &[_]| bounds(v, k)))
            .reduce(|(l, h), (low, high)| (l.min(low), h.max(high)));
        // No key: nothing matches.
        let (low, range) = match range {
            Some((low, high)) => (low, high.wrapping_sub(low) as u64),
            None => (0, 0),
        };
        let empty = keys.iter().all(|k| k.null_count() == k.len());
        let range = if empty { 0 } else { range.checked_add(1)? };
        if range > MAX_RANGE {
            return None;
        }
        // One word past the range stays zero, for the keys outside.
        let mut words = {
            let n = range.div_ceil(64) as usize + 1;
            memory.try_grow(n * 8).ok()?;
            vec![0u64; n]
        };
        for k in keys {
            with_keys!(k, |v: &[_]| set(&mut words, low, v, k));
        }
        Some(Self {
            low,
            range: range.next_multiple_of(64),
            words,
            _memory: memory,
        })
    }

    /// Clear the bits of `selected` whose key the build does not have.
    fn retain<T: Copy + Into<i64>>(&self, values: &[T], selected: &mut [u64]) {
        let hit = |value: T| {
            let at = (value.into().wrapping_sub(self.low) as u64).min(self.range);
            (self.words[(at >> 6) as usize] >> (at & 63)) & 1
        };
        for (chunk, word) in values.chunks(64).zip(selected) {
            // Branch-free over the whole chunk, unless few rows are left.
            if word.count_ones() > 16 {
                let mut hits = 0;
                for (i, &value) in chunk.iter().enumerate() {
                    hits |= hit(value) << i;
                }
                *word &= hits;
            } else {
                let mut left = *word;
                while left != 0 {
                    let i = left.trailing_zeros();
                    left &= left - 1;
                    *word &= !((hit(chunk[i as usize]) ^ 1) << i);
                }
            }
        }
    }
}

fn set<T: Copy + Into<i64>>(words: &mut [u64], low: i64, values: &[T], keys: &dyn Array) {
    let nulls = keys.nulls();
    for (i, &v) in values.iter().enumerate() {
        if nulls.is_none_or(|nulls| nulls.is_valid(i)) {
            let at = v.into().wrapping_sub(low) as u64;
            words[(at >> 6) as usize] |= 1 << (at & 63);
        }
    }
}

// --- The join's inputs -------------------------------------------------------

/// The build input, unchanged; its keys fill the cell.
#[derive(Debug)]
struct NoteKeys {
    input: Arc<dyn ExecutionPlan>,
    test: KeyTest,
}

impl DisplayAs for NoteKeys {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NoteKeys")
    }
}

impl ExecutionPlan for NoteKeys {
    fn name(&self) -> &'static str {
        "NoteKeys"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    /// It lives inside a [`KeyBitmapJoinExec`], which rebuilds it.
    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Err(execution("NoteKeys belongs to its join"))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.run(partition, context)
    }
}

/// The rows of `source` whose keys pass every test, for the joins above,
/// each a [`KeyBitmapJoinExec`]. Applies `source` itself if it is a filter,
/// and has no tests when that is all there is to do.
#[derive(Debug)]
pub struct KeyFilterExec {
    source: Arc<dyn ExecutionPlan>,
    /// On columns of `source`.
    tests: Vec<KeyTest>,
    metrics: ExecutionPlanMetricsSet,
}

impl KeyFilterExec {
    fn over(source: Arc<dyn ExecutionPlan>, tests: Vec<KeyTest>) -> Arc<dyn ExecutionPlan> {
        Arc::new(Self {
            source,
            tests,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
    /// `source`, when this applies it too.
    fn filter(&self) -> Option<&FilterExec> {
        self.source
            .downcast_ref::<FilterExec>()
            .filter(|f| f.fetch().is_none() && !changes_between_reads(f.predicate()))
    }
}

impl DisplayAs for KeyFilterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let schema = self.source.schema();
        let keys: Vec<_> = self
            .tests
            .iter()
            .map(|t| schema.field(t.key).name().as_str())
            .collect();
        write!(f, "KeyFilterExec: keys=[{}]", keys.join(", "))?;
        if let Some(filter) = self.filter() {
            write!(f, ", predicate={}", filter.predicate())?;
        }
        Ok(())
    }
}

impl ExecutionPlan for KeyFilterExec {
    fn name(&self) -> &'static str {
        "KeyFilterExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![self.filter().map_or(&self.source, |f| f.input())]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        match self.filter() {
            Some(filter) => filter.apply_expressions(f),
            None => Ok(TreeNodeRecursion::Continue),
        }
    }
    /// Without the tests, which the joins above give it again when they are
    /// rebuilt.
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(execution("KeyFilterExec needs one child"));
        }
        if self.filter().is_some() {
            let filter = with_children(self.source.clone(), children)?;
            return Ok(match &self.tests[..] {
                [] => Self::over(filter, vec![]),
                _ => filter,
            });
        }
        Ok(children.remove(0))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.run(partition, context)
    }
}

impl NoteKeys {
    fn run(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let memory = MemoryConsumer::new("KeyBitmapJoinExec").register(context.memory_pool());
        let task = Arc::downgrade(&context);
        let input = self.input.execute(partition, context)?;
        let KeyTest { key, cell } = self.test.clone();
        let stream = futures::stream::try_unfold(Some((input, Vec::new(), memory)), move |state| {
            let (cell, task) = (cell.clone(), task.clone());
            async move {
                let Some((mut input, mut keys, memory)) = state else {
                    return Ok(None);
                };
                match input.try_next().await? {
                    Some(batch) => {
                        keys.push(batch.column(key).clone());
                        Ok(Some((batch, Some((input, keys, memory)))))
                    }
                    // The join reads its build to the end before it polls
                    // the probe side.
                    None => {
                        let _ = cell.0.set((task, Bitmap::new(&keys, memory)));
                        Ok(None)
                    }
                }
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.input.schema(),
            stream,
        )))
    }
}

/// A filter's predicate.
struct Predicate {
    /// The input columns it reads, and itself over only these.
    columns: Vec<usize>,
    narrow: Arc<dyn PhysicalExpr>,
}

impl Predicate {
    fn new(filter: &FilterExec) -> Self {
        let expr = filter.predicate().clone();
        let schema = filter.input().schema();
        let columns: Vec<usize> = super::dictionary::columns(&expr).into_iter().collect();
        let mut places = vec![usize::MAX; schema.fields().len()];
        for (to, &from) in columns.iter().enumerate() {
            places[from] = to;
        }
        let narrow = schema
            .project(&columns)
            .ok()
            .and_then(|schema| super::shared::remap(&expr, &places, &schema));
        match narrow {
            Some(narrow) => Self { columns, narrow },
            None => Self {
                columns: (0..schema.fields().len()).collect(),
                narrow: expr,
            },
        }
    }

    /// Where `batch` passes, a bit per row.
    fn passing(expr: &Arc<dyn PhysicalExpr>, batch: &RecordBatch) -> Result<Vec<u64>> {
        let rows = batch.num_rows();
        let mask = expr.evaluate(batch)?.into_array(rows)?;
        let mask = as_boolean_array(&mask)?;
        let mask = match mask.nulls() {
            Some(nulls) => mask.values() & nulls.inner(),
            None => mask.values().clone(),
        };
        // The bits from the first on, whatever the mask's offset.
        let words = mask.bit_chunks().iter_padded();
        Ok(words.take(rows.div_ceil(64)).collect())
    }

    /// The columns of `chunk` it reads, in their own types.
    fn input(&self, chunk: &Chunk, schema: &SchemaRef) -> Result<RecordBatch> {
        chunk.projected(&self.columns).batch(
            &Arc::new(schema.project(&self.columns)?),
            0,
            chunk.rows,
        )
    }

    /// Clear the bits of `selected`, `left` in all, whose row in `batch`, of
    /// the columns it reads, does not pass, looking at no other row.
    fn retain(&self, batch: &RecordBatch, selected: &mut [u64], left: usize) -> Result<()> {
        let rows = batch.num_rows();
        let mask = BooleanBuffer::new(Buffer::from_vec(selected.to_vec()), 0, rows);
        let few = filter_record_batch(batch, &BooleanArray::new(mask, None))?;
        debug_assert_eq!(few.num_rows(), left);
        let passing = Self::passing(&self.narrow, &few)?;
        let mut at = 0;
        for word in selected {
            let mut left = *word;
            while left != 0 {
                let bit = left & left.wrapping_neg();
                left ^= bit;
                if (passing[at >> 6] >> (at & 63)) & 1 == 0 {
                    *word ^= bit;
                }
                at += 1;
            }
        }
        Ok(())
    }
}

/// Where a probe gets its rows.
enum Input {
    Batches(SendableRecordBatchStream),
    /// As a snapshot stores them.
    Stored(Box<dyn Iterator<Item = Chunk> + Send>),
}

impl Input {
    async fn next(&mut self) -> Result<Option<Chunk>> {
        match self {
            Self::Batches(input) => Ok(input.try_next().await?.as_ref().map(Chunk::from)),
            Self::Stored(chunks) => {
                // As a scan does: all of its rows may be dropped here.
                tokio::task::coop::consume_budget().await;
                Ok(chunks.next())
            }
        }
    }
}

struct Probe {
    input: Input,
    /// Of the input.
    schema: SchemaRef,
    predicate: Option<Predicate>,
    projection: Option<Vec<usize>>,
    /// With the key's column in the input, and the rows tested and passed.
    tests: Vec<(KeyTest, usize, usize)>,
    task: Arc<TaskContext>,
    output: BatchCoalescer,
    metrics: BaselineMetrics,
    dropped: Count,
}

impl Probe {
    fn push(&mut self, chunk: Chunk) -> Result<()> {
        let rows = chunk.rows;
        // Once the keys have shown to drop most rows, they are tested first:
        // the predicate's columns are then read for the others only.
        let last = self
            .predicate
            .as_ref()
            .filter(|_| self.tests.iter().any(|(_, t, p)| selective(*t, *p)));
        let mut words = match &self.predicate {
            Some(p) if last.is_none() => {
                Predicate::passing(&p.narrow, &p.input(&chunk, &self.schema)?)?
            }
            _ => all(rows),
        };
        let mut left = ones(&words);
        for (test, tested, passed) in &mut self.tests {
            if left == 0 {
                return Ok(());
            }
            // Most rows pass: not worth testing.
            if *tested >= TRIAL_ROWS && *passed as f64 > *tested as f64 * USELESS {
                continue;
            }
            let Some(bitmap) = test.cell.get(&self.task) else {
                continue;
            };
            let field = self.schema.field(test.key);
            let keys = &narrow::widen(&chunk.columns[test.key], field.data_type())?;
            if let Some(nulls) = keys.nulls().filter(|n| n.null_count() > 0) {
                let valid = nulls.inner().bit_chunks();
                for (word, valid) in words.iter_mut().zip(valid.iter_padded()) {
                    *word &= valid;
                }
            }
            with_keys!(keys, |v: &[_]| bitmap.retain(v, &mut words));
            let kept = ones(&words);
            *tested += left;
            *passed += kept;
            self.dropped.add(left - kept);
            left = kept;
        }
        if let Some(predicate) = last
            && left > 0
        {
            predicate.retain(&predicate.input(&chunk, &self.schema)?, &mut words, left)?;
            left = ones(&words);
        }
        if left == 0 {
            return Ok(());
        }
        let chunk = match &self.projection {
            Some(p) => chunk.projected(p),
            None => chunk,
        };
        let schema = self.output.schema();
        if left == rows {
            self.output.push_batch(chunk.batch(&schema, 0, rows)?)?;
            return Ok(());
        }
        let mask = BooleanBuffer::new(Buffer::from_vec(words), 0, rows);
        let mask = BooleanArray::new(mask, None);
        let stored = (chunk.columns.iter().zip(schema.fields()))
            .any(|(c, field)| narrow::is_narrow(c, field.data_type()));
        if stored {
            // Widened after the filter: only the rows that are left.
            let filter = FilterBuilder::new(&mask).optimize().build();
            let columns = chunk.columns.iter().map(|c| filter.filter(c));
            let few = Chunk {
                rows: left,
                columns: columns.collect::<Result<_, _>>()?,
            };
            self.output.push_batch(few.batch(&schema, 0, left)?)?;
        } else {
            let batch = chunk.batch(&schema, 0, rows)?;
            self.output.push_batch_with_filter(batch, &mask)?;
        }
        Ok(())
    }
}

/// Whether a test that let `passed` of `tested` rows through drops most rows.
fn selective(tested: usize, passed: usize) -> bool {
    tested >= TRIAL_ROWS && passed as f64 <= tested as f64 * SELECTIVE
}

fn ones(words: &[u64]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

/// Bits for `rows` rows, all set.
fn all(rows: usize) -> Vec<u64> {
    let mut words = vec![u64::MAX; rows.div_ceil(64)];
    if let (Some(last), tail @ 1..) = (words.last_mut(), rows % 64) {
        *last = (1 << tail) - 1;
    }
    words
}

impl KeyFilterExec {
    fn run(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let filter = self.filter();
        let input = filter.map_or(&self.source, |f| f.input());
        let projection = filter.and_then(|f| f.projection().as_ref().map(|p| p.to_vec()));
        let size = context.session_config().batch_size();
        let probe = Probe {
            schema: input.schema(),
            input: match input.downcast_ref::<BalancedScanExec>() {
                Some(scan) => Input::Stored(Box::new(scan.stored(partition, &context))),
                None => Input::Batches(input.execute(partition, context.clone())?),
            },
            predicate: filter.map(Predicate::new),
            tests: self
                .tests
                .iter()
                .map(|t| {
                    let key = projection.as_ref().map_or(t.key, |p| p[t.key]);
                    let cell = t.cell.clone();
                    (KeyTest { key, cell }, 0, 0)
                })
                .collect(),
            projection,
            task: context,
            output: BatchCoalescer::new(self.source.schema(), size)
                .with_biggest_coalesce_batch_size(Some(size / 2)),
            metrics: BaselineMetrics::new(&self.metrics, partition),
            dropped: MetricBuilder::new(&self.metrics).counter("bitmap_dropped_rows", partition),
        };
        let stream =
            futures::stream::try_unfold((probe, false), |(mut probe, mut done)| async move {
                loop {
                    if let Some(batch) = probe.output.next_completed_batch() {
                        probe.metrics.record_output(batch.num_rows());
                        return Ok(Some((batch, (probe, done))));
                    }
                    if done {
                        return Ok(None);
                    }
                    let next = probe.input.next().await?;
                    let time = probe.metrics.elapsed_compute().clone();
                    let _timer = time.timer();
                    match next {
                        Some(chunk) => probe.push(chunk)?,
                        None => {
                            probe.output.finish_buffered_batch()?;
                            done = true;
                        }
                    }
                }
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.source.schema(),
            stream,
        )))
    }
}

// --- The join ----------------------------------------------------------------

/// A hash join that notes its build's keys in a bitmap, which a
/// [`KeyFilterExec`] on its probe side tests.
#[derive(Debug)]
pub struct KeyBitmapJoinExec {
    /// The join this replaces, over inputs without tests.
    source: Arc<dyn ExecutionPlan>,
    /// The same join, as it runs.
    join: Arc<dyn ExecutionPlan>,
}

fn hash_join(plan: &Arc<dyn ExecutionPlan>) -> &HashJoinExec {
    plan.downcast_ref().expect("a hash join")
}

/// The first pair of plain key columns of supported types.
fn key(join: &HashJoinExec) -> Option<(usize, usize)> {
    join.on().iter().find_map(|(l, r)| {
        let (l, r) = (
            l.downcast_ref::<Column>()?.index(),
            r.downcast_ref::<Column>()?.index(),
        );
        (supported(join.left().schema().field(l).data_type())
            && supported(join.right().schema().field(r).data_type()))
        .then_some((l, r))
    })
}

/// Whether probe rows without a match contribute nothing to `join`.
fn eligible(join: &HashJoinExec) -> Result<bool> {
    Ok(!join.null_aware
        && *join.partition_mode() == PartitionMode::CollectLeft
        && join.null_equality() == NullEquality::NullEqualsNothing
        && join.fetch().is_none()
        && matches!(
            join.join_type(),
            JoinType::Inner
                | JoinType::Left
                | JoinType::LeftSemi
                | JoinType::LeftAnti
                | JoinType::LeftMark
                | JoinType::RightSemi
        )
        && !reads_dynamic_filter(join.right())?)
}

fn is_scan(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let scan = |p: &Arc<dyn ExecutionPlan>| p.is::<DataSourceExec>() || p.is::<BalancedScanExec>();
    scan(plan)
        || plan
            .downcast_ref::<FilterExec>()
            .is_some_and(|f| scan(f.input()))
}

/// A filter over another filter, maybe with key tests: a later stage of a
/// filter in stages (`filter_order`).
fn stage(plan: &Arc<dyn ExecutionPlan>) -> Option<&FilterExec> {
    plan.downcast_ref::<FilterExec>()
        .filter(|f| f.input().is::<FilterExec>() || f.input().is::<KeyFilterExec>())
}

/// `plan` with `test`, on its output column `test.key`, at the scan the
/// column comes from; `None` when an operator between needs the rows the test
/// would drop.
fn push(plan: &Arc<dyn ExecutionPlan>, test: &KeyTest) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if plan.fetch().is_some() {
        return Ok(None);
    }
    if is_scan(plan) {
        return Ok(Some(KeyFilterExec::over(plan.clone(), vec![test.clone()])));
    }
    if let Some(filter) = plan.downcast_ref::<KeyFilterExec>() {
        let mut tests = filter.tests.clone();
        tests.push(test.clone());
        return Ok(Some(KeyFilterExec::over(filter.source.clone(), tests)));
    }
    // To the first stage: the keys drop most rows before any predicate.
    if let Some(filter) = stage(plan) {
        let test = KeyTest {
            key: (filter.projection().as_ref()).map_or(test.key, |p| p[test.key]),
            cell: test.cell.clone(),
        };
        return push(filter.input(), &test)?
            .map(|child| with_children(plan.clone(), vec![child]))
            .transpose();
    }
    if plan.is::<CoalescePartitionsExec>() {
        return push(plan.children()[0], test)?
            .map(|child| with_children(plan.clone(), vec![child]))
            .transpose();
    }
    let nested = plan.downcast_ref::<KeyBitmapJoinExec>();
    let join = nested.map_or(plan, |n| &n.join);
    let Some(hash) = join.downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    // Each output row of these has one row of either side, so that the rows
    // of one key do not depend on those of another.
    if !matches!(hash.join_type(), JoinType::Inner | JoinType::RightSemi) {
        return Ok(None);
    }
    let (side, key) = match join_origins(hash)[test.key] {
        Origin::Left(key) => (0, key),
        Origin::Right(key) => (1, key),
        Origin::Mark => return Ok(None),
    };
    let test = KeyTest {
        key,
        cell: test.cell.clone(),
    };
    let mut children = vec![hash.left().clone(), hash.right().clone()];
    let notes = children[side].downcast_ref::<NoteKeys>();
    let Some(child) = push(notes.map_or(&children[side], |n| &n.input), &test)? else {
        return Ok(None);
    };
    let child = match notes {
        // The same cell, which the tests below the join refer to.
        Some(notes) => Arc::new(NoteKeys {
            input: child,
            test: notes.test.clone(),
        }),
        None => child,
    };
    children[side] = child;
    let join = with_children(join.clone(), children)?;
    Ok(Some(match nested {
        Some(nested) => Arc::new(KeyBitmapJoinExec {
            source: nested.source.clone(),
            join,
        }),
        None => join,
    }))
}

/// `plan` without the tests of joins above it, wherever [`push`] put them.
fn detached(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(filter) = plan.downcast_ref::<KeyFilterExec>() {
        return Ok(match &filter.tests[..] {
            [] => plan,
            _ => filter.source.clone(),
        });
    }
    if let Some(join) = plan.downcast_ref::<KeyBitmapJoinExec>() {
        return KeyBitmapJoinExec::wrap(join.source.clone());
    }
    if !plan.is::<CoalescePartitionsExec>() && !plan.is::<HashJoinExec>() && stage(&plan).is_none()
    {
        return Ok(plan);
    }
    let children: Vec<_> = plan
        .children()
        .into_iter()
        .map(|c| detached(c.clone()))
        .collect::<Result<_>>()?;
    if std::iter::zip(plan.children(), &children).all(|(a, b)| Arc::ptr_eq(a, b)) {
        return Ok(plan);
    }
    with_children(plan, children)
}

/// The hash join that `plan` runs on CPU.
fn cpu_join(plan: &Arc<dyn ExecutionPlan>) -> Option<&HashJoinExec> {
    plan.downcast_ref::<KeyBitmapJoinExec>()
        .map_or(plan, |j| &j.source)
        .downcast_ref()
}

impl KeyBitmapJoinExec {
    /// `source` as a bitmap join, or itself when it cannot be one.
    fn wrap(source: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        let Some(original) = source.downcast_ref::<HashJoinExec>() else {
            return Ok(source);
        };
        let Some((build_key, probe_key)) = key(original) else {
            return Ok(source);
        };
        if !eligible(original)? {
            return Ok(source);
        }
        let cell = Cell::default();
        let test = KeyTest {
            key: probe_key,
            cell: cell.clone(),
        };
        let right = match push(original.right(), &test)? {
            Some(right) => right,
            None => KeyFilterExec::over(original.right().clone(), vec![test]),
        };
        let left = Arc::new(NoteKeys {
            input: original.left().clone(),
            test: KeyTest {
                key: build_key,
                cell,
            },
        });
        // Reset: the copy would share the original's collected build, and a
        // plan that runs again its first run's.
        let join = original
            .builder()
            .with_new_children(vec![left, right])?
            .reset_state()
            .build_exec()?;
        Ok(Arc::new(Self { source, join }))
    }

    /// The join this replaces: the same rows, but for the tests of joins
    /// above it.
    pub(crate) fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.source.clone()
    }
}

impl DisplayAs for KeyBitmapJoinExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KeyBitmapJoinExec: ")?;
        hash_join(&self.source).fmt_as(t, f)
    }
}

impl ExecutionPlan for KeyBitmapJoinExec {
    fn name(&self) -> &'static str {
        "KeyBitmapJoinExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
    }
    /// The inputs as they run.
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        let join = hash_join(&self.join);
        let build = join.left().downcast_ref::<NoteKeys>();
        vec![build.map_or(join.left(), |n| &n.input), join.right()]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![
            Distribution::SinglePartition,
            Distribution::UnspecifiedDistribution,
        ]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        self.source.maintains_input_order()
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.source.apply_expressions(f)
    }
    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.source.dynamic_expressions_produced()
    }
    /// A new join with a new bitmap. Joins above it, rebuilt after it, give
    /// its inputs their tests again.
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let children = children.into_iter().map(detached).collect::<Result<_>>()?;
        Self::wrap(with_children(self.source.clone(), children)?)
    }
    fn metrics(&self) -> Option<MetricsSet> {
        self.join.metrics()
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.join.execute(partition, context)
    }
}

// --- The rewrite -------------------------------------------------------------

/// How many times fewer than the rows to test may pass the filter after it.
const FILTERED: f64 = 4.0;

/// Whether few enough of `join`'s many probe rows are expected to match.
fn pays_off(join: &HashJoinExec, min_rows: u64) -> Result<bool> {
    let Some((build, probe)) = key(join) else {
        return Ok(false);
    };
    if !eligible(join)?
        || estimate::matched(join).is_none_or(|m| m > MAX_MATCHED)
        || estimate::key_range(join.left(), build).is_none_or(|r| r > MAX_RANGE as f64)
    {
        return Ok(false);
    }
    let Some((scan, _)) = scan_of(join.right(), probe) else {
        let rows = estimate::rows(join.right());
        return Ok(rows.is_some_and(|rows| rows >= min_rows as f64));
    };
    // The test comes before the scan's filter, whose place among the stages
    // of a filter is a matter of microseconds.
    let tested = match scan.downcast_ref::<FilterExec>() {
        Some(filter) => estimate::rows(filter.input()),
        None => estimate::rows(&scan),
    };
    Ok(tested.is_some_and(|rows| rows >= min_rows as f64)
        && estimate::rows(&scan).is_some_and(|rows| rows * FILTERED >= min_rows as f64))
}

/// The scan whose rows a test of `plan`'s column would drop, and the column
/// there. Follows [`push`].
fn scan_of(
    plan: &Arc<dyn ExecutionPlan>,
    column: usize,
) -> Option<(Arc<dyn ExecutionPlan>, usize)> {
    if plan.fetch().is_some() {
        return None;
    }
    if is_scan(plan) {
        return Some((plan.clone(), column));
    }
    if let Some(filter) = plan.downcast_ref::<KeyFilterExec>() {
        return Some((filter.source.clone(), column));
    }
    if let Some(filter) = stage(plan) {
        let column = (filter.projection().as_ref()).map_or(column, |p| p[column]);
        return scan_of(filter.input(), column);
    }
    if plan.is::<CoalescePartitionsExec>() {
        return scan_of(plan.children()[0], column);
    }
    let hash = cpu_join(plan)?;
    if !matches!(hash.join_type(), JoinType::Inner | JoinType::RightSemi) {
        return None;
    }
    match join_origins(hash)[column] {
        Origin::Left(key) => scan_of(hash.left(), key),
        Origin::Right(key) => scan_of(hash.right(), key),
        Origin::Mark => None,
    }
}

fn bytes(plan: &Arc<dyn ExecutionPlan>, rows: f64) -> f64 {
    let width: usize = plan
        .schema()
        .fields()
        .iter()
        .map(|f| f.data_type().primitive_width().unwrap_or(16))
        .sum();
    rows * width as f64
}

/// `join`, with the join on its probe side building on its other input, when
/// `join`'s bitmap leaves less of that than of the present build.
fn turned(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let outer = hash_join(plan);
    let (Some((_, probe)), Some(hash)) = (key(outer), cpu_join(outer.right())) else {
        return Ok(None);
    };
    let Origin::Right(column) = join_origins(hash)[probe] else {
        return Ok(None);
    };
    if *hash.join_type() != JoinType::Inner
        || !eligible(hash)?
        || !is_scan(hash.right())
        || column >= hash.right().schema().fields().len()
        || plan.output_ordering().is_some()
    {
        return Ok(None);
    }
    let (Some(build), Some(rows), Some(matched)) = (
        estimate::rows(hash.left()),
        estimate::rows(hash.right()),
        estimate::matched(outer),
    ) else {
        return Ok(None);
    };
    if bytes(hash.right(), rows * matched) * TURN_GAIN > bytes(hash.left(), build) {
        return Ok(None);
    }
    // The present build was collected for this join alone. The operators above
    // must find as many partitions, with nothing said about their rows.
    let parted = match hash.left().downcast_ref::<CoalescePartitionsExec>() {
        Some(c) if c.fetch().is_none() => c.input().clone(),
        _ => return Ok(None),
    };
    if !matches!(
        hash.right().output_partitioning(),
        Partitioning::UnknownPartitioning(n)
            if *n == parted.output_partitioning().partition_count()
    ) {
        return Ok(None);
    }
    let scan = Arc::new(CoalescePartitionsExec::new(hash.right().clone()));
    // Reset, as a join with a dynamic filter, which nothing here reads, cannot
    // be swapped.
    let inner = hash
        .builder()
        .with_new_children(vec![parted, scan])?
        .reset_state()
        .build()?
        .swap_inputs(PartitionMode::CollectLeft)?;
    if inner.schema() != outer.right().schema() || !inner.is::<HashJoinExec>() {
        return Ok(None);
    }
    Ok(Some(with_children(
        plan.clone(),
        vec![outer.left().clone(), KeyBitmapJoinExec::wrap(inner)?],
    )?))
}

/// Whether `plan` is a filter that would have all rows of its scan widened.
fn widens(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let filter = plan.downcast_ref::<FilterExec>();
    filter.is_some_and(|filter| {
        let scan = filter.input().downcast_ref::<BalancedScanExec>();
        scan.is_some_and(BalancedScanExec::is_narrow)
            && filter.fetch().is_none()
            && !changes_between_reads(filter.predicate())
    })
}

/// Replace the collected joins with `min_rows` probe rows or more where a
/// bitmap is expected to drop many of them, and the filters over narrow
/// columns.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    let plan = plan
        .transform_up(|plan| {
            let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::no(plan));
            };
            if !pays_off(join, min_rows)? {
                return Ok(Transformed::no(plan));
            }
            let join = KeyBitmapJoinExec::wrap(turned(&plan)?.unwrap_or_else(|| plan.clone()))?;
            let changed = !Arc::ptr_eq(&join, &plan);
            Ok(Transformed::new_transformed(join, changed))
        })?
        .data;
    // After the joins, which look for the filters themselves.
    narrow_filters(plan)
}

/// `plan` with the filters that [`widens`] finds as [`KeyFilterExec`]s. A
/// join above one is rebuilt, and gives its probe side the tests again.
fn narrow_filters(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan
        .transform_up(|plan| {
            Ok(match widens(&plan) {
                true => Transformed::yes(KeyFilterExec::over(plan, vec![])),
                false => Transformed::no(plan),
            })
        })?
        .data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{future::poll_fn, pin::pin};

    /// A query whose rows are all dropped here can be stopped.
    #[tokio::test]
    async fn stored_rows_give_the_thread_back() {
        let chunk = Chunk {
            rows: 0,
            columns: vec![],
        };
        let mut input = Input::Stored(Box::new(std::iter::repeat_n(chunk, 1000)));
        let mut all = pin!(async { while input.next().await.unwrap().is_some() {} });
        let mut given = 0;
        poll_fn(|cx| {
            let polled = all.as_mut().poll(cx);
            given += usize::from(polled.is_pending());
            polled
        })
        .await;
        assert!(given > 0);
    }
}
