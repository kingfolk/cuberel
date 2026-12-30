//! ORDER BY without a limit, or with one that keeps many rows, on the CPU.
//!
//! DataFusion sorts the rows of each partition by comparing them, and merges
//! the partitions on one thread. With millions of rows most of the time goes
//! to that merge. [`RadixSortExec`] replaces both, or the sort of each
//! partition below a window function:
//!
//! 1. One task per input partition collects its rows.
//! 2. The rows are cut into chunks. For each chunk, a task finds the range of
//!    every sort expression, and then makes each row an integer that has the
//!    order of the sort expressions, see [`keys`].
//! 3. Some of the integers, sorted, are the bounds of buckets that get about
//!    [`BUCKET`] rows each. Every chunk is scattered into them.
//! 4. A task per bucket sorts its integers with a radix sort, orders the rows
//!    that these cannot tell apart by further ones, and collects the columns.
//!    The buckets are in order, so nothing is left to merge.
//!
//! With a limit, only the buckets that have rows of the result are sorted. Rows
//! that an OFFSET skips are never collected. DataFusion keeps the first rows in
//! a heap for each partition, which is faster while they are few: see
//! [`MOST_PER_ROW`].
//!
//! [`super::first_rows`] only wants the first row of every group. Then the
//! others are left out of the buckets, see [`RadixSortExec::first_of`].
//!
//! Without further threads, as in a browser, the same steps run one after the
//! other, with a pause after each piece of work.
//!
//! The rows are held in memory, reserved in the query's pool. If they do not
//! fit, they are handed on to the operators that this one replaces, which can
//! spill.
use super::{exec::with_children, first_rows::FirstRowsExec, scan::pause, sizes::own_bytes};
use ::datafusion::{
    arrow::{
        compute::{LexicographicalComparator, SortColumn, concat, interleave, take_record_batch},
        row::{RowConverter, SortField},
    },
    common::{
        Result, Statistics,
        runtime::SpawnedTask,
        stats::Precision,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    error::DataFusionError,
    execution::{
        SendableRecordBatchStream, TaskContext,
        memory_pool::{MemoryConsumer, MemoryReservation},
    },
    physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr, expressions::Column as ByColumn},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        execution_plan::CardinalityEffect,
        limit::GlobalLimitExec,
        metrics::{
            BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time,
        },
        projection::ProjectionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        statistics::{ChildStats, StatisticsArgs, StatisticsContext},
        stream::RecordBatchStreamAdapter,
        streaming::{PartitionStream, StreamingTableExec},
    },
};
use arrow_array::{
    Array, ArrayRef, GenericByteViewArray, RecordBatch, RecordBatchOptions, UInt32Array,
    cast::AsArray,
    types::{BinaryViewType, ByteViewType, StringViewType},
};
use arrow_buffer::{BooleanBufferBuilder, Buffer, NullBuffer};
use arrow_schema::{DataType, SchemaRef, SortOptions};
use futures::{StreamExt, TryFutureExt, TryStreamExt, stream::BoxStream};
use keys::{Column, Key, Layout};
use std::{
    collections::HashMap,
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

pub(super) use keys::has_order;

mod keys;

/// Rows of a bucket, whose integers then fit the L2 cache.
const BUCKET: usize = 1 << 15;
const MOST_BUCKETS: usize = 1 << 10;
/// Sampled integers per bucket.
const SAMPLES: usize = 32;
/// Rows of a chunk.
const CHUNKS: Range<usize> = 1 << 16..1 << 20;
/// Bits that one pass sorts by.
const DIGIT: u32 = 11;
/// With more passes than this, comparing the integers is faster.
const MOST_PASSES: usize = 6;
/// More integers for rows that are equal by the first one.
const MOST_LAYOUTS: usize = 6;
/// Memory for each row besides its columns.
const ROW_BYTES: usize = 40;
/// Rows of the input for each one up to the end of a limit, above which a heap
/// of the first rows is faster. With 1.5 and 6 million rows both take the same
/// time at 600 for `SELECT *`, and at 1350 or more for two columns.
const MOST_PER_ROW: usize = 600;
/// The same for an input that comes in about the right order. A heap then takes
/// few rows but the first ones, and a scan that knows the last of these leaves
/// out whole blocks.
const MOST_PER_ORDERED_ROW: usize = 60;
/// Rows of a batch that are compared to know whether it does.
const COMPARED: usize = 64;

/// A [`SortExec`], together with a [`SortPreservingMergeExec`] and a
/// [`GlobalLimitExec`] above it.
#[derive(Debug)]
pub(crate) struct RadixSortExec {
    /// What this replaces.
    source: Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
    by: LexOrdering,
    /// Whether all input partitions become one.
    merges: bool,
    /// Which of the sorted rows are returned.
    kept: Range<usize>,
    /// If not 0, a row may be left out when the one before it has equal values
    /// of so many first sort expressions.
    groups: usize,
    metrics: ExecutionPlanMetricsSet,
}

impl RadixSortExec {
    /// `None` for another plan, and for a sort that this cannot do.
    fn try_new(plan: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let limit = plan.downcast_ref::<GlobalLimitExec>();
        let below = limit.map_or(plan, |limit| limit.input());
        let merge = below.downcast_ref::<SortPreservingMergeExec>();
        let sort = merge.map_or(below, |merge| merge.input());
        let sort = sort.downcast_ref::<SortExec>()?;
        let input = sort.input();
        let by = sort.expr();
        let first = |fetch: Option<usize>| fetch.unwrap_or(usize::MAX);
        let start = limit.map_or(0, GlobalLimitExec::skip);
        let end = start.saturating_add(first(limit.and_then(GlobalLimitExec::fetch)));
        let end = end.min(first(merge.and_then(|merge| merge.fetch())));
        // The first rows of each partition, which the result is part of.
        let each = first(sort.fetch());
        let end = if merge.is_some() { end } else { end.min(each) };
        let ordered = input.equivalence_properties().ordering_satisfy(by.clone());
        let first = by.first().expr.data_type(&input.schema()).ok()?;
        if merge.is_some_and(|merge| merge.expr() != by)
            || each < end
            || input.boundedness().is_unbounded()
            || ordered.unwrap_or(true)
            || !has_order(&first)
        {
            return None;
        }
        // DataFusion compares by the same rows.
        let fields = by
            .iter()
            .map(|by| sort_field(by.expr.as_ref(), by.options, &input.schema()));
        let fields = fields.collect::<Result<Vec<_>>>().ok()?;
        RowConverter::supports_fields(&fields).then(|| Self {
            source: plan.clone(),
            input: input.clone(),
            by: by.clone(),
            merges: merge.is_some(),
            kept: start.min(end)..end,
            groups: 0,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// `plan` for a parent that only looks at the first of all rows that are
    /// equal by the first `groups` sort expressions. It gets each of these, and
    /// maybe others. `None` if `plan` is no sort that this module does.
    pub(super) fn first_of(
        plan: &Arc<dyn ExecutionPlan>,
        groups: usize,
        min_rows: u64,
    ) -> Option<Self> {
        let sort = Self::try_new(plan).filter(|sort| sort.pays(min_rows))?;
        let all = sort.kept == (0..usize::MAX) && groups <= sort.by.len();
        Some(Self {
            groups: if all { groups } else { 0 },
            ..sort
        })
    }

    /// Whether this may be faster than what it replaces: not when the input has
    /// certainly fewer than `min_rows` rows, or too many for few first ones.
    fn pays(&self, min_rows: u64) -> bool {
        let most = self.most_rows() as u64;
        match super::global::row_bound(&self.input, 0) {
            Ok(rows) => (min_rows..=most).contains(&rows),
            Err(_) => min_rows <= most,
        }
    }

    /// With more rows than this, a heap finds the first ones faster.
    fn most_rows(&self) -> usize {
        self.kept.end.saturating_mul(MOST_PER_ROW)
    }

    /// The number of rows to skip, and of those to return after them.
    fn limit(&self) -> (usize, Option<usize>) {
        let Range { start, end } = self.kept;
        (start, (end < usize::MAX).then(|| end - start))
    }

    pub(crate) fn expr(&self) -> &LexOrdering {
        &self.by
    }

    /// The same, without what was measured.
    fn again(&self) -> Self {
        Self {
            source: self.source.clone(),
            input: self.input.clone(),
            by: self.by.clone(),
            merges: self.merges,
            kept: self.kept.clone(),
            groups: self.groups,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// The operators that this replaces, with another input.
    fn source_above(&self, input: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        fn above(
            plan: &Arc<dyn ExecutionPlan>,
            mut input: Arc<dyn ExecutionPlan>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            if !plan.is::<SortExec>() {
                input = above(plan.children()[0], input)?;
            }
            with_children(plan.clone(), vec![input])
        }
        above(&self.source, input)
    }
}

fn sort_field(
    expr: &dyn PhysicalExpr,
    options: SortOptions,
    schema: &SchemaRef,
) -> Result<SortField> {
    Ok(SortField::new_with_options(
        expr.data_type(schema)?,
        options,
    ))
}

impl DisplayAs for RadixSortExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { by, merges, .. } = self;
        write!(
            f,
            "RadixSortExec: expr=[{by}], preserve_partitioning=[{}]",
            !merges
        )?;
        let (skip, fetch) = self.limit();
        if self.groups > 0 {
            write!(f, ", first of groups by {}", self.groups)?;
        }
        if skip > 0 {
            write!(f, ", skip={skip}")?;
        }
        fetch.map_or(Ok(()), |fetch| write!(f, ", fetch={fetch}"))
    }
}

impl ExecutionPlan for RadixSortExec {
    fn name(&self) -> &'static str {
        "RadixSortExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for by in self.by.iter() {
            if f(&by.expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let source = self.source_above(children.swap_remove(0))?;
        // An input that has the order needs no sort.
        Ok(match Self::try_new(&source) {
            Some(exec) => Arc::new(Self {
                groups: self.groups,
                ..exec
            }),
            None => source,
        })
    }
    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        // Of the sort, which runs if the rows are handed on.
        let mut plan = &self.source;
        while !plan.is::<SortExec>() {
            plan = plan.children()[0];
        }
        plan.dynamic_expressions_produced()
    }
    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        // The filter of a sort with a limit remembers which rows it kept.
        fn reset(plan: &Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
            if plan.is::<SortExec>() {
                return plan.clone().reset_state();
            }
            let below = reset(plan.children()[0])?;
            with_children(plan.clone(), vec![below])
        }
        let mut again = self.again();
        again.source = reset(&self.source)?;
        Ok(Arc::new(again))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition.filter(|_| !self.merges))]
    }
    fn statistics_from_inputs(
        &self,
        inputs: &[Arc<Statistics>],
        _: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let (skip, fetch) = self.limit();
        let rows = Statistics::clone(&inputs[0]);
        let rows = rows.with_fetch(fetch, skip, 1)?;
        Ok(Arc::new(match self.groups {
            0 => rows,
            _ => rows.to_inexact(),
        }))
    }
    fn fetch(&self) -> Option<usize> {
        self.limit().1
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        match self.limit() {
            (0, None) if self.groups == 0 => CardinalityEffect::Equal,
            _ => CardinalityEffect::LowerEqual,
        }
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let inputs = match self.merges {
            true => 0..self.input.output_partitioning().partition_count(),
            false => partition..partition + 1,
        };
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let full = Arc::new(Full {
            rows: AtomicUsize::new(0),
            most: AtomicUsize::new(self.most_rows()),
            found: AtomicBool::new(false),
        });
        let collecting = inputs.map(|partition| {
            let input = self.input.execute(partition, context.clone())?;
            let held = MemoryConsumer::new(format!("RadixSortExec[{partition}]"))
                .with_can_spill(true)
                .register(context.memory_pool());
            Ok(collect(self.again(), input, held, full.clone()))
        });
        let collecting = collecting.collect::<Result<Vec<_>>>()?;
        let run = Run {
            sort: Arc::new(self.again()),
            // Other partitions have the other threads.
            tasks: match self.source.output_partitioning().partition_count() {
                1 => context.session_config().target_partitions(),
                _ => 1,
            },
            context,
            time: metrics.elapsed_compute().clone(),
            handed_on: MetricBuilder::new(&self.metrics).global_counter("handed_on"),
        };
        let sorted = run.start(collecting).try_flatten_stream();
        let sorted = sorted.inspect_ok(move |batch| metrics.record_output(batch.num_rows()));
        let sorted = RecordBatchStreamAdapter::new(self.schema(), sorted);
        Ok(Box::pin(sorted))
    }
}

/// Whether the rows are left to other operators, for all input partitions.
struct Full {
    /// How many there are so far.
    rows: AtomicUsize,
    /// With more of them, they are.
    most: AtomicUsize,
    found: AtomicBool,
}

/// The rows of an input partition.
struct Collected {
    batches: Vec<RecordBatch>,
    /// What comes after them, when they are left to other operators.
    rest: Option<SendableRecordBatchStream>,
    held: MemoryReservation,
}

/// Reads `input` until its end, or until `full` is found because there are too
/// many rows, or some partition had no memory.
async fn collect(
    sort: RadixSortExec,
    mut input: SendableRecordBatchStream,
    held: MemoryReservation,
    full: Arc<Full>,
) -> Result<Collected> {
    let mut batches = vec![];
    // Whether it is unknown if the rows are in order, and matters.
    let mut unknown = sort.kept.end < usize::MAX;
    while let Some(batch) = input.next().await {
        let batch = batch?;
        if batch.num_rows() == 0 {
            continue;
        }
        let rows = full.rows.fetch_add(batch.num_rows(), Ordering::Relaxed) + batch.num_rows();
        if unknown && batch.num_rows() >= COMPARED {
            unknown = false;
            if in_order(&batch, &sort.by) {
                let most = sort.kept.end.saturating_mul(MOST_PER_ORDERED_ROW);
                full.most.fetch_min(most, Ordering::Relaxed);
                let all = StatisticsContext::new();
                let all = all.compute(sort.input.as_ref(), &StatisticsArgs::new())?;
                if matches!(all.num_rows, Precision::Exact(rows) if rows > most) {
                    full.found.store(true, Ordering::Relaxed);
                }
            }
        }
        let few = rows <= full.most.load(Ordering::Relaxed);
        let fits = few && held.try_grow(bytes(&batch)).is_ok();
        batches.push(batch);
        if !fits {
            full.found.store(true, Ordering::Relaxed);
        }
        if full.found.load(Ordering::Relaxed) {
            let rest = Some(input);
            return Ok(Collected {
                batches,
                rest,
                held,
            });
        }
    }
    let rest = None;
    Ok(Collected {
        batches,
        rest,
        held,
    })
}

/// Whether nearly all of some rows of `batch` come after the one before.
fn in_order(batch: &RecordBatch, by: &LexOrdering) -> bool {
    let rows = batch.num_rows();
    let places = (0..COMPARED).map(|at| (at * rows / COMPARED) as u32);
    let compare = || -> Result<usize> {
        let sample = take_record_batch(batch, &UInt32Array::from_iter_values(places))?;
        let columns = by.iter().map(|by| {
            Ok(SortColumn {
                values: by.expr.evaluate(&sample)?.into_array(COMPARED)?,
                options: Some(by.options),
            })
        });
        let columns = columns.collect::<Result<Vec<_>>>()?;
        let compare = LexicographicalComparator::try_new(&columns)?;
        let pairs = (1..COMPARED).filter(|&at| compare.compare(at - 1, at).is_le());
        Ok(pairs.count())
    };
    compare().is_ok_and(|right| right * 10 >= (COMPARED - 1) * 9)
}

/// What a sort holds for `batch`.
fn bytes(batch: &RecordBatch) -> usize {
    own_bytes(batch) + batch.num_rows() * ROW_BYTES
}

/// `work` for each of `items`, on up to `tasks` threads. The results are in
/// order, and only as many as `tasks` ahead of what is read.
fn each<T: Send + 'static, R: Send + 'static>(
    tasks: usize,
    items: impl IntoIterator<Item = T, IntoIter: Send + 'static>,
    work: impl Fn(T) -> Result<R> + Send + Sync + 'static,
) -> BoxStream<'static, Result<R>> {
    let items = futures::stream::iter(items);
    let work = Arc::new(work);
    let started = move |item| {
        let work = work.clone();
        async move { work(item) }
    };
    if tasks > 1 {
        let spawned = move |item| SpawnedTask::spawn(started(item)).join_unwind();
        let failed = |e| DataFusionError::ExecutionJoin(Box::new(e));
        let results = items.map(spawned).buffered(tasks);
        return results.map(move |r| r.map_err(failed).flatten()).boxed();
    }
    let paused = move |item| {
        let result = started(item);
        async move {
            let result = result.await;
            pause().await;
            result
        }
    };
    items.then(paused).boxed()
}

/// One execution of a [`RadixSortExec`].
struct Run {
    sort: Arc<RadixSortExec>,
    tasks: usize,
    context: Arc<TaskContext>,
    time: Time,
    /// How often the sort was left to other operators.
    handed_on: Count,
}

/// Some of the rows, and their sort expressions.
struct Chunk {
    rows: RecordBatch,
    by: Vec<Column>,
}

type Batches = BoxStream<'static, Result<RecordBatch>>;

impl Run {
    async fn start(
        mut self,
        mut collecting: Vec<impl Future<Output = Result<Collected>> + Send + 'static>,
    ) -> Result<Batches> {
        let collected = if collecting.len() > 1 {
            let tasks: Vec<_> = collecting.into_iter().map(SpawnedTask::spawn).collect();
            let mut collected = vec![];
            for task in tasks {
                let done = task.join_unwind().await;
                collected.push(done.map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??);
            }
            collected
        } else {
            match collecting.pop() {
                Some(only) => vec![only.await?],
                None => vec![],
            }
        };
        if collected.iter().any(|c| c.rest.is_some()) {
            return self.hand_on(collected);
        }
        let (mut batches, mut held) = (vec![], vec![]);
        for part in collected {
            batches.extend(part.batches);
            held.push(part.held);
        }
        let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        if rows <= 2 * BUCKET {
            self.tasks = 1;
        }

        let size = (rows / (2 * self.tasks)).clamp(CHUNKS.start, CHUNKS.end);
        let (sort, time) = (self.sort.clone(), self.time.clone());
        let chunks = each(self.tasks, cut(batches, size), move |batches| {
            let _timer = time.timer();
            let rows = joined(&sort.schema(), batches)?;
            let by = sort.by.iter().map(|by| {
                let array = by.expr.evaluate(&rows)?.into_array(rows.num_rows())?;
                Ok(Column::new(array))
            });
            let by = by.collect::<Result<_>>()?;
            Ok(Chunk { rows, by })
        });
        let chunks: Arc<Vec<Chunk>> = Arc::new(chunks.try_collect().await?);
        if chunks.is_empty() {
            return Ok(futures::stream::empty().boxed());
        }

        let layout = self.layout(&chunks).await?;
        match layout.bits + layout.number_bits() < u64::BITS {
            true => self.sorted::<u64>(chunks, layout, rows, held).await,
            false => self.sorted::<u128>(chunks, layout, rows, held).await,
        }
    }

    async fn layout(&self, chunks: &Arc<Vec<Chunk>>) -> Result<Layout> {
        let columns: Vec<_> = chunks.iter().map(|chunk| &chunk.by[..]).collect();
        let options: Vec<_> = self.sort.by.iter().map(|by| by.options).collect();
        let (layout, long) = Layout::new(&columns, &options, vec![]);
        // Numbers for these strings may leave room for all.
        if layout.tied.is_none() || long.is_empty() {
            return Ok(layout);
        }
        let mut numbered = vec![];
        for at in long {
            let (chunks, time) = (chunks.clone(), self.time.clone());
            let strings = each(self.tasks, 0..chunks.len(), move |chunk| {
                let _timer = time.timer();
                keys::strings(&chunks[chunk].by[at])
            });
            let strings: Vec<_> = strings.try_collect().await?;
            if let Some(strings) = strings.into_iter().collect::<Option<_>>() {
                numbered.push((at, strings));
            }
        }
        Ok(Layout::new(&columns, &options, numbered).0)
    }

    async fn sorted<K: Key>(
        self,
        chunks: Arc<Vec<Chunk>>,
        layout: Layout,
        rows: usize,
        held: Vec<MemoryReservation>,
    ) -> Result<Batches> {
        let columns: Vec<_> = chunks.iter().map(|chunk| &chunk.by[..]).collect();
        let options: Vec<_> = self.sort.by.iter().map(|by| by.options).collect();
        let mut more: Vec<Layout> = vec![];
        while more.len() < MOST_LAYOUTS
            && let Some(next) = more.last().unwrap_or(&layout).next(&columns, &options)
        {
            more.push(next);
        }
        let layout = Arc::new(layout);
        let encoded = each(self.tasks, 0..chunks.len(), {
            let (chunks, layout, time) = (chunks.clone(), layout.clone(), self.time.clone());
            move |chunk| {
                let _timer = time.timer();
                let mut keys = layout.numbered::<K>(&chunks[chunk].by, chunk);
                turn(&mut keys, layout.number_bits());
                Ok(keys)
            }
        });
        let encoded: Vec<Vec<K>> = encoded.try_collect().await?;
        let count = match rows > 2 * BUCKET {
            true => rows.div_ceil(BUCKET).min(MOST_BUCKETS),
            false => 1,
        };
        let bounds = Bounds::sampled(&encoded, &layout, count);
        // Many rows are equal by their integers, and one thread would have to
        // order them all.
        if bounds.largest > (count / 8).max(4) && self.tasks > 1 {
            let mut parts: Vec<_> = held.into_iter().map(|held| (vec![], held)).collect();
            let count = parts.len();
            for (at, chunk) in chunks.iter().enumerate() {
                parts[at % count].0.push(chunk.rows.clone());
            }
            let parts = parts.into_iter().map(|(batches, held)| Collected {
                batches,
                rest: None,
                held,
            });
            return self.hand_on(parts.collect());
        }
        let buckets = bounds.count;
        let time = self.time.clone();
        let parts = each(self.tasks, encoded, move |keys| {
            let _timer = time.timer();
            Ok(Scattered::new(keys, &bounds))
        });
        let parts: Vec<Scattered<K>> = parts.try_collect().await?;
        // The buckets with rows that are returned, and which of theirs these are.
        let kept = &self.sort.kept;
        let mut end = 0;
        let within = (0..buckets).filter_map(|bucket| {
            let start = end;
            end += parts
                .iter()
                .map(|part| part.rows(bucket).len())
                .sum::<usize>();
            let within = start.max(kept.start)..end.min(kept.end);
            (!within.is_empty()).then(|| (bucket, within.start - start..within.end - start))
        });
        let within: Vec<_> = within.collect();
        let sorted = Buckets {
            parts,
            chunks,
            layout,
            more,
            sort: self.sort.clone(),
            batch_rows: self.context.session_config().batch_size(),
            scratch: Mutex::default(),
            _held: held,
        };
        let time = self.time.clone();
        let batches = each(self.tasks, within, move |(bucket, within)| {
            let _timer = time.timer();
            sorted.bucket(bucket, within)
        });
        let batches = batches.map_ok(|b| futures::stream::iter(b.into_iter().map(Ok)));
        Ok(batches.try_flatten().boxed())
    }

    /// Leaves the sort to the operators that this one replaces.
    fn hand_on(self, collected: Vec<Collected>) -> Result<Batches> {
        self.handed_on.add(1);
        let schema = self.sort.schema();
        // Those operators need memory before they take the first row, and reserve
        // each batch that they take. So what is held for the rows is given back
        // at once, and until they are read nobody counts them.
        let partitions = collected.into_iter().map(|c| {
            let batches = futures::stream::iter(c.batches.into_iter().map(Ok));
            let rows = match c.rest {
                Some(rest) => batches.chain(rest).boxed(),
                None => batches.boxed(),
            };
            let (rows, schema) = (Mutex::new(Some(rows)), schema.clone());
            Arc::new(Handed { schema, rows }) as Arc<dyn PartitionStream>
        });
        let input = StreamingTableExec::try_new(
            schema.clone(),
            partitions.collect(),
            None,
            [],
            false,
            None,
        )?;
        let source = self.sort.source_above(Arc::new(input))?;
        Ok(source.execute(0, self.context)?.boxed())
    }
}

/// Rows of an input partition, which can be read once.
struct Handed {
    schema: SchemaRef,
    rows: Mutex<Option<Batches>>,
}

impl fmt::Debug for Handed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Handed")
    }
}

impl PartitionStream for Handed {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }
    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        let rows = self.rows.lock().unwrap().take();
        let rows = rows.unwrap_or_else(|| futures::stream::empty().boxed());
        Box::pin(RecordBatchStreamAdapter::new(self.schema.clone(), rows))
    }
}

/// `batches` in groups of about `size` rows. Larger ones are cut.
fn cut(batches: Vec<RecordBatch>, size: usize) -> Vec<Vec<RecordBatch>> {
    let mut groups = vec![];
    let (mut group, mut rows) = (vec![], 0);
    for batch in batches {
        let mut start = 0;
        while start < batch.num_rows() {
            let len = (size - rows).min(batch.num_rows() - start);
            group.push(batch.slice(start, len));
            start += len;
            rows += len;
            if rows == size {
                groups.push(std::mem::take(&mut group));
                rows = 0;
            }
        }
    }
    if rows > 0 {
        groups.push(group);
    }
    groups
}

/// Bytes a view holds itself.
const INLINE: u32 = 12;

/// `batches` as one.
fn joined(schema: &SchemaRef, mut batches: Vec<RecordBatch>) -> Result<RecordBatch> {
    if batches.len() == 1 {
        return Ok(batches.swap_remove(0));
    }
    let rows = batches.iter().map(RecordBatch::num_rows).sum();
    let columns = (0..schema.fields().len()).map(|at| {
        let arrays: Vec<&dyn Array> = batches.iter().map(|b| b.column(at).as_ref()).collect();
        Ok(match arrays[0].data_type() {
            DataType::Utf8View => joined_views::<StringViewType>(&arrays, rows),
            DataType::BinaryView => joined_views::<BinaryViewType>(&arrays, rows),
            _ => concat(&arrays)?,
        })
    });
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    let columns = columns.collect::<Result<_>>()?;
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &options,
    )?)
}

/// `arrays` as one. Many are slices of the same array, and Arrow's `concat`
/// would list its buffers once for each. Strings that are few of those in the
/// buffers are copied out of them.
fn joined_views<T: ByteViewType>(arrays: &[&dyn Array], rows: usize) -> ArrayRef {
    let mut buffers: Vec<Buffer> = vec![];
    let mut known = HashMap::new();
    let mut places: Vec<u128> = vec![];
    let mut last: &[Buffer] = &[];
    let mut views = Vec::with_capacity(rows);
    let mut used = 0;
    for array in arrays {
        let array = array.as_byte_view::<T>();
        let own = array.data_buffers();
        let same = |(a, b): (&Buffer, &Buffer)| a.as_ptr() == b.as_ptr() && a.len() == b.len();
        if own.len() != last.len() || !own.iter().zip(last).all(same) {
            places.clear();
            places.extend(own.iter().map(|buffer| {
                let place = known.entry((buffer.as_ptr() as usize, buffer.len()));
                *place.or_insert_with(|| {
                    buffers.push(buffer.clone());
                    buffers.len() as u128 - 1
                })
            }));
            last = own;
        }
        views.extend(array.views().iter().map(|&view| {
            // The length, four bytes, the number of the buffer, the offset.
            let len = view as u32;
            if len <= INLINE {
                return view;
            }
            used += len as usize;
            let buffer = (view >> 64) as u32;
            (view & !(u128::from(u32::MAX) << 64)) | places[buffer as usize] << 64
        }));
    }
    let nulls = arrays.iter().any(|a| a.null_count() > 0).then(|| {
        let mut nulls = BooleanBufferBuilder::new(rows);
        for array in arrays {
            match array.nulls() {
                Some(some) => nulls.append_buffer(some.inner()),
                None => nulls.append_n(array.len(), true),
            }
        }
        NullBuffer::new(nulls.finish())
    });
    let all: usize = buffers.iter().map(Buffer::len).sum();
    // SAFETY: every view is one of a valid array, and has the number that the
    // same buffer has here.
    let array =
        unsafe { GenericByteViewArray::<T>::new_unchecked(views.into(), buffers.into(), nulls) };
    Arc::new(match all > 2 * used + (1 << 20) {
        true => array.gc(),
        false => array,
    })
}

/// Rows often have the opposite order, such as by time with the latest first.
/// Put their integers in order then. Equal ones, besides their lowest `low`
/// bits, stay as they are.
fn turn<K: Key>(keys: &mut [K], low: u32) {
    if !keys.is_sorted_by(|&a, &b| a >> low >= b >> low) {
        return;
    }
    keys.reverse();
    for equal in keys.chunk_by_mut(|&a, &b| a >> low == b >> low) {
        equal.reverse();
    }
}

/// What separates the buckets.
struct Bounds<K> {
    /// Sorted, and as many as a full binary tree has.
    bounds: Vec<K>,
    /// How many buckets there are.
    count: usize,
    /// Buckets that the largest one is as large as.
    largest: usize,
}

impl<K: Key> Bounds<K> {
    /// Bounds for about `count` buckets.
    fn sampled(encoded: &[Vec<K>], layout: &Layout, count: usize) -> Self {
        let mut starts = vec![0];
        for keys in encoded {
            starts.push(starts[starts.len() - 1] + keys.len() as u64);
        }
        let rows = starts[encoded.len()];
        let samples = if count > 1 { count * SAMPLES } else { 0 };
        let samples = (0..samples as u64).map(|sample| {
            // Spread over all rows, in no step that the data could have.
            let row = (sample.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 16) % rows;
            let chunk = starts.partition_point(|&start| start <= row) - 1;
            encoded[chunk][(row - starts[chunk]) as usize]
        });
        let mut samples: Vec<K> = samples.collect();
        samples.sort_unstable();
        let mut bounds: Vec<K> = samples.into_iter().step_by(SAMPLES).skip(1).collect();
        let mut largest = 1;
        if layout.tied.is_some() {
            // Rows that are equal by their integers stay together.
            let low = layout.number_bits();
            bounds.iter_mut().for_each(|b| *b = *b >> low << low);
            let equal = bounds.chunk_by(|a, b| a == b).map(<[K]>::len);
            largest = equal.max().unwrap_or(1);
            bounds.dedup();
        }
        let count = bounds.len() + 1;
        bounds.resize(count.next_power_of_two() - 1, K::MAX);
        Self {
            bounds,
            count,
            largest,
        }
    }

    /// How many bounds are not above `key`.
    #[inline(always)]
    fn bucket(&self, key: K) -> usize {
        let (mut bucket, mut half) = (0, self.bounds.len() / 2 + 1);
        while half > 0 && !self.bounds.is_empty() {
            bucket += if self.bounds[bucket + half - 1] <= key {
                half
            } else {
                0
            };
            half /= 2;
        }
        bucket
    }
}

/// The integers of a chunk by bucket.
struct Scattered<K> {
    keys: Vec<K>,
    /// Where each bucket starts, then the end.
    starts: Vec<u32>,
}

impl<K: Key> Scattered<K> {
    fn new(keys: Vec<K>, bounds: &Bounds<K>) -> Self {
        let mut starts = vec![0; bounds.count + 1];
        if bounds.count == 1 {
            starts[1] = keys.len() as u32;
            return Self { keys, starts };
        }
        if keys.is_sorted() {
            let below = |bucket| match bucket {
                0 => 0,
                _ if bucket == bounds.count => keys.len(),
                _ => keys.partition_point(|&key| key < bounds.bounds[bucket - 1]),
            };
            starts = (0..=bounds.count).map(|b| below(b) as u32).collect();
            return Self { keys, starts };
        }
        let buckets: Vec<u16> = keys.iter().map(|&key| bounds.bucket(key) as u16).collect();
        for &bucket in &buckets {
            starts[bucket as usize + 1] += 1;
        }
        for at in 1..starts.len() {
            starts[at] += starts[at - 1];
        }
        let mut next = starts.clone();
        let mut out = vec![K::default(); keys.len()];
        for (&key, &bucket) in keys.iter().zip(&buckets) {
            let next = &mut next[bucket as usize];
            out[*next as usize] = key;
            *next += 1;
        }
        Self { keys: out, starts }
    }

    /// Where the rows of a bucket are.
    fn rows(&self, bucket: usize) -> Range<usize> {
        self.starts[bucket] as usize..self.starts[bucket + 1] as usize
    }
}

/// Memory for one bucket after the other. New memory for each would cost more
/// than the sort.
#[derive(Default)]
struct Scratch<K> {
    keys: Vec<K>,
    other: Vec<K>,
    rows: Vec<(usize, usize)>,
}

struct Buckets<K> {
    parts: Vec<Scattered<K>>,
    chunks: Arc<Vec<Chunk>>,
    layout: Arc<Layout>,
    /// For the rows that are equal by the layouts before.
    more: Vec<Layout>,
    sort: Arc<RadixSortExec>,
    batch_rows: usize,
    scratch: Mutex<Vec<Scratch<K>>>,
    _held: Vec<MemoryReservation>,
}

impl<K: Key> Buckets<K> {
    /// The rows of a bucket in their order, but only those `within`.
    fn bucket(&self, bucket: usize, within: Range<usize>) -> Result<Vec<RecordBatch>> {
        let parts = self.parts.iter().map(|part| &part.keys[part.rows(bucket)]);
        let unused = self.scratch.lock().unwrap().pop();
        let mut scratch = unused.unwrap_or_default();
        let Scratch { keys, other, rows } = &mut scratch;
        keys.clear();
        parts.for_each(|part| keys.extend_from_slice(part));
        sort(keys, other, self.layout.number_bits());
        if self.layout.tied.is_some() {
            self.settle(keys, other)?;
        }
        rows.clear();
        let groups = Some(self.sort.groups).filter(|&groups| groups > 0);
        match groups.and_then(|groups| self.layout.below(groups)) {
            None => rows.extend(keys[within].iter().map(|&key| self.layout.row(key))),
            Some(below) => {
                let first = |at: &usize| *at == 0 || keys[*at] >> below != keys[*at - 1] >> below;
                let firsts = within.filter(first);
                rows.extend(firsts.map(|at| self.layout.row(keys[at])));
            }
        }
        let schema = self.sort.schema();
        let columns: Vec<Vec<&dyn Array>> = (0..schema.fields().len())
            .map(|at| {
                self.chunks
                    .iter()
                    .map(|c| c.rows.column(at).as_ref())
                    .collect()
            })
            .collect();
        let batches = rows.chunks(self.batch_rows).map(|rows| {
            let columns = columns.iter().map(|arrays| interleave(arrays, rows));
            let columns = columns.collect::<Result<_, _>>()?;
            let options = RecordBatchOptions::new().with_row_count(Some(rows.len()));
            Ok(RecordBatch::try_new_with_options(
                schema.clone(),
                columns,
                &options,
            )?)
        });
        let batches = batches.collect();
        self.scratch.lock().unwrap().push(scratch);
        batches
    }

    /// Order the rows whose integers differ only by their numbers.
    fn settle(&self, keys: &mut [K], before: &mut Vec<K>) -> Result<()> {
        let low = self.layout.number_bits();
        let all = std::iter::once(0..keys.len());
        let mut ties = still_tied(all, |a, b| keys[a] >> low == keys[b] >> low);
        let mut order: Vec<(u128, usize)> = vec![];
        for layout in &self.more {
            let columns = self.tied(keys, &ties, layout.columns())?;
            if columns.is_empty() {
                return Ok(());
            }
            let columns: Vec<_> = columns.into_iter().map(Column::some).collect();
            let more = layout.encode::<u128>(&columns, 0);
            // Where in `more` the row of each place is.
            let mut found = vec![0; keys.len()];
            let mut start = 0;
            for tie in &ties {
                order.clear();
                order.extend(
                    (start..)
                        .zip(&more[start..start + tie.len()])
                        .map(|(at, &m)| (m, at)),
                );
                order.sort_unstable();
                reorder(
                    &mut keys[tie.clone()],
                    before,
                    order.iter().map(|&(_, at)| at - start),
                );
                for (to, &(_, at)) in found[tie.clone()].iter_mut().zip(&order) {
                    *to = at;
                }
                start += tie.len();
            }
            ties = still_tied(ties, |a, b| more[found[a]] == more[found[b]]);
        }
        let Some(from) = self.more.last().unwrap_or(&self.layout).tied else {
            return Ok(());
        };
        let by = &self.sort.by[from.column..];
        let columns = self.tied(keys, &ties, from.column..self.sort.by.len())?;
        if columns.is_empty() {
            return Ok(());
        }
        let schema = self.sort.input.schema();
        let fields = by
            .iter()
            .map(|by| sort_field(by.expr.as_ref(), by.options, &schema));
        let converter = RowConverter::new(fields.collect::<Result<_>>()?)?;
        let rows = converter.convert_columns(&columns)?;
        let mut start = 0;
        let mut order: Vec<usize> = vec![];
        for tie in ties {
            order.clear();
            order.extend(start..start + tie.len());
            order.sort_by(|&a, &b| rows.row(a).cmp(&rows.row(b)));
            reorder(&mut keys[tie], before, order.iter().map(|at| at - start));
            start += order.len();
        }
        Ok(())
    }

    /// Some sort expressions of the rows in `ties`. Empty if there are none.
    fn tied(&self, keys: &[K], ties: &[Range<usize>], by: Range<usize>) -> Result<Vec<ArrayRef>> {
        if ties.is_empty() {
            return Ok(vec![]);
        }
        let rows = ties.iter().flat_map(|tie| &keys[tie.clone()]);
        let rows: Vec<_> = rows.map(|&key| self.layout.row(key)).collect();
        let columns = by.map(|at| {
            let arrays = self.chunks.iter().map(|chunk| chunk.by[at].array.as_ref());
            Ok(interleave(&arrays.collect::<Vec<&dyn Array>>(), &rows)?)
        });
        columns.collect()
    }
}

/// The runs of `equal` places in `ties` that have more than one.
fn still_tied(
    ties: impl IntoIterator<Item = Range<usize>>,
    equal: impl Fn(usize, usize) -> bool,
) -> Vec<Range<usize>> {
    let mut still = vec![];
    for tie in ties {
        let mut start = tie.start;
        for at in tie.start + 1..=tie.end {
            if at == tie.end || !equal(at - 1, at) {
                if at - start > 1 {
                    still.push(start..at);
                }
                start = at;
            }
        }
    }
    still
}

/// `keys` as `order` says where each one was.
fn reorder<K: Key>(keys: &mut [K], before: &mut Vec<K>, order: impl Iterator<Item = usize>) {
    before.clear();
    before.extend_from_slice(keys);
    for (to, from) in keys.iter_mut().zip(order) {
        *to = before[from];
    }
}

/// Sort `keys`. Their lowest `low` bits are in order already for those that are
/// otherwise equal. `other` is memory to use.
fn sort<K: Key>(keys: &mut Vec<K>, other: &mut Vec<K>, low: u32) {
    let Some(&first) = keys.first() else {
        return;
    };
    if keys.is_sorted() {
        return;
    }
    let differ = keys
        .iter()
        .fold(K::default(), |all, &key| all | (key ^ first));
    // Where a digit starts. Between them, all bits are equal.
    let (mut digits, mut from) = (vec![], low);
    while from < K::BITS && differ >> from != K::default() {
        from += (differ >> from).trailing_zeros();
        digits.push(from);
        from += DIGIT;
    }
    // A pass writes and reads a table, too.
    if digits.len() > MOST_PASSES || keys.len() < digits.len() << (DIGIT - 3) {
        keys.sort_unstable();
        return;
    }
    let mask = (1 << DIGIT) - 1;
    let digit = |key: K, from| (key >> from).low() as usize & mask;
    let mut places = vec![[0_u32; 1 << DIGIT]; digits.len()];
    for &key in &*keys {
        for (&from, counts) in digits.iter().zip(&mut places) {
            counts[digit(key, from)] += 1;
        }
    }
    other.resize(keys.len(), K::default());
    for (from, places) in digits.into_iter().zip(&mut places) {
        let mut next = 0;
        for place in places.iter_mut() {
            next += std::mem::replace(place, next);
        }
        for &key in &*keys {
            let place = &mut places[digit(key, from)];
            other[*place as usize] = key;
            *place += 1;
        }
        std::mem::swap(keys, other);
    }
}

/// `plan`, a merge or a limit, with the projection between it and a sort moved
/// above both: it would keep them apart. `None` if there is no such projection,
/// or if [`RadixSortExec`] would not replace a sort with a limit.
fn projected_last(plan: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Option<Arc<dyn ExecutionPlan>> {
    let pays = |plan| RadixSortExec::try_new(plan).is_some_and(|sort| sort.pays(min_rows));
    if let Some(limit) = plan.downcast_ref::<GlobalLimitExec>() {
        let below = projected_last(limit.input(), min_rows);
        let below = below.as_ref().unwrap_or(limit.input());
        let input = below.downcast_ref::<ProjectionExec>()?.input().clone();
        let limited = GlobalLimitExec::new(input, limit.skip(), limit.fetch());
        let limited: Arc<dyn ExecutionPlan> = Arc::new(limited);
        let projection = below.clone();
        return pays(&limited)
            .then(|| with_children(projection, vec![limited]).ok())
            .flatten();
    }
    let merge = plan.downcast_ref::<SortPreservingMergeExec>()?;
    let projection = merge.input().downcast_ref::<ProjectionExec>()?;
    let mut merged = projection.input().clone();
    if let Some(inner) = merged.downcast_ref::<SortPreservingMergeExec>() {
        // DataFusion merges below the projection, too. Nothing is left to do
        // for the merge above, but to keep its limit.
        let fetch = [merge.fetch(), inner.fetch()].into_iter().flatten().min();
        let by = inner.expr().clone();
        let inner = SortPreservingMergeExec::new(by, inner.input().clone());
        merged = Arc::new(inner.with_fetch(fetch));
    } else {
        let sort = merged.downcast_ref::<SortExec>()?;
        let columns = projection.expr();
        if !columns.iter().all(|c| c.expr.is::<ByColumn>()) {
            return None;
        }
        let below = |expr: Arc<dyn PhysicalExpr>| {
            Ok(match expr.downcast_ref::<ByColumn>() {
                Some(column) => Transformed::yes(columns[column.index()].expr.clone()),
                None => Transformed::no(expr),
            })
        };
        let same = |(above, by): (&PhysicalSortExpr, &PhysicalSortExpr)| {
            let expr = above.expr.clone().transform_up(below);
            above.options == by.options && expr.is_ok_and(|e| e.data.eq(&by.expr))
        };
        let by = sort.expr();
        if merge.expr().len() != by.len() || !merge.expr().iter().zip(by.iter()).all(same) {
            return None;
        }
        let inner = SortPreservingMergeExec::new(by.clone(), merged.clone());
        merged = Arc::new(inner.with_fetch(merge.fetch()));
    }
    if merged.fetch().is_some() && !pays(&merged) {
        return None;
    }
    let projection = merge.input().clone();
    with_children(projection, vec![merged]).ok()
}

/// Replace every sort that this module can do, and probably faster.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    let sorted = plan.transform_down(|plan| {
        if let Some(plan) = projected_last(&plan, min_rows) {
            return Ok(Transformed::yes(plan));
        }
        if let Some(first) = plan.downcast_ref::<FirstRowsExec>()
            && let Some(sort) = RadixSortExec::first_of(first.sorted(), first.groups(), min_rows)
        {
            return with_children(plan, vec![Arc::new(sort)]).map(Transformed::yes);
        }
        Ok(match RadixSortExec::try_new(&plan) {
            Some(exec) if exec.pays(min_rows) => {
                Transformed::yes(Arc::new(exec) as Arc<dyn ExecutionPlan>)
            }
            _ => Transformed::no(plan),
        })
    })?;
    Ok(sorted.data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        datasource::memory::MemorySourceConfig,
        execution::{memory_pool::FairSpillPool, runtime_env::RuntimeEnvBuilder},
        physical_expr::expressions::{col, lit},
        physical_plan::{collect, projection::ProjectionExpr},
        prelude::SessionConfig,
    };
    use arrow_array::{
        BinaryArray, BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array,
        Int8Array, Int16Array, Int32Array, Int64Array, LargeStringArray, StringArray,
        StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray, UInt8Array,
        UInt16Array, UInt32Array, UInt64Array,
    };

    fn random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state >> 8
    }

    /// The number of each row, and columns of every type, with NULL and with
    /// the ends of their ranges.
    fn rows(count: usize) -> RecordBatch {
        let mut state = 88_172_645_463_325_252;
        let mut column = |value: &dyn Fn(u64) -> i64| -> Vec<Option<i64>> {
            let mut next = || random(&mut state);
            let row = |_| (next() % 9 != 0).then(|| value(next()));
            (0..count).map(row).collect()
        };
        let few = column(&|v| (v % 7) as i64);
        let days = column(&|v| (v % 100_000) as i64);
        let wide = column(&|v| [i64::MIN, i64::MAX, 0, v as i64 - (1 << 54)][v as usize % 4]);
        let ints = column(&|v| [i32::MIN, i32::MAX, v as i32 % 100][v as usize % 3].into());
        let long = |v: i64| format!("{}{:x}", "the same start ".repeat(5), v % 1000);
        let text = |v: i64| ["", "a", "ab", "b", "a longer string", "\u{e9}", "a\0"][v as usize];
        // Equal at the start, and then in more places than an integer holds.
        let words = |v: i64| {
            let word = |at: u32| ["blue ", "green ", "yellow ", "a "][(v >> at) as usize % 4];
            (0..12).step_by(2).map(word).collect::<String>() + &(v % 90).to_string()
        };
        // Different at the last place that is looked at, and behind it.
        let deep = |v: i64| format!("{:58}{:03}zz{:05}", "", v % 90, v * 7 % 100_000);
        let float = |v: i64| {
            [
                f64::NAN,
                -f64::NAN,
                0.0,
                -0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                2.5,
            ][v as usize]
        };
        macro_rules! column {
            ($array:ty, $from:expr, $value:expr) => {
                Arc::new($from.iter().map(|v| v.map($value)).collect::<$array>()) as ArrayRef
            };
        }
        let huge = |v| i128::from(v) * 1_000_000_007_000;
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "row",
                Arc::new(UInt32Array::from_iter_values(0..count as u32)),
            ),
            // In order, with some that are equal.
            (
                "steps",
                Arc::new(Int32Array::from_iter_values(
                    (0..count as i32).map(|row| row / 3),
                )),
            ),
            ("i8", column!(Int8Array, few, |v| v as i8 - 3)),
            ("i16", column!(Int16Array, days, |v| v as i16)),
            ("i32", column!(Int32Array, ints, |v| v as i32)),
            ("i64", column!(Int64Array, wide, |v| v)),
            ("u8", column!(UInt8Array, days, |v| v as u8)),
            ("u16", column!(UInt16Array, days, |v| v as u16)),
            ("u32", column!(UInt32Array, ints, |v| v as u32)),
            ("u64", column!(UInt64Array, wide, |v| v as u64)),
            ("bool", column!(BooleanArray, few, |v| v > 2)),
            ("text", column!(StringArray, few, text)),
            ("view", column!(StringViewArray, few, text)),
            ("large", column!(LargeStringArray, days, |v| v.to_string())),
            ("long", column!(StringViewArray, days, long)),
            ("words", column!(StringArray, days, words)),
            ("deep", column!(StringArray, days, deep)),
            ("bytes", column!(BinaryArray, few, |v| text(v).as_bytes())),
            ("f64", column!(Float64Array, few, float)),
            ("f32", column!(Float32Array, few, |v| float(v) as f32)),
            (
                "price",
                column!(Float64Array, days, |v| (v - 50_000) as f64 / 100.0),
            ),
            ("time", column!(TimestampMillisecondArray, wide, |v| v)),
            // Whole seconds, later only whole milliseconds.
            ("clock", {
                let step = |row| if row < count / 2 { 1_000_000 } else { 1000 };
                let clock = days.iter().enumerate();
                let clock = clock.map(|(row, v)| v.map(|v| (v - 50_000) * step(row)));
                Arc::new(clock.collect::<TimestampMicrosecondArray>())
            }),
            ("day", column!(Date32Array, days, |v| v as i32)),
            ("money", column!(Decimal128Array, days, i128::from)),
            ("huge", column!(Decimal128Array, wide, huge)),
            (
                "null",
                column!(Int32Array, vec![None; count], |v: i64| v as i32),
            ),
        ];
        let columns = columns.into_iter();
        let columns =
            columns.map(|(name, column)| (name, column, name != "row" && name != "steps"));
        RecordBatch::try_from_iter_with_nullable(columns).unwrap()
    }

    /// `rows` in `partitions` partitions with batches of different sizes.
    fn input(rows: &RecordBatch, partitions: usize) -> Arc<dyn ExecutionPlan> {
        let mut parts = vec![vec![]; partitions];
        let size = rows.num_rows().div_ceil(partitions).max(1);
        for (at, part) in parts.iter_mut().enumerate() {
            let (mut start, mut len) = (at * size, 1);
            let end = (start + size).min(rows.num_rows());
            while start < end {
                part.push(rows.slice(start, len.min(end - start)));
                start += len;
                len = (len * 3).min(9000);
            }
        }
        MemorySourceConfig::try_new_exec(&parts, rows.schema(), None).unwrap()
    }

    fn sort_by(by: Vec<(&str, SortOptions)>, input: Arc<dyn ExecutionPlan>) -> SortExec {
        let by = by.into_iter().map(|(name, options)| {
            PhysicalSortExpr::new(col(name, &input.schema()).unwrap(), options)
        });
        SortExec::new(LexOrdering::new(by).unwrap(), input)
    }

    async fn run(plan: Arc<dyn ExecutionPlan>, memory: Option<usize>) -> Result<RecordBatch> {
        let mut runtime = RuntimeEnvBuilder::new();
        if let Some(bytes) = memory {
            runtime = runtime.with_memory_pool(Arc::new(FairSpillPool::new(bytes)));
        }
        let config = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(1000)
            .with_sort_spill_reservation_bytes(1 << 16);
        let context = TaskContext::default()
            .with_session_config(config)
            .with_runtime(runtime.build_arc()?);
        let schema = plan.schema();
        let batches = collect(plan, Arc::new(context)).await?;
        assert!(batches.iter().all(|b| (1..=1000).contains(&b.num_rows())));
        joined(
            &schema,
            if batches.is_empty() {
                vec![RecordBatch::new_empty(schema.clone())]
            } else {
                batches
            },
        )
    }

    /// DataFusion returns rows that are equal in any order, so it also sorts
    /// by their numbers.
    async fn check(rows: &RecordBatch, by: &[&str], options: usize, partitions: usize) {
        // Every other column the other way round.
        let options = |at: usize| SortOptions {
            descending: (options + at) % 2 == 1,
            nulls_first: options / 2 == 1,
        };
        let by: Vec<_> = by
            .iter()
            .enumerate()
            .map(|(at, name)| (*name, options(at)))
            .collect();
        let mut all = by.clone();
        all.push(("row", SortOptions::default()));
        let expected = sort_by(all, input(rows, 1));
        let sort = sort_by(by.clone(), input(rows, partitions));
        let mut plan: Arc<dyn ExecutionPlan> = Arc::new(sort.clone());
        if partitions > 1 {
            let sort = sort.with_preserve_partitioning(true);
            let by = sort.expr().clone();
            plan = Arc::new(SortPreservingMergeExec::new(by, Arc::new(sort)));
        }
        let radix = RadixSortExec::try_new(&plan).unwrap();
        assert_eq!(radix.merges, partitions > 1);
        let expected = run(Arc::new(expected), None).await.unwrap();
        let found = run(Arc::new(radix), None).await.unwrap();
        assert!(found == expected, "{by:?} with {} rows", rows.num_rows());
    }

    const ORDERS: &[&[&str]] = &[
        &["i8"],
        &["bool", "f64", "i16"],
        &["f32", "text"],
        &["view", "i32", "i8"],
        &["i64"],
        &["i64", "text", "u64", "i64"],
        &["u64", "price"],
        &["money", "time"],
        &["huge", "day"],
        &["i8", "huge", "u8"],
        &["day", "i32", "money", "i64", "bool"],
        &["u16", "u32"],
        &["large", "bytes", "u8"],
        &["i8", "bytes", "f64"],
        &["long", "i8"],
        &["bool", "long", "large"],
        &["price", "large", "price", "long"],
        &["words"],
        &["deep"],
        &["i8", "words", "i64", "u64", "f64"],
        &["view", "price", "u64", "huge", "i64", "words", "u8"],
        &["null", "text"],
        &["clock"],
        &["u8", "clock", "i64"],
        &["null"],
    ];

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sorts_like_datafusion() {
        for count in [0, 1, 2, 3000] {
            let rows = rows(count);
            for by in ORDERS {
                for options in 0..4 {
                    check(&rows, by, options, 1 + options % 3).await;
                }
            }
        }
        // More than one bucket.
        let rows = rows(200_000);
        for options in 0..4 {
            check(&rows, &["steps"], options, 1).await;
            check(&rows, &["steps", "u8"], options, 4).await;
            check(&rows, &["deep"], options, 1).await;
        }
        for (at, by) in ORDERS.iter().enumerate() {
            check(&rows, by, at % 4, 1 + 3 * (at / 4 % 2)).await;
        }
    }

    /// Every combination of operators that has a limit, and of what it keeps.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn limits_keep_the_rows_that_datafusion_keeps() {
        for count in [0, 5, 3000, 200_000] {
            let all = rows(count);
            for (skip, fetch) in [
                (0, Some(1)),
                (0, Some(40_000)),
                (3, None),
                (70_000, None),
                (99_999, Some(10)),
                (2_990, Some(100)),
                (32_768, Some(32_768)),
                (199_999, Some(5)),
                (300_000, Some(7)),
            ] {
                for by in [&["i64", "row"][..], &["words", "row"], &["steps", "row"]] {
                    let order = || by.iter().map(|name| (*name, SortOptions::default()));
                    let expected = run(Arc::new(sort_by(order().collect(), input(&all, 1))), None);
                    let expected = expected.await.unwrap();
                    let start = skip.min(count);
                    let len = fetch.unwrap_or(count).min(count - start);
                    let expected = expected.slice(start, len);
                    let last = fetch.map(|fetch| skip + fetch);
                    let sort = sort_by(order().collect(), input(&all, 3));
                    let sort = sort.with_preserve_partitioning(true).with_fetch(last);
                    let by = sort.expr().clone();
                    let merge = SortPreservingMergeExec::new(by, Arc::new(sort));
                    let merge = merge.with_fetch(last);
                    let plan = GlobalLimitExec::new(Arc::new(merge), skip, fetch);
                    let plan: Arc<dyn ExecutionPlan> = Arc::new(plan);
                    let radix = RadixSortExec::try_new(&plan).unwrap();
                    assert_eq!(radix.limit(), (skip, fetch));
                    let radix: Arc<dyn ExecutionPlan> = Arc::new(radix);
                    // Again, as in a recursive query, and with another input.
                    for parts in [3, 3, 2] {
                        let plan = radix.clone().reset_state().unwrap();
                        let plan = with_children(plan, vec![input(&all, parts)]);
                        let plan = plan.unwrap();
                        assert!(plan.is::<RadixSortExec>());
                        let found = run(plan, None).await.unwrap();
                        assert!(found == expected, "{count} rows, {skip}, {fetch:?}");
                    }
                }
            }
        }
    }

    /// The first rows of each partition, as below a merge with a limit.
    #[tokio::test]
    async fn partitions_have_limits_of_their_own() {
        let all = rows(9000);
        let sort = sort_by(vec![("day", SortOptions::default())], input(&all, 2));
        let sort = sort.with_preserve_partitioning(true).with_fetch(Some(700));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(sort);
        let radix = RadixSortExec::try_new(&plan).unwrap();
        assert!(!radix.merges);
        let found = run(Arc::new(radix), None).await.unwrap();
        assert_eq!(found.num_rows(), 1400);
        // A merge without a limit does not return the first rows of all.
        let by = plan.downcast_ref::<SortExec>().unwrap().expr().clone();
        let merge = SortPreservingMergeExec::new(by, plan.clone());
        let plan: Arc<dyn ExecutionPlan> = Arc::new(merge);
        assert!(RadixSortExec::try_new(&plan).is_none());
    }

    /// Every row that differs from the one before in the first columns, and few
    /// others if these fit into an integer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn first_rows_of_groups_are_returned() {
        let all = rows(200_000);
        for (by, groups, whole) in [
            (&["day", "i32", "row"][..], 1, true),
            (&["i8", "day", "i64", "row"], 2, true),
            (&["bool", "f64", "i64", "u64", "row"], 2, true),
            (&["null", "u16", "row"], 2, true),
            (&["null", "row"], 1, true),
            (&["large", "view", "price", "row"], 2, true),
            (&["long", "i32", "row"], 1, true),
            (&["row"], 1, true),
            (&["i64", "u64", "day", "row"], 3, false),
            (&["huge", "i64", "row"], 2, false),
            (&["deep", "row"], 1, false),
        ] {
            let options = |at| SortOptions::new(at % 2 == 1, at % 3 == 0);
            let order = by.iter().enumerate().map(|(at, n)| (*n, options(at)));
            let order: Vec<_> = order.collect();
            let sorted = run(Arc::new(sort_by(order.clone(), input(&all, 1))), None).await;
            let sorted = sorted.unwrap();
            let columns = by[..groups].iter().map(|name| SortColumn {
                values: sorted[*name].clone(),
                options: None,
            });
            let columns: Vec<_> = columns.collect();
            let same = LexicographicalComparator::try_new(&columns).unwrap();
            let first = |row: &usize| *row == 0 || same.compare(*row - 1, *row).is_ne();
            let firsts: Vec<_> = (0..sorted.num_rows()).filter(first).collect();
            let rows = |batch: &RecordBatch| {
                let rows = batch["row"].as_any().downcast_ref::<UInt32Array>().unwrap();
                rows.values().to_vec()
            };
            let places = rows(&sorted);
            let mut place = vec![0; places.len()];
            (places.iter().enumerate()).for_each(|(at, &row)| place[row as usize] = at);

            let plan: Arc<dyn ExecutionPlan> = Arc::new(sort_by(order, input(&all, 1)));
            let radix = RadixSortExec::first_of(&plan, groups, 1).unwrap();
            let radix: Arc<dyn ExecutionPlan> = Arc::new(radix);
            let again = radix.clone().reset_state().unwrap();
            let again = with_children(again, vec![input(&all, 1)]).unwrap();
            for plan in [radix, again] {
                let found = run(plan, None).await.unwrap();
                let numbers = rows(&found);
                let at: Vec<_> = numbers.iter().map(|&row| place[row as usize]).collect();
                assert!(at.is_sorted(), "{by:?}");
                assert!(firsts.iter().all(|first| at.binary_search(first).is_ok()));
                let rows = UInt32Array::from_iter_values(at.iter().map(|&at| at as u32));
                assert!(
                    found == take_record_batch(&sorted, &rows).unwrap(),
                    "{by:?}"
                );
                // A group can begin again in every bucket.
                let few = at.len() <= firsts.len() + 100;
                assert_eq!(few, whole, "{by:?}: {}", at.len());
            }
        }
        // All rows are needed for a limit.
        let sort = sort_by(vec![("day", SortOptions::default())], input(&all, 1));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(sort.with_fetch(Some(150_000)));
        assert_eq!(RadixSortExec::first_of(&plan, 1, 1).unwrap().groups, 0);
    }

    /// Rows that come about in the order go to the heap of DataFusion, if there
    /// are not too many to keep.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rows_in_order_are_kept_by_a_heap() {
        let all = rows(100_000);
        for (name, descending) in [("row", false), ("row", true), ("day", false)] {
            let options = SortOptions {
                descending,
                nulls_first: false,
            };
            let by = |partitions| sort_by(vec![(name, options)], input(&all, partitions));
            let ordered = name == "row" && !descending;
            assert_eq!(in_order(&all, by(1).expr()), ordered);
            let expected = run(Arc::new(by(1)), None).await.unwrap();
            for last in [500, 1000, 40_000] {
                let sort = by(3).with_preserve_partitioning(true);
                let sort = sort.with_fetch(Some(last));
                let by = sort.expr().clone();
                let merge = SortPreservingMergeExec::new(by, Arc::new(sort));
                let plan: Arc<dyn ExecutionPlan> = Arc::new(merge.with_fetch(Some(last)));
                let radix = Arc::new(RadixSortExec::try_new(&plan).unwrap());
                let found = run(radix.clone(), None).await.unwrap();
                let expected = expected.slice(0, last);
                assert_eq!(found[name].as_ref(), expected[name].as_ref());
                let heap = ordered && last * MOST_PER_ORDERED_ROW < 100_000;
                let handed_on = radix.metrics().unwrap().sum_by_name("handed_on");
                assert_eq!(handed_on.unwrap().as_usize() > 0, heap, "{name}, {last}");
            }
        }
    }

    /// The heap of DataFusion gets what was collected when there are more rows
    /// than the plan could know.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn few_of_many_rows_are_kept_by_a_heap() {
        let all = rows(100_000);
        for (last, heap) in [(150, true), (200, false)] {
            let order = vec![
                ("i64", SortOptions::default()),
                ("row", SortOptions::default()),
            ];
            let expected = run(Arc::new(sort_by(order.clone(), input(&all, 1))), None).await;
            let sort = sort_by(order, input(&all, 3));
            let sort = sort.with_preserve_partitioning(true).with_fetch(Some(last));
            let by = sort.expr().clone();
            let merge = SortPreservingMergeExec::new(by, Arc::new(sort));
            let plan: Arc<dyn ExecutionPlan> = Arc::new(merge.with_fetch(Some(last)));
            let radix = RadixSortExec::try_new(&plan).unwrap();
            assert_eq!(radix.pays(1), !heap);
            assert_eq!(radix.dynamic_expressions_produced().len(), 1);
            assert_eq!(radix.most_rows() < 100_000, heap);
            let found = run(Arc::new(radix), None).await.unwrap();
            assert!(found == expected.unwrap().slice(0, last));
        }
    }

    /// Like `SELECT row, day, price FROM rows ORDER BY price DESC, row`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_projection_does_not_keep_the_merge() {
        let rows = rows(70_000);
        let descending = SortOptions::new(true, false);
        let merged = |day: Arc<dyn PhysicalExpr>| {
            let order = vec![("price", descending), ("row", SortOptions::default())];
            let sort = sort_by(order, input(&rows, 3)).with_preserve_partitioning(true);
            let column = |name| col(name, &rows.schema()).unwrap();
            let columns = [column("row"), day, column("price")];
            let columns = columns.into_iter().zip(["a", "b", "c"]);
            let columns = columns.map(|(expr, name)| ProjectionExpr::new(expr, name));
            let columns = ProjectionExec::try_new(columns.collect::<Vec<_>>(), Arc::new(sort));
            let columns: Arc<dyn ExecutionPlan> = Arc::new(columns.unwrap());
            let by = [("c", descending), ("a", SortOptions::default())];
            let by = by.map(|(name, options)| {
                PhysicalSortExpr::new(col(name, &columns.schema()).unwrap(), options)
            });
            let by = LexOrdering::new(by).unwrap();
            Arc::new(SortPreservingMergeExec::new(by, columns)) as Arc<dyn ExecutionPlan>
        };
        let plan = merged(col("day", &rows.schema()).unwrap());
        let radix = rewrite(plan.clone(), 1).unwrap();
        assert!(radix.is::<ProjectionExec>());
        assert!(radix.children()[0].is::<RadixSortExec>());
        assert_eq!(radix.schema(), plan.schema());
        let expected = run(plan.clone(), None).await.unwrap();
        assert_eq!(run(radix, None).await.unwrap(), expected);
        // With a limit, DataFusion merges a second time below the projection.
        let below = plan.children()[0].children()[0].clone();
        let sort = below.downcast_ref::<SortExec>().unwrap().clone();
        let sort: Arc<dyn ExecutionPlan> = Arc::new(sort.with_fetch(Some(60_010)));
        let by = below.downcast_ref::<SortExec>().unwrap().expr().clone();
        let twice = SortPreservingMergeExec::new(by, sort.clone()).with_fetch(Some(60_010));
        for below in [sort, Arc::new(twice)] {
            let columns = plan.children()[0].clone();
            let columns = with_children(columns, vec![below]).unwrap();
            let by = plan
                .downcast_ref::<SortPreservingMergeExec>()
                .unwrap()
                .expr();
            let merge = SortPreservingMergeExec::new(by.clone(), columns);
            let merge = Arc::new(merge.with_fetch(Some(60_010)));
            let limited: Arc<dyn ExecutionPlan> =
                Arc::new(GlobalLimitExec::new(merge, 60_000, Some(10)));
            let radix = rewrite(limited.clone(), 1).unwrap();
            assert!(radix.is::<ProjectionExec>());
            let sort = radix.children()[0].downcast_ref::<RadixSortExec>().unwrap();
            assert_eq!(sort.limit(), (60_000, Some(10)));
            assert_eq!(radix.schema(), plan.schema());
            let found = run(radix, None).await.unwrap();
            assert_eq!(found, expected.slice(60_000, 10));
            // Few rows of many stay with the heap.
            let kept = rewrite(limited, 1 << 40).unwrap();
            assert!(kept.is::<GlobalLimitExec>());
        }
        // Above the merge, one thread would have to compute this.
        let radix = rewrite(merged(lit(1)), 1).unwrap();
        assert!(radix.is::<SortPreservingMergeExec>());
        assert!(radix.children()[0].children()[0].is::<RadixSortExec>());
    }

    /// Whenever DataFusion can sort with little memory, this can.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rows_without_memory_go_to_datafusion() {
        let rows = rows(60_000).project(&[0, 5, 12, 16]).unwrap();
        let order = || {
            vec![
                ("i64", SortOptions::default()),
                ("row", SortOptions::default()),
            ]
        };
        let expected = run(Arc::new(sort_by(order(), input(&rows, 1))), None).await;
        let expected = expected.unwrap();
        // DataFusion counts all of an array for each slice of it.
        let batches = (0..rows.num_rows()).step_by(500).map(|start| {
            let none = rows.slice(0, 0);
            joined(&rows.schema(), vec![none, rows.slice(start, 500)]).unwrap()
        });
        let batches: Vec<_> = batches.collect();
        let needed: usize = batches.iter().map(bytes).sum();
        let input = MemorySourceConfig::try_new_exec(&[batches], rows.schema(), None);
        let plan: Arc<dyn ExecutionPlan> = Arc::new(sort_by(order(), input.unwrap()));
        let radix = Arc::new(RadixSortExec::try_new(&plan).unwrap());
        // DataFusion does not leave rows out.
        let first = RadixSortExec::first_of(&plan, 1, 1).unwrap();
        let first: Arc<dyn ExecutionPlan> = Arc::new(first);
        let (mut spilled, mut all) = (0, 0);
        for kilobytes in [100, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 100_000] {
            let memory = Some(kilobytes << 10);
            let found = run(radix.clone(), memory).await;
            match run(plan.clone().reset_state().unwrap(), memory).await {
                Ok(sorted) => {
                    assert!(sorted == expected, "DataFusion with {kilobytes} kB");
                    let found = found.unwrap_or_else(|e| panic!("{kilobytes} kB: {e}"));
                    assert!(found == expected, "{kilobytes} kB");
                    let found = run(first.clone().reset_state().unwrap(), memory).await;
                    let found = found.unwrap_or_else(|e| panic!("{kilobytes} kB: {e}"));
                    all += u32::from(found == expected);
                    spilled += u32::from(kilobytes << 10 < needed);
                }
                Err(e) => assert!(e.to_string().contains("Resources exhausted"), "{e}"),
            }
        }
        assert!(spilled > 1, "{spilled} of those below {needed} bytes");
        assert!(all > 1, "{all} of those below {needed} bytes");
        let few = run(first, None).await.unwrap().num_rows();
        assert!((10_000..20_000).contains(&few), "{few}");
    }

    /// Each batch is a slice of the same large text array.
    #[tokio::test]
    async fn rows_of_a_shared_text_array_count_once() {
        let rows = 100_000;
        let text = |i: i64| format!("{:0>60}", i * 7919 % rows);
        let texts: StringViewArray = (0..rows).map(|i| Some(text(i))).collect();
        let keys = Int64Array::from_iter_values((0..rows).map(|i| i * 7919 % rows));
        let columns: [(_, ArrayRef); 2] = [("key", Arc::new(keys)), ("text", Arc::new(texts))];
        let rows = RecordBatch::try_from_iter(columns).unwrap();
        let slices = (0..rows.num_rows())
            .step_by(1000)
            .map(|at| rows.slice(at, 1000));
        let slices: Vec<_> = slices.collect();
        let needed: usize = slices.iter().map(bytes).sum();
        assert_eq!(needed, rows.num_rows() * (8 + 16 + 60 + ROW_BYTES));
        let input = MemorySourceConfig::try_new_exec(&[slices], rows.schema(), None);
        let plan = sort_by(vec![("key", SortOptions::default())], input.unwrap());
        let plan: Arc<dyn ExecutionPlan> = Arc::new(plan);
        let sort = Arc::new(RadixSortExec::try_new(&plan).unwrap());
        let sorted = run(sort.clone(), Some(needed + (1 << 20))).await.unwrap();
        assert_eq!(sorted.num_rows(), rows.num_rows());
        let handed_on = sort.metrics().unwrap().sum_by_name("handed_on");
        assert_eq!(handed_on.unwrap().as_usize(), 0);
    }

    /// Integers that do not tell most rows apart are no order for a radix
    /// sort.
    #[tokio::test]
    async fn rows_with_the_same_long_start_go_to_datafusion() {
        let count = 400_000;
        let start = "x".repeat(PLACES_AND_MORE);
        let text = |row: usize| Some(format!("{start}{:06}", row * 7919 % count));
        let text: StringViewArray = (0..count).map(text).collect();
        let number = UInt32Array::from_iter_values(0..count as u32);
        let rows = RecordBatch::try_from_iter([
            ("row", Arc::new(number) as ArrayRef),
            ("text", Arc::new(text)),
        ]);
        check(&rows.unwrap(), &["text"], 0, 4).await;
    }
    const PLACES_AND_MORE: usize = 70;

    #[test]
    fn a_radix_sort_orders_integers() {
        let mut state = 7;
        for count in [0, 1, 2, 100, 5000] {
            for shift in [0, 20, 40, 63] {
                let mut keys: Vec<u64> = (0..count)
                    .map(|_| random(&mut state) >> shift << 5)
                    .collect();
                let wide = keys
                    .iter()
                    .map(|&k| u128::from(k) << 60 | u128::from(k % 99));
                let mut wide: Vec<u128> = wide.collect();
                sort(&mut keys, &mut vec![], 5);
                assert!(keys.is_sorted());
                let mut found = wide.clone();
                sort(&mut found, &mut vec![0; 3000], 0);
                wide.sort();
                assert_eq!(found, wide);
            }
        }
    }

    #[test]
    fn integers_in_the_opposite_order_are_turned() {
        let keys = |by: &dyn Fn(u64) -> u64| (0..99).map(|row| by(row) << 7 | row).collect();
        for by in [&|row: u64| 50 - row / 2, &|_| 5, &|row| row] as [&dyn Fn(u64) -> u64; 3] {
            let mut keys: Vec<u64> = keys(by);
            turn(&mut keys, 7);
            assert!(keys.is_sorted());
        }
        let mut mixed: Vec<u64> = keys(&|row| row % 10);
        turn(&mut mixed, 7);
        assert_eq!(mixed, keys(&|row| row % 10) as Vec<u64>);
    }

    #[test]
    fn joined_views_list_a_buffer_once() {
        let strings = (0..1000).map(|v| Some(format!("a string number {v}")));
        let array = strings.collect::<StringViewArray>();
        let slices: Vec<_> = (0..100).map(|at| array.slice(at * 10, 10)).collect();
        let slices: Vec<&dyn Array> = slices.iter().map(|s| s as _).collect();
        let found = joined_views::<StringViewType>(&slices, 1000);
        assert_eq!(found.as_string_view(), &array);
        assert_eq!(
            found.as_string_view().data_buffers().len(),
            array.data_buffers().len()
        );
        // Few of the bytes are used.
        let long = StringViewArray::from_iter_values((0..100).map(|_| "y".repeat(100_000)));
        let few = joined_views::<StringViewType>(&[&long.slice(3, 1), &long.slice(7, 1)], 2);
        assert_eq!(few.as_string_view().value(1), long.value(7));
        assert!(few.get_buffer_memory_size() < 1_000_000);
    }
}
