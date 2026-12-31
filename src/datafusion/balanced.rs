//! Memory scans whose partitions take their rows from one list.
//!
//! A snapshot is divided into as many parts as there are threads, and a query
//! waits for the thread that is last. On a machine with fast and slow cores
//! that is one on a slow core: half of an Apple M1's take two to three times
//! as long for the same rows. [`BalancedScanExec`] has every partition take
//! the next rows of the whole snapshot when it is done with its last ones, as
//! [`super::fused`] does for the aggregates it takes.
//!
//! A scan's partitions promise nothing about which rows they have, unless the
//! table is declared sorted. The adapter's own operators that look at a
//! snapshot to find out more keep its scan as it is.
//!
//! The scan also leaves out what the plan above it drops:
//!
//! - the pieces in which no row passes the filters, as their bounds tell
//!   ([`super::bounds`]). A scan whose partitions have to keep their rows does
//!   so too, and divides the rest among them in the same order;
//! - below a sort with a limit, the rows that come after the last one it has so
//!   far. The pieces with the first rows are read first, if the bounds tell
//!   which these are. A filter between the two then compares few strings:
//!   `WHERE "SearchPhrase" <> '' ORDER BY "EventTime" LIMIT 10` needs those of
//!   less than one row of a hundred. One sort takes the rows of all partitions
//!   then, and knows the last row that it wants sooner.
use super::{
    bounds::{self, BLOCK, Bounds},
    checked::is_sum,
    clustered::ClusteredAggregateExec,
    exec::with_children,
    fused::FusedAggregateExec,
    narrow::{self, Chunk, NarrowSource},
    radix::RadixAggregateExec,
    shared::remap,
};
use ::datafusion::{
    arrow::compute::{FilterBuilder, and_kleene},
    common::{Result, Statistics, internal_err, tree_node::TreeNodeRecursion},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::{SendableRecordBatchStream, TaskContext},
    functions_aggregate::{
        average::Avg,
        count::Count,
        min_max::{Max, Min},
    },
    physical_expr::{
        PhysicalExpr,
        aggregate::AggregateFunctionExpr,
        expressions::{Column, DynamicFilterPhysicalExpr, Literal},
        projection::ProjectionExpr,
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        aggregates::AggregateExec,
        coalesce_partitions::CoalescePartitionsExec,
        coop::cooperative,
        execution_plan::CardinalityEffect,
        filter::FilterExec,
        joins::{HashJoinExec, NestedLoopJoinExec},
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        statistics::{ChildStats, StatisticsArgs},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{BooleanArray, cast::AsArray};
use arrow_schema::{DataType, SchemaRef, SortOptions};
use std::{
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Of the rows of a piece that may be among the first, the share up to which
/// they are copied out of it.
const FEW: usize = 4;

/// The largest limit for which one sort takes the rows of all partitions. More
/// rows are work for all threads.
const ONE_SORT: usize = 1024;
/// Pieces, and rows of each, by which to know what a filter keeps.
const SAMPLES: usize = 8;
const SAMPLE_ROWS: usize = 256;

/// Rows of the batch `batch` of the partition `part`: a block of the snapshot,
/// what a partition takes at a time.
#[derive(Clone, Copy, Debug)]
struct Piece {
    part: usize,
    batch: usize,
    start: usize,
    rows: usize,
    /// Its number among all of the snapshot.
    block: usize,
}

/// What the operators above a scan drop of its rows.
#[derive(Clone, Debug, Default)]
struct Above {
    /// Filters by its columns.
    filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The filter of a sort with a limit, which it narrows as it runs, and how
    /// the first of its keys is sorted.
    first: Option<(Arc<dyn PhysicalExpr>, SortOptions)>,
}

impl Above {
    /// Of the input of `plan`, below which `self` is.
    fn below(&self, plan: &Arc<dyn ExecutionPlan>) -> Self {
        if let Some(filter) = plan.downcast_ref::<FilterExec>() {
            let input = filter.input().schema();
            // A limit counts the rows that the operators above drop.
            let mut below = match (filter.fetch(), filter.projection()) {
                (Some(_), _) => Self::default(),
                (None, Some(columns)) => self.mapped(columns, &input),
                (None, None) => self.clone(),
            };
            below.filters.push(filter.predicate().clone());
            return below;
        }
        if let Some(sort) = plan.downcast_ref::<SortExec>() {
            if sort.fetch().is_none() {
                return self.clone();
            }
            let filter = sort.dynamic_expressions_produced().pop();
            let first = filter.map(|filter| (filter, sort.expr().first().options));
            return Self {
                filters: vec![],
                first,
            };
        }
        if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
            let column = |e: &ProjectionExpr| Some(e.expr.downcast_ref::<Column>()?.index());
            // One past the last for what is no column: nothing is there.
            let columns = projection.expr().iter().map(column);
            let columns: Vec<_> = columns.map(|c| c.unwrap_or(usize::MAX)).collect();
            return self.mapped(&columns, &projection.input().schema());
        }
        let same = plan.is::<RepartitionExec>()
            || plan.is::<CoalescePartitionsExec>() && plan.fetch().is_none();
        match same {
            true => self.clone(),
            false => Self::default(),
        }
    }

    /// Those that read only columns which `columns` has a place for in `input`.
    fn mapped(&self, columns: &[usize], input: &SchemaRef) -> Self {
        let map = |e: &Arc<dyn PhysicalExpr>| remap(e, columns, input);
        Self {
            filters: self.filters.iter().filter_map(map).collect(),
            first: (self.first.as_ref()).and_then(|(e, options)| Some((map(e)?, *options))),
        }
    }
}

/// The rows of a scan that may be among the first of a sort above it.
#[derive(Debug)]
struct First {
    /// The sort's filter, by the columns of the scan and by `columns` of them.
    filter: Arc<dyn PhysicalExpr>,
    own: Arc<dyn PhysicalExpr>,
    columns: Vec<usize>,
    schema: SchemaRef,
    /// Of the first key.
    bounds: Option<Bounds>,
    /// The filters between the two.
    filters: Vec<Arc<dyn PhysicalExpr>>,
}

impl First {
    /// Orders `pieces`, those with the first rows first, if that is known.
    fn new(
        scan: &Arc<dyn ExecutionPlan>,
        above: &Above,
        pieces: &mut [Piece],
        blocks: usize,
    ) -> Option<Self> {
        let (filter, options) = above.first.as_ref()?;
        let schema = scan.schema();
        let keys = filter.children();
        let key = keys.first()?.downcast_ref::<Column>()?.index();
        // Comparing strings is what this is to save.
        if !schema.field(key).data_type().is_primitive() {
            return None;
        }
        let columns: Vec<usize> = (keys.iter())
            .map(|key| Some(key.downcast_ref::<Column>()?.index()))
            .collect::<Option<_>>()?;
        let place = |c| columns.iter().position(|&column| column == c);
        let places = (0..schema.fields().len()).map(|c| place(c).unwrap_or(usize::MAX));
        let own = Arc::new(schema.project(&columns).ok()?);
        let bounds = bounds::clustered(scan, key, blocks).map(|(bounds, blocks)| {
            pieces.sort_by_key(|piece| {
                let block = blocks[piece.block];
                let first = block.range.map(|r| match options.descending {
                    true => r.hi.saturating_neg(),
                    false => r.lo,
                });
                let null = options.nulls_first && block.nulls;
                (!null, first.is_none(), first)
            });
            bounds
        });
        Some(Self {
            filter: filter.clone(),
            own: remap(filter, &places.collect::<Vec<_>>(), &own)?,
            columns,
            schema: own,
            bounds,
            filters: above.filters.clone(),
        })
    }

    /// Whether the block may have such a row.
    fn in_block(&self, block: usize) -> bool {
        let keep = || {
            let filter = self.filter.downcast_ref::<DynamicFilterPhysicalExpr>()?;
            let bounds = self.bounds.as_ref()?;
            bounds.keep(&filter.current().ok()?, block..block + 1)
        };
        keep().is_none_or(|keep| keep[0])
    }

    /// Those of `chunk`, or all of its rows if they are not few.
    fn of(&self, chunk: Chunk) -> Chunk {
        let few = || {
            let filter = self.own.downcast_ref::<DynamicFilterPhysicalExpr>()?;
            let filter = filter.current().ok().filter(|f| !f.is::<Literal>())?;
            let keys = chunk.projected(&self.columns);
            let keys = keys.batch(&self.schema, 0, chunk.rows).ok()?;
            let rows = filter.evaluate(&keys).ok()?.into_array(chunk.rows).ok()?;
            let rows = FilterBuilder::new(rows.as_boolean_opt()?)
                .optimize()
                .build();
            if rows.count() > chunk.rows / FEW {
                return None;
            }
            let columns = chunk.columns.iter().map(|c| rows.filter(c));
            Some(Chunk {
                rows: rows.count(),
                columns: columns.collect::<std::result::Result<_, _>>().ok()?,
            })
        };
        few().unwrap_or(chunk)
    }
}

/// What the partitions of one execution share.
#[derive(Debug)]
struct Round {
    task: Weak<TaskContext>,
    opened: Vec<bool>,
    next: Arc<AtomicUsize>,
}

/// See the module documentation.
#[derive(Debug)]
pub struct BalancedScanExec {
    scan: Arc<dyn ExecutionPlan>,
    pieces: Arc<[Piece]>,
    /// The pieces of each partition, if they do not share them.
    parts: Option<Arc<[Range<usize>]>>,
    /// Rows of the snapshot that are in no piece.
    left_out: usize,
    first: Option<Arc<First>>,
    rounds: Mutex<Vec<Round>>,
    metrics: ExecutionPlanMetricsSet,
}

fn memory(scan: &Arc<dyn ExecutionPlan>) -> Option<&MemorySourceConfig> {
    let source = scan.downcast_ref::<DataSourceExec>()?.data_source();
    source.downcast_ref::<MemorySourceConfig>()
}

impl BalancedScanExec {
    /// `scan`, when it reads `min_rows` rows or more, and there is something to
    /// `share` between its partitions or to leave out.
    fn try_new(
        scan: &Arc<dyn ExecutionPlan>,
        min_rows: usize,
        share: bool,
        above: &Above,
    ) -> Option<Self> {
        let partitions = narrow::batch_rows(scan)?;
        if scan.fetch().is_some() {
            return None;
        }
        let sorted = memory(scan).is_some_and(|source| !source.sort_information().is_empty());
        let mut pieces = vec![];
        for (part, batches) in partitions.iter().enumerate() {
            for (batch, &rows) in batches.iter().enumerate() {
                for start in (0..rows).step_by(BLOCK) {
                    pieces.push(Piece {
                        part,
                        batch,
                        start,
                        rows: BLOCK.min(rows - start),
                        block: pieces.len(),
                    });
                }
            }
        }
        let rows = |pieces: &[Piece]| pieces.iter().map(|p| p.rows).sum::<usize>();
        let (all, blocks) = (rows(&pieces), pieces.len());
        if all < min_rows {
            return None;
        }
        let share = share && !sorted;
        let several = share && partitions.len() > 1 && blocks > partitions.len();
        let keep = bounds::kept(scan, &above.filters, blocks);
        if let Some(keep) = &keep {
            pieces.retain(|piece| keep[piece.block]);
        }
        let left_out = all - rows(&pieces);
        let first = share.then(|| First::new(scan, above, &mut pieces, blocks));
        let first = first.flatten().map(Arc::new);
        if !several && keep.is_none() && first.is_none() {
            return None;
        }
        let parts = (!share).then(|| match sorted {
            true => {
                let end = |part| pieces.partition_point(|p| p.part < part);
                (0..partitions.len()).map(|p| end(p)..end(p + 1)).collect()
            }
            false => divide(&pieces, partitions.len()),
        });
        Some(Self {
            scan: scan.clone(),
            pieces: pieces.into(),
            parts,
            left_out,
            first,
            rounds: Mutex::default(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Whether a sort above that wants `rows` rows had better see those of all
    /// partitions. It narrows its filter once it has them. With one sort for
    /// each partition, that takes eight times as many rows. But it is one thread
    /// that takes the first rows of eight then: where a filter keeps 13%, that
    /// made `LIMIT 1000` take 3.4 instead of 1.8 ms. So it is better if the
    /// filters keep fewer rows of a piece than the sort wants, as a sample tells.
    fn for_one_sort(&self, rows: usize) -> bool {
        let filters = match &self.first {
            Some(first) if rows <= ONE_SORT && !first.filters.is_empty() => &first.filters,
            _ => return false,
        };
        let kept = |piece: &Piece| {
            let count = piece.rows.min(SAMPLE_ROWS);
            let chunk = narrow::chunk(&self.scan, piece.part, piece.batch)?;
            let batch = chunk.slice(piece.start, count);
            let batch = batch.batch(&self.schema(), 0, count).ok()?;
            let mut kept = BooleanArray::from(vec![true; count]);
            for filter in filters {
                let passes = filter.evaluate(&batch).ok()?.into_array(count).ok()?;
                kept = and_kleene(&kept, passes.as_boolean_opt()?).ok()?;
            }
            Some(kept.true_count())
        };
        // Most filters keep enough of the first few rows already.
        let enough = rows * SAMPLES * SAMPLE_ROWS;
        let step = self.pieces.len().div_ceil(SAMPLES).max(1);
        let mut all = 0;
        for piece in self.pieces.iter().step_by(step) {
            match kept(piece) {
                Some(kept) => all += kept,
                None => return false,
            }
            if all * BLOCK >= enough {
                return false;
            }
        }
        true
    }

    /// Whether the snapshot stores some column narrow.
    pub(super) fn is_narrow(&self) -> bool {
        NarrowSource::of(&self.scan).is_some()
    }

    /// The rows of `partition`, as the snapshot stores them.
    pub(super) fn stored(
        &self,
        partition: usize,
        task: &Arc<TaskContext>,
    ) -> impl Iterator<Item = Chunk> + Send + use<> {
        let (next, end) = match &self.parts {
            Some(parts) => {
                let own = &parts[partition];
                (Arc::new(AtomicUsize::new(own.start)), own.end)
            }
            None => (self.open(partition, task), self.pieces.len()),
        };
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let skipped = MetricBuilder::new(&self.metrics).counter("skipped_rows", partition);
        let (scan, pieces) = (self.scan.clone(), self.pieces.clone());
        let first = self.first.clone();
        std::iter::from_fn(move || {
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let piece = pieces[..end].get(at)?;
                if first.as_ref().is_some_and(|f| !f.in_block(piece.block)) {
                    skipped.add(piece.rows);
                    continue;
                }
                let chunk = narrow::chunk(&scan, piece.part, piece.batch)?;
                let mut chunk = chunk.slice(piece.start, piece.rows);
                if let Some(first) = &first {
                    chunk = first.of(chunk);
                    skipped.add(piece.rows - chunk.rows);
                    if chunk.rows == 0 {
                        continue;
                    }
                }
                metrics.record_output(chunk.rows);
                return Some(chunk);
            }
        })
    }

    /// Where the partitions of the execution `task` are, for `partition`.
    fn open(&self, partition: usize, task: &Arc<TaskContext>) -> Arc<AtomicUsize> {
        let mut rounds = self.rounds.lock().unwrap();
        rounds.retain(|r| r.task.strong_count() > 0);
        let mine = |r: &Round| r.task.as_ptr() == Arc::as_ptr(task);
        // A partition opened twice starts the scan again.
        if let Some(i) = rounds.iter().position(|r| mine(r) && !r.opened[partition]) {
            rounds[i].opened[partition] = true;
            let next = rounds[i].next.clone();
            if rounds[i].opened.iter().all(|opened| *opened) {
                rounds.swap_remove(i);
            }
            return next;
        }
        rounds.retain(|r| !mine(r));
        let mut opened = vec![false; self.scan.output_partitioning().partition_count()];
        opened[partition] = true;
        let next = Arc::new(AtomicUsize::new(0));
        rounds.push(Round {
            task: Arc::downgrade(task),
            opened,
            next: next.clone(),
        });
        next
    }
}

/// `pieces` in `count` ranges with about as many rows each.
fn divide(pieces: &[Piece], count: usize) -> Arc<[Range<usize>]> {
    let all: usize = pieces.iter().map(|p| p.rows).sum();
    let (mut start, mut rows) = (0, 0);
    let mut range = |part: usize| {
        let mut end = start;
        while end < pieces.len() && rows * count < all * (part + 1) {
            rows += pieces[end].rows;
            end += 1;
        }
        std::mem::replace(&mut start, end)..end
    };
    (0..count).map(&mut range).collect()
}

impl DisplayAs for BalancedScanExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BalancedScanExec")?;
        if self.left_out > 0 {
            write!(f, ": left_out_rows={}", self.left_out)?;
        }
        if let Some(first) = &self.first {
            let colon = if self.left_out > 0 { "," } else { ":" };
            write!(f, "{colon} filter={}", first.filter)?;
        }
        Ok(())
    }
}

impl ExecutionPlan for BalancedScanExec {
    fn name(&self) -> &'static str {
        "BalancedScanExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.scan.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.scan]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        match &self.first {
            Some(first) => f(&first.filter),
            None => Ok(TreeNodeRecursion::Continue),
        }
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [scan] = &children[..] else {
            return internal_err!("a balanced scan has one input");
        };
        let source = |scan: &Arc<dyn ExecutionPlan>| {
            let source = scan.downcast_ref::<DataSourceExec>()?.data_source();
            Some(Arc::as_ptr(source) as *const ())
        };
        // The same rows, to read again.
        if source(scan).is_some() && source(scan) == source(&self.scan) {
            return Ok(Arc::new(Self {
                scan: scan.clone(),
                pieces: self.pieces.clone(),
                parts: self.parts.clone(),
                left_out: self.left_out,
                first: self.first.clone(),
                rounds: Mutex::default(),
                metrics: ExecutionPlanMetricsSet::new(),
            }));
        }
        let share = self.parts.is_none();
        Ok(match Self::try_new(scan, 0, share, &Above::default()) {
            Some(balanced) => Arc::new(balanced),
            None => scan.clone(),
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
        let schema = self.schema();
        let stored = self.stored(partition, &context);
        let stream =
            futures::stream::iter(stored.map(move |chunk| chunk.batch(&schema, 0, chunk.rows)));
        Ok(Box::pin(cooperative(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        ))))
    }
    fn child_stats_requests(&self, _: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(None)]
    }
    fn statistics_from_inputs(
        &self,
        inputs: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        // Any partition may have all rows, or none.
        Ok(match args.partition() {
            None if self.left_out > 0 || self.first.is_some() => {
                Arc::new(inputs[0].as_ref().clone().to_inexact())
            }
            None => inputs[0].clone(),
            Some(_) => Arc::new(Statistics::new_unknown(&self.schema())),
        })
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        match self.left_out > 0 || self.first.is_some() {
            true => CardinalityEffect::LowerEqual,
            false => CardinalityEffect::Equal,
        }
    }
}

/// Whether each group of `aggregate` allocates memory of its own. Threads that
/// finish at the same time then wait for each other to free it: 1.5M rows with
/// the least and greatest string of 100,000 groups took 250 ms from a plain
/// scan and 310 ms from a balanced one.
fn allocates(aggregate: &AggregateExec) -> bool {
    let schema = aggregate.input_schema();
    let small = |a: &Arc<AggregateFunctionExpr>| {
        let udf = a.fun().inner();
        let primitive = |arg: &Arc<dyn PhysicalExpr>| {
            (arg.data_type(&schema)).is_ok_and(|t| t.is_primitive() || t == DataType::Boolean)
        };
        udf.is::<Count>()
            || udf.is::<Avg>()
            || is_sum(udf)
            || (udf.is::<Min>() || udf.is::<Max>()) && a.expressions().iter().all(primitive)
    };
    !aggregate.group_expr().expr().is_empty() && !aggregate.aggr_expr().iter().all(small)
}

/// Balance the scans of `plan` with `min_rows` rows or more, but for those the
/// adapter's operators read themselves. Those whose rows the plan returns or
/// writes in the order of their partition only leave rows out: a table made of
/// them keeps the order.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    balance(plan, min_rows as usize, true, false, &Above::default())
}

/// `ordered`: the whole plan returns the rows of `plan` in their order.
/// `kept`: an aggregate that [`allocates`] reads them.
fn balance(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: usize,
    ordered: bool,
    kept: bool,
    above: &Above,
) -> Result<Arc<dyn ExecutionPlan>> {
    // A fused aggregate shares the rows of its scan itself.
    let fused = plan.is::<FusedAggregateExec>() && narrow::batch_rows(plan.children()[0]).is_some();
    if fused || plan.name().starts_with("Cube") || plan.is::<ClusteredAggregateExec>() {
        return Ok(plan);
    }
    if let Some(scan) = BalancedScanExec::try_new(&plan, min_rows, !ordered && !kept, above) {
        return Ok(Arc::new(scan));
    }
    let kept = match plan.downcast_ref::<AggregateExec>() {
        Some(aggregate) => allocates(aggregate),
        None => kept && (plan.is::<FilterExec>() || plan.is::<ProjectionExec>()),
    };
    let old: Vec<_> = plan.children().into_iter().cloned().collect();
    // What is not known here, as a statement that writes rows, reads them in
    // their order.
    let mixes = plan.is::<AggregateExec>()
        || plan.is::<FusedAggregateExec>()
        || plan.is::<RadixAggregateExec>()
        || plan.is::<RepartitionExec>()
        || plan.is::<CoalescePartitionsExec>()
        || plan.is::<SortExec>();
    let build = plan.is::<HashJoinExec>() || plan.is::<NestedLoopJoinExec>();
    let below = above.below(&plan);
    let new = (old.iter().enumerate())
        .map(|(i, child)| {
            let ordered = ordered && !mixes && !(build && i == 0);
            balance(child.clone(), min_rows, ordered, kept, &below)
        })
        .collect::<Result<Vec<_>>>()?;
    if old.iter().zip(&new).all(|(old, new)| Arc::ptr_eq(old, new)) {
        return Ok(plan);
    }
    let new = with_children(plan, new)?;
    if let Some(one) = one_sort(&new)? {
        return Ok(one);
    }
    Ok(match new.downcast_ref::<FilterExec>() {
        // With a size of one, a filter hands on what is left of each batch as it
        // is. It collects few rows for long otherwise, and the sort has to see
        // some before the scan can leave out others.
        Some(filter) if first_scan(filter.input()).is_some() => {
            Arc::new(filter.with_batch_size(1)?)
        }
        _ => new,
    })
}

/// `plan`, which merges the first rows of each partition of a filtered scan, with
/// one sort that sees the rows of all partitions, if that is better: the 10 rows
/// of ClickBench Q24 took 5M comparisons of strings with eight sorts, and take 2M
/// with one.
fn one_sort(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    /// `plan` with one partition: its sort, below no more than projections, takes
    /// the rows of all.
    fn of_all(
        plan: &Arc<dyn ExecutionPlan>,
        fetch: Option<usize>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if plan.is::<ProjectionExec>() {
            let input = of_all(plan.children()[0], fetch)?;
            let new = input.map(|input| with_children(plan.clone(), vec![input]));
            return new.transpose();
        }
        let better = |sort: &&SortExec| {
            let scan = first_scan(sort.input());
            sort.preserve_partitioning()
                && sort.fetch() == fetch
                && scan
                    .zip(fetch)
                    .is_some_and(|(s, rows)| s.for_one_sort(rows))
        };
        let Some(sort) = plan.downcast_ref::<SortExec>().filter(better) else {
            return Ok(None);
        };
        let input = Arc::new(CoalescePartitionsExec::new(sort.input().clone()));
        // The scan has the filter of this sort, which its copies share.
        let sort = with_children(plan.clone(), vec![input])?;
        let sort = sort.downcast_ref::<SortExec>().expect("a sort stays one");
        Ok(Some(Arc::new(
            sort.clone().with_preserve_partitioning(false),
        )))
    }
    let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>() else {
        return Ok(None);
    };
    let sorted = of_all(merge.input(), merge.fetch())?;
    let ordered = |plan: &Arc<dyn ExecutionPlan>| {
        let order = plan.equivalence_properties();
        order.ordering_satisfy(merge.expr().clone())
    };
    Ok(match sorted {
        Some(sorted) if ordered(&sorted)? => Some(sorted),
        _ => None,
    })
}

/// The scan whose rows `plan` hands on, if it leaves out those which do not come
/// first.
fn first_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<&BalancedScanExec> {
    if let Some(scan) = plan.downcast_ref::<BalancedScanExec>() {
        return scan.first.is_some().then_some(scan);
    }
    let through = plan.is::<FilterExec>() || plan.is::<ProjectionExec>();
    through.then(|| first_scan(plan.children()[0]))?
}
