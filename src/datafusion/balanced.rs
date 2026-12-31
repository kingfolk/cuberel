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
use super::{
    checked::is_sum,
    clustered::ClusteredAggregateExec,
    exec::with_children,
    fused::FusedAggregateExec,
    narrow::{self, Chunk, NarrowSource},
    radix::RadixAggregateExec,
};
use ::datafusion::{
    common::{Result, Statistics, internal_err, tree_node::TreeNodeRecursion},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::{SendableRecordBatchStream, TaskContext},
    functions_aggregate::{
        average::Avg,
        count::Count,
        min_max::{Max, Min},
    },
    physical_expr::{PhysicalExpr, aggregate::AggregateFunctionExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        aggregates::AggregateExec,
        coalesce_partitions::CoalescePartitionsExec,
        coop::cooperative,
        execution_plan::CardinalityEffect,
        filter::FilterExec,
        joins::{HashJoinExec, NestedLoopJoinExec},
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::sort::SortExec,
        statistics::{ChildStats, StatisticsArgs},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_schema::DataType;
use std::{
    fmt,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Rows a partition takes at a time.
const PIECE: usize = 1 << 14;

/// Rows of the batch `batch` of the partition `part`.
#[derive(Clone, Copy, Debug)]
struct Piece {
    part: usize,
    batch: usize,
    start: usize,
    rows: usize,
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
    rounds: Mutex<Vec<Round>>,
    metrics: ExecutionPlanMetricsSet,
}

fn memory(scan: &Arc<dyn ExecutionPlan>) -> Option<&MemorySourceConfig> {
    let source = scan.downcast_ref::<DataSourceExec>()?.data_source();
    source.downcast_ref::<MemorySourceConfig>()
}

impl BalancedScanExec {
    /// `scan`, when it reads `min_rows` rows or more in several partitions
    /// that promise nothing.
    fn try_new(scan: &Arc<dyn ExecutionPlan>, min_rows: usize) -> Option<Self> {
        let partitions = narrow::batch_rows(scan)?;
        if scan.fetch().is_some()
            || memory(scan).is_some_and(|source| !source.sort_information().is_empty())
            || partitions.len() < 2
        {
            return None;
        }
        let mut pieces = vec![];
        let mut all = 0;
        for (part, batches) in partitions.iter().enumerate() {
            for (batch, &rows) in batches.iter().enumerate() {
                all += rows;
                pieces.extend((0..rows).step_by(PIECE).map(|start| Piece {
                    part,
                    batch,
                    start,
                    rows: PIECE.min(rows - start),
                }));
            }
        }
        (all >= min_rows && pieces.len() > partitions.len()).then(|| Self {
            scan: scan.clone(),
            pieces: pieces.into(),
            rounds: Mutex::default(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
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
        let next = self.open(partition, task);
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let (scan, pieces) = (self.scan.clone(), self.pieces.clone());
        std::iter::from_fn(move || {
            let piece = pieces.get(next.fetch_add(1, Ordering::Relaxed))?;
            let chunk = narrow::chunk(&scan, piece.part, piece.batch)?;
            metrics.record_output(piece.rows);
            Some(chunk.slice(piece.start, piece.rows))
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

impl DisplayAs for BalancedScanExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BalancedScanExec")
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
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [scan] = &children[..] else {
            return internal_err!("a balanced scan has one input");
        };
        Ok(match Self::try_new(scan, 0) {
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
            None => inputs[0].clone(),
            Some(_) => Arc::new(Statistics::new_unknown(&self.schema())),
        })
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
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
/// adapter's operators read themselves, and those whose rows the plan returns
/// or writes in the order of their partition: a table made of them keeps it.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    balance(plan, min_rows as usize, true, false)
}

/// `ordered`: the whole plan returns the rows of `plan` in their order.
/// `kept`: an aggregate that [`allocates`] reads them.
fn balance(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: usize,
    ordered: bool,
    kept: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    // A fused aggregate shares the rows of its scan itself.
    let fused = plan.is::<FusedAggregateExec>() && narrow::batch_rows(plan.children()[0]).is_some();
    if fused || plan.name().starts_with("Cube") || plan.is::<ClusteredAggregateExec>() {
        return Ok(plan);
    }
    if let Some(scan) = BalancedScanExec::try_new(&plan, min_rows).filter(|_| !ordered && !kept) {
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
    let new = (old.iter().enumerate())
        .map(|(i, child)| {
            let ordered = ordered && !mixes && !(build && i == 0);
            balance(child.clone(), min_rows, ordered, kept)
        })
        .collect::<Result<Vec<_>>>()?;
    if old.iter().zip(&new).all(|(old, new)| Arc::ptr_eq(old, new)) {
        return Ok(plan);
    }
    with_children(plan, new)
}
