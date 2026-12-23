//! Filter, compute and sum up few groups in one pass, on the CPU.
//!
//! DataFusion runs TPC-H Q1 as a filter that copies the 98.6% of the rows it
//! keeps into new batches, a projection that writes every product to a new
//! array, and an aggregate that adds each of them up in a loop of its own,
//! with 128-bit integers throughout. On SF10 the copy alone was half of the
//! time (`docs/experiments/cpu-fused-aggregate-2026-12-22.md`).
//!
//! [`FusedAggregateExec`] replaces a partial aggregate and the filters and
//! projections below it. It takes [`kernel::BLOCK`] rows at a time, so that
//! everything computed for them stays in the L1 cache:
//!
//! 1. The conjuncts of the filters mark the rows that pass, the ones that
//!    drop most rows for their cost first. When few rows are left, the rest
//!    of the work is done for a list of them. Otherwise it is done for the
//!    whole block, and the rows that failed go to a group nobody reads.
//! 2. Every column is read into words of 64 bits, taking a bound on their
//!    magnitudes along the way. The bounds of all expressions follow from
//!    these. When one does not fit, the block is handed to DataFusion's own
//!    expressions, and nothing is assumed about the data or its declared
//!    precision.
//! 3. The keys' values get small codes, which find the row's group in a table
//!    without hashing ([`groups`]).
//! 4. All sums of a row are added in one step. They are words too: they move
//!    to 128 bits before their bounds could overflow.
//!
//! The output is the partial states DataFusion's own operator would produce.
//! Its final aggregate merges them, so means, rounding and empty inputs stay
//! its concern, and any split of the rows between partitions is right. The
//! operator makes use of that: over a memory snapshot its partitions take the
//! next rows from a common list, since a partition on one of the slow cores
//! would otherwise keep the others waiting.
//!
//! Columns that [`super::narrow`] keeps in fewer bytes are read as they are:
//! words are loaded from any integer type, and a string's code finds the
//! key's code without looking at the string.
//!
//! A `GROUP BY` is only rewritten when a sample of its snapshot has few
//! groups. Should there be many after all, the states collected so far are
//! output early, as often as needed.
use super::{
    dictionary::columns,
    estimate,
    global::row_bound,
    narrow::{Chunk, NarrowSource},
};
use ::datafusion::{
    common::{
        Result, internal_err,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::PhysicalExpr,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
        aggregates::AggregateExec,
        metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{ArrayRef, RecordBatch};
use futures::StreamExt;
use program::Program;
use std::{
    fmt,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};
use worker::Worker;

mod groups;
mod kernel;
mod program;
mod worker;

/// Groups a sample may have for a `GROUP BY` over columns of their SQL types to
/// be rewritten.
const WIDE_GROUPS: usize = 64;
/// Sampled rows per group from which the sample is taken to have seen most.
const SAMPLED_ROWS: usize = 8;
/// Rows a partition takes from the common list at a time.
const MORSEL: usize = 1 << 16;

/// Consecutive rows of a snapshot's batch.
struct Piece {
    batch: Arc<Chunk>,
    start: usize,
    rows: usize,
}

/// The rows of a snapshot, for every partition to take from.
struct Morsels {
    /// Pieces of [`MORSEL`] rows together, or a little more.
    pieces: Vec<Vec<Piece>>,
    next: AtomicUsize,
}

impl Morsels {
    /// Of a scan of a memory snapshot without a limit.
    fn new(input: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let source = input.downcast_ref::<DataSourceExec>()?;
        if source.fetch().is_some() {
            return None;
        }
        let batches: Vec<Chunk> = match NarrowSource::of(input) {
            Some(narrow) => narrow.partitions().flatten().collect(),
            None => {
                let memory = source.data_source().downcast_ref::<MemorySourceConfig>()?;
                let batches = memory.partitions().iter().flatten();
                let project = |batch: &RecordBatch| match memory.projection() {
                    Some(p) => Some(Chunk::from(&batch.project(p).ok()?)),
                    None => Some(Chunk::from(batch)),
                };
                batches.map(project).collect::<Option<_>>()?
            }
        };
        let (mut pieces, mut open, mut held) = (vec![], vec![], 0);
        for batch in batches {
            let batch = Arc::new(batch);
            for start in (0..batch.rows).step_by(MORSEL) {
                let rows = MORSEL.min(batch.rows - start);
                open.push(Piece {
                    batch: batch.clone(),
                    start,
                    rows,
                });
                held += rows;
                if held >= MORSEL {
                    pieces.push(std::mem::take(&mut open));
                    held = 0;
                }
            }
        }
        pieces.push(open);
        Some(Self {
            pieces,
            next: AtomicUsize::new(0),
        })
    }

    fn take(&self) -> Option<&[Piece]> {
        let next = self.next.fetch_add(1, Ordering::Relaxed);
        self.pieces.get(next).map(Vec::as_slice)
    }
}

/// One execution's morsels, which every partition takes from.
struct Round {
    task: Weak<TaskContext>,
    opened: Vec<bool>,
    morsels: Arc<Morsels>,
}

enum Source {
    Morsels(Arc<Morsels>),
    Stream(SendableRecordBatchStream),
}

/// See the module documentation.
pub(crate) struct FusedAggregateExec {
    /// The partial aggregate it replaces.
    source: Arc<dyn ExecutionPlan>,
    /// Below the filters and projections it replaces.
    input: Arc<dyn ExecutionPlan>,
    program: Arc<Program>,
    rounds: Mutex<Vec<Round>>,
    metrics: ExecutionPlanMetricsSet,
}

impl FusedAggregateExec {
    /// `plan`, a partial aggregate, when all of it is supported.
    pub(crate) fn try_new(plan: &Arc<dyn ExecutionPlan>) -> Option<Self> {
        let (program, input) = Program::compile(plan)?;
        Some(Self {
            source: plan.clone(),
            input,
            program: Arc::new(program),
            rounds: Mutex::default(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    pub(crate) fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.source.clone()
    }

    /// Whether a sample of the snapshot shows few groups.
    fn few_groups(&self) -> bool {
        let Some(aggregate) = self.source.downcast_ref::<AggregateExec>() else {
            return false;
        };
        if self.program.keys.is_empty() {
            return true;
        }
        let Some((batches, _)) = estimate::sample(aggregate.input(), 0) else {
            return false;
        };
        let keys = aggregate.group_expr().expr();
        // Rows of narrow columns are widened for any other aggregate, which
        // costs more than groups that do not fit.
        let (most, rows_each) = match NarrowSource::of(&self.input) {
            Some(_) => (groups::MAX_GROUPS, 0),
            None => (WIDE_GROUPS, SAMPLED_ROWS),
        };
        let mut groups = groups::Groups::new(keys.len());
        let mut numbers = [0; kernel::BLOCK];
        let mut rows = 0;
        for batch in &batches {
            let n = batch.num_rows().min(kernel::BLOCK);
            let evaluate =
                |key: &Arc<dyn PhysicalExpr>| key.evaluate(batch)?.into_array(batch.num_rows());
            let Ok(keys) = (keys.iter())
                .map(|(key, _)| Ok(evaluate(key)?.slice(0, n)))
                .collect::<Result<Vec<ArrayRef>>>()
            else {
                return false;
            };
            rows += n;
            let assigned = groups.assign(&keys, groups::Rows::All(n), &mut numbers);
            if !matches!(assigned, Ok(true)) || groups.len() > most {
                return false;
            }
        }
        rows >= rows_each * groups.len()
    }

    /// The input of `partition` in the execution `task`.
    fn open(&self, partition: usize, task: &Arc<TaskContext>) -> Result<Source> {
        let mut rounds = self.rounds.lock().unwrap();
        rounds.retain(|r| r.task.strong_count() > 0);
        let mine = |r: &Round| r.task.as_ptr() == Arc::as_ptr(task);
        // A partition opened twice starts the input again.
        if let Some(i) = rounds.iter().position(|r| mine(r) && !r.opened[partition]) {
            rounds[i].opened[partition] = true;
            let morsels = rounds[i].morsels.clone();
            if rounds[i].opened.iter().all(|opened| *opened) {
                rounds.swap_remove(i);
            }
            return Ok(Source::Morsels(morsels));
        }
        let Some(morsels) = Morsels::new(&self.input) else {
            return Ok(Source::Stream(self.input.execute(partition, task.clone())?));
        };
        let morsels = Arc::new(morsels);
        rounds.retain(|r| !mine(r));
        let mut opened = vec![false; self.input.output_partitioning().partition_count()];
        opened[partition] = true;
        if opened.len() > 1 {
            rounds.push(Round {
                task: Arc::downgrade(task),
                opened,
                morsels: morsels.clone(),
            });
        }
        Ok(Source::Morsels(morsels))
    }
}

impl fmt::Debug for FusedAggregateExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedAggregateExec")
            .field("source", &self.source)
            .finish()
    }
}

impl DisplayAs for FusedAggregateExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FusedAggregateExec: ")?;
        self.source.fmt_as(t, f)?;
        if let Some(predicate) = &self.program.predicate {
            write!(f, ", filter={predicate}")?;
        }
        Ok(())
    }
}

impl ExecutionPlan for FusedAggregateExec {
    fn name(&self) -> &'static str {
        "FusedAggregateExec"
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
        let program = &self.program;
        let sums = program
            .sums
            .iter()
            .chain(program.extremes.iter().map(|(a, _)| a));
        for expr in program.predicate.iter().chain(sums.map(|a| &a.expr)) {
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
        let source = replace_input(&self.source, &self.input, children[0].clone())?;
        // An input with other properties may leave the supported shape.
        Ok(match Self::try_new(&source) {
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
        let count = |name| MetricBuilder::new(&self.metrics).counter(name, partition);
        let run = Run {
            source: Some(self.open(partition, &context)?),
            worker: Worker::new(self.program.clone()),
            program: self.program.clone(),
            metrics: BaselineMetrics::new(&self.metrics, partition),
            native: count("native_rows"),
            wide: count("wide_rows"),
        };
        let stream = futures::stream::try_unfold(run, async |mut run| {
            Ok(run.next().await?.map(|batch| (batch, run)))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.source.schema(),
            stream,
        )))
    }
}

/// One partition being executed.
struct Run {
    /// `None` once it ended.
    source: Option<Source>,
    worker: Worker,
    program: Arc<Program>,
    metrics: BaselineMetrics,
    native: Count,
    wide: Count,
}

impl Run {
    async fn next(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.worker.ready.pop() {
                self.metrics.record_output(batch.num_rows());
                return Ok(Some(batch));
            }
            let more = match &mut self.source {
                None => return Ok(None),
                Some(Source::Morsels(morsels)) => {
                    let _timer = self.metrics.elapsed_compute().timer();
                    let pieces = morsels.take();
                    for piece in pieces.into_iter().flatten() {
                        self.worker.push(&piece.batch, piece.start, piece.rows)?;
                    }
                    pieces.is_some()
                }
                Some(Source::Stream(input)) => match input.next().await {
                    Some(batch) => {
                        let batch = batch?;
                        let _timer = self.metrics.elapsed_compute().timer();
                        self.worker
                            .push(&Chunk::from(&batch), 0, batch.num_rows())?;
                        true
                    }
                    None => false,
                },
            };
            if more {
                // Lets the query be stopped, and other tasks run.
                tokio::task::yield_now().await;
                continue;
            }
            let _timer = self.metrics.elapsed_compute().timer();
            self.source = None;
            self.worker.flush(&self.program)?;
            self.native.add(self.worker.native_rows);
            self.wide.add(self.worker.wide_rows);
        }
    }
}

/// `plan` with `new` in place of `old`, which is below filters and projections.
fn replace_input(
    plan: &Arc<dyn ExecutionPlan>,
    old: &Arc<dyn ExecutionPlan>,
    new: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if Arc::ptr_eq(plan, old) {
        return Ok(new);
    }
    let [child] = plan.children()[..] else {
        return internal_err!("a fused aggregate lost its input");
    };
    let child = replace_input(child, old, new)?;
    plan.clone().replace_children(
        vec![child],
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
}

/// Replace every supported aggregate left on the CPU whose input may have
/// `min_rows` rows or more; with `narrow`, only those over narrow columns.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
    narrow: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan
        .transform_down(|plan| {
            if !plan.is::<AggregateExec>() {
                return Ok(Transformed::no(plan));
            }
            let fused = FusedAggregateExec::try_new(&plan)
                .filter(|f| !narrow || NarrowSource::of(&f.input).is_some())
                .filter(|f| row_bound(&f.input, 0).is_ok_and(|rows| rows >= min_rows))
                .filter(FusedAggregateExec::few_groups);
            Ok(match fused {
                Some(exec) => Transformed::yes(Arc::new(exec) as Arc<dyn ExecutionPlan>),
                None => Transformed::no(plan),
            })
        })?
        .data)
}
