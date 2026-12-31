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
//! Inner joins below it that find at most one row for each of the scan's rows
//! are part of it too ([`lookup`]). A star query (SSB's Q2 to Q4) keeps one row
//! in 10 to 100,000 of its fact table, and DataFusion copies the rows that one
//! join keeps for the next to look at. Here every join is one more test, and
//! only its keys' numbers take part in finding the group: 5. a table of one or
//! two bytes per value of the key holds the number of its row's group, or 0
//! where a filter on the dimension left no row.
//!
//! A `GROUP BY` is only rewritten when a sample of its snapshot has few
//! groups. Should there be many after all, the states collected so far are
//! output early, as often as needed.
use super::{
    bounds::{self, BLOCK},
    dictionary::columns,
    estimate,
    exec::with_children,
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
    physical_expr::{
        PhysicalExpr,
        aggregate::AggregateFunctionExpr,
        expressions::{Column, Literal},
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        SendableRecordBatchStream,
        aggregates::AggregateExec,
        execution_plan::reset_plan_states,
        metrics::{BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::RecordBatch;
use futures::{StreamExt, TryStreamExt};
use groups::{Groups, Part, Rows};
use lookup::{Lookup, Table};
use program::Program;
use std::{
    fmt,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};
use tokio::sync::OnceCell;
use worker::Worker;

mod groups;
mod kernel;
pub(crate) mod lookup;
mod program;
mod worker;

/// Groups a sample may have for a `GROUP BY` over columns of their SQL types to
/// be rewritten.
const WIDE_GROUPS: usize = 64;
/// Sampled rows per group from which the sample is taken to have seen most.
const SAMPLED_ROWS: usize = 8;
/// Build rows from which numbering them takes milliseconds.
const MANY_BUILT: f64 = (1 << 16) as f64;
/// Rows to add up for each of them that make up for it.
const ROWS_PER_BUILT: f64 = 2.0;
/// Rows a partition takes from the common list at a time.
const MORSEL: usize = 1 << 16;
const _: () = assert!(MORSEL.is_multiple_of(BLOCK));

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
    /// Of a scan of a memory snapshot without a limit, but for the blocks in
    /// which no row passes `filters`.
    fn new(input: &Arc<dyn ExecutionPlan>, filters: &[Arc<dyn PhysicalExpr>]) -> Option<Self> {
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
        let blocks = batches.iter().map(|b| b.rows.div_ceil(BLOCK)).sum();
        let keep = bounds::kept(input, filters, blocks);
        let mut blocks = keep.iter().flatten();
        let (mut pieces, mut open, mut held) = (vec![], vec![], 0);
        for batch in batches {
            let batch = Arc::new(batch);
            for start in (0..batch.rows).step_by(MORSEL) {
                let end = (start + MORSEL).min(batch.rows);
                let kept: Vec<_> = (start..end)
                    .step_by(BLOCK)
                    .filter(|_| *blocks.next().unwrap_or(&true))
                    .collect();
                let (Some(&start), Some(&last)) = (kept.first(), kept.last()) else {
                    continue;
                };
                let rows = (last + BLOCK).min(end) - start;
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

/// What the partitions of one execution share.
struct Round {
    task: Weak<TaskContext>,
    opened: Vec<bool>,
    shared: Shared,
}

#[derive(Clone, Default)]
struct Shared {
    /// What every partition takes its rows from, unless it reads its own.
    morsels: Option<Arc<Morsels>>,
    tables: Arc<OnceCell<Tables>>,
}

/// One per lookup. When they hold more than was estimated, the plan to run
/// instead: the joins and all else on their own.
type Tables = std::result::Result<Arc<[Table]>, Arc<dyn ExecutionPlan>>;

enum Source {
    Morsels(Arc<Morsels>),
    Stream(SendableRecordBatchStream),
}

/// A fused aggregate all of whose keys come from its joins, for an operator
/// that computes the same elsewhere ([`super::star`]).
pub(crate) struct Star {
    /// What the joins, the filters and the aggregate read.
    pub(crate) input: Arc<dyn ExecutionPlan>,
    pub(crate) columns: usize,
    pub(crate) predicate: Option<Arc<dyn PhysicalExpr>>,
    pub(crate) aggregates: Vec<Arc<AggregateFunctionExpr>>,
    pub(crate) lookups: Vec<Lookup>,
    /// Of each key, the lookup and the position among the lookup's columns.
    pub(crate) keys: Vec<(usize, usize)>,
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
        let turned = lookup::largest_right(plan).and_then(|plan| {
            let (program, input) = Program::compile(&plan)?;
            // Without its joins it is not better than it was.
            (!program.lookups.is_empty()).then_some((plan, program, input))
        });
        let (source, program, input) = match turned {
            Some(turned) => turned,
            None => {
                let (program, input) = Program::compile(plan)?;
                (plan.clone(), program, input)
            }
        };
        Some(Self {
            source,
            input,
            program: Arc::new(program),
            rounds: Mutex::default(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    pub(crate) fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.source.clone()
    }

    pub(crate) fn star(&self) -> Option<Star> {
        let program = &self.program;
        if program.lookups.is_empty() {
            return None;
        }
        let key = |key: &program::Key| match *key {
            program::Key::Joined(lookup, column) => Some((lookup, column)),
            program::Key::Column(_) => None,
        };
        let aggregates = self.source.downcast_ref::<AggregateExec>()?.aggr_expr();
        let over_input = |(aggregate, arg): (&Arc<AggregateFunctionExpr>, &Arc<_>)| {
            let aggregate = aggregate.with_new_expressions(vec![Arc::clone(arg)], vec![])?;
            Some(Arc::new(aggregate))
        };
        Some(Star {
            input: self.input.clone(),
            columns: program.columns.len(),
            predicate: program.predicate.clone(),
            aggregates: (aggregates.iter().zip(&program.args))
                .map(over_input)
                .collect::<Option<_>>()?,
            lookups: program.lookups.clone(),
            keys: program.keys.iter().map(key).collect::<Option<_>>()?,
        })
    }

    /// Whether the build of the only join has columns to group by, and so many
    /// rows next to those that are left to add up that to number them takes
    /// longer than the join does. More joins would each write their rows.
    fn builds_too_much(&self) -> bool {
        let [lookup] = &self.program.lookups[..] else {
            return false;
        };
        let rows = |plan| estimate::rows(plan).unwrap_or(0.0);
        let built = rows(&lookup.build);
        !lookup.columns.is_empty()
            && built >= MANY_BUILT
            && estimate::rows(self.source.children()[0])
                .is_some_and(|rows| rows < built * ROWS_PER_BUILT)
    }

    /// Whether samples of the inputs show few values of every part of the key.
    fn few_joined_groups(&self) -> bool {
        let values = |part: &program::Part| match *part {
            program::Part::Column(c) => distinct(&self.input, &[c]),
            program::Part::Lookup(l) => {
                let lookup = &self.program.lookups[l];
                distinct(&lookup.build, &lookup.columns)
            }
        };
        let groups = self.program.parts.iter().map(values);
        groups
            .product::<Option<f64>>()
            .is_some_and(|groups| groups <= groups::MAX_GROUPS as f64)
    }

    /// Whether DataFusion's operators do the same work faster: one aggregate
    /// of a plain column or of no column, without groups. On an M1 and 6
    /// million rows, they counted those a filter keeps in 3.0 ms instead of
    /// 4.1 and averaged a decimal of them in 5.0 instead of 5.6. Narrow
    /// columns would have to be widened for them.
    fn does_too_little(&self) -> bool {
        let program = &self.program;
        let read = |arg: &&Arc<dyn PhysicalExpr>| !arg.is::<Literal>();
        let mut read = program.args.iter().filter(read);
        program.keys.is_empty()
            && program.lookups.is_empty()
            && read.next().is_none_or(|arg| arg.is::<Column>())
            && read.next().is_none()
            && NarrowSource::of(&self.input).is_none()
    }

    /// Whether a sample of the snapshot shows few groups.
    fn few_groups(&self) -> bool {
        if !self.program.lookups.is_empty() {
            return self.few_joined_groups();
        }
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
        let mut groups = Groups::new(keys.len());
        let mut numbers = [0; kernel::BLOCK];
        let mut rows = 0;
        for batch in &batches {
            let n = batch.num_rows().min(kernel::BLOCK);
            let evaluate =
                |key: &Arc<dyn PhysicalExpr>| key.evaluate(batch)?.into_array(batch.num_rows());
            let Ok(keys) = (keys.iter())
                .map(|(key, _)| Ok(Part::Values(evaluate(key)?.slice(0, n))))
                .collect::<Result<Vec<_>>>()
            else {
                return false;
            };
            rows += n;
            let assigned = groups.assign(&keys, Rows::All(n), &mut numbers);
            if !matches!(assigned, Ok(true)) || groups.len() > most {
                return false;
            }
        }
        rows >= rows_each * groups.len()
    }

    /// What `partition` shares with the others in the execution `task`.
    fn open(&self, partition: usize, task: &Arc<TaskContext>) -> Shared {
        let mut rounds = self.rounds.lock().unwrap();
        rounds.retain(|r| r.task.strong_count() > 0);
        let mine = |r: &Round| r.task.as_ptr() == Arc::as_ptr(task);
        // A partition opened twice starts the input again.
        if let Some(i) = rounds.iter().position(|r| mine(r) && !r.opened[partition]) {
            rounds[i].opened[partition] = true;
            let shared = rounds[i].shared.clone();
            if rounds[i].opened.iter().all(|opened| *opened) {
                rounds.swap_remove(i);
            }
            return shared;
        }
        let shared = Shared {
            morsels: Morsels::new(&self.input, self.program.predicate.as_slice()).map(Arc::new),
            tables: Arc::default(),
        };
        rounds.retain(|r| !mine(r));
        let mut opened = vec![false; self.input.output_partitioning().partition_count()];
        opened[partition] = true;
        if opened.len() > 1 {
            rounds.push(Round {
                task: Arc::downgrade(task),
                opened,
                shared: shared.clone(),
            });
        }
        shared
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
        if !self.program.lookups.is_empty() {
            let schema = self.input.schema();
            let joins = self.program.lookups.iter().map(|lookup| {
                let build = lookup.build.schema();
                let (key, build_key) = (schema.field(lookup.key), build.field(lookup.build_key));
                format!("{} = {}", key.name(), build_key.name())
            });
            write!(f, ", joins=[{}]", joins.collect::<Vec<_>>().join(", "))?;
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
        let builds = self.program.lookups.iter().map(|l| &l.build);
        [&self.input].into_iter().chain(builds).collect()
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
        let old = self.children();
        if children.len() != old.len() {
            return internal_err!("a fused aggregate has {} inputs", old.len());
        }
        let source = replace_inputs(&self.source, &old, &children)?;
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
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let (native, wide) = (count("native_rows"), count("wide_rows"));
        let build_time = MetricBuilder::new(&self.metrics).subset_time("build_time", partition);
        let shared = self.open(partition, &context);
        let (program, original) = (self.program.clone(), self.source.clone());
        let input = match &shared.morsels {
            Some(morsels) => Source::Morsels(morsels.clone()),
            None => Source::Stream(self.input.execute(partition, context.clone())?),
        };
        let schema = self.source.schema();
        let stream = futures::stream::once(async move {
            let timer = build_time.timer();
            let build = || collect_tables(&program, &original, &context);
            let tables = shared.tables.get_or_try_init(build).await?.clone();
            timer.done();
            let tables = match tables {
                Ok(tables) => tables,
                Err(plan) => return plan.execute(partition, context),
            };
            let Some(worker) = Worker::new(program.clone(), tables) else {
                return internal_err!("the keys of a fused aggregate do not fit");
            };
            let run = Run {
                source: Some(input),
                worker,
                program,
                metrics,
                native,
                wide,
            };
            let stream = futures::stream::try_unfold(run, async |mut run| {
                Ok(run.next().await?.map(|batch| (batch, run)))
            });
            let stream = RecordBatchStreamAdapter::new(original.schema(), stream);
            Ok(Box::pin(stream) as SendableRecordBatchStream)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream.try_flatten(),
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

/// The tables of all lookups of `program`, which `source` was compiled to.
async fn collect_tables(
    program: &Arc<Program>,
    source: &Arc<dyn ExecutionPlan>,
    task: &Arc<TaskContext>,
) -> Result<Tables> {
    let tables = (program.lookups.iter()).map(|lookup| Table::collect(lookup, task));
    let tables = futures::future::try_join_all(tables).await?;
    let tables: Option<Arc<[Table]>> = tables.into_iter().collect();
    Ok(
        match tables.filter(|t| Worker::new(program.clone(), t.clone()).is_some()) {
            Some(tables) => Ok(tables),
            // Its joins would start the builds a second time.
            None => Err(reset_plan_states(source.clone())?),
        },
    )
}

/// About how many different values `columns` of `plan` have together, as far
/// as a sample tells.
fn distinct(plan: &Arc<dyn ExecutionPlan>, columns: &[usize]) -> Option<f64> {
    let (batches, scale) = estimate::sample(plan, 0)?;
    let mut groups = Groups::new(columns.len());
    let mut numbers = [0; kernel::BLOCK];
    let mut rows = 0;
    for batch in &batches {
        let n = batch.num_rows().min(kernel::BLOCK);
        let value = |&c: &usize| Part::Values(batch.column(c).slice(0, n));
        let values: Vec<_> = columns.iter().map(value).collect();
        if !groups.assign(&values, Rows::All(n), &mut numbers).ok()? {
            return None;
        }
        rows += n;
    }
    // As many in the rest of the rows where they do not repeat.
    let new = if groups.len() * 2 > rows { scale } else { 1.0 };
    Some(groups.len() as f64 * new.max(1.0))
}

/// `plan` with each of `new` in place of the one of `old`, which are below
/// filters, projections and joins.
pub(crate) fn replace_inputs(
    plan: &Arc<dyn ExecutionPlan>,
    old: &[&Arc<dyn ExecutionPlan>],
    new: &[Arc<dyn ExecutionPlan>],
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(i) = old.iter().position(|old| Arc::ptr_eq(plan, old)) {
        return Ok(new[i].clone());
    }
    if plan.children().is_empty() {
        return internal_err!("a fused aggregate lost its input");
    }
    let children = (plan.children().into_iter())
        .map(|child| replace_inputs(child, old, new))
        .collect::<Result<_>>()?;
    with_children(plan.clone(), children)
}

/// `plan`, a partial aggregate, fused when all of it is supported and its input
/// may have `min_rows` rows or more, and few groups; with `narrow`, only over
/// narrow columns and without joins.
fn fused(
    plan: &Arc<dyn ExecutionPlan>,
    min_rows: u64,
    narrow: bool,
) -> Option<Arc<dyn ExecutionPlan>> {
    let fused = FusedAggregateExec::try_new(plan)
        .filter(|f| !narrow || f.program.lookups.is_empty() && NarrowSource::of(&f.input).is_some())
        .filter(|f| row_bound(&f.input, 0).is_ok_and(|rows| rows >= min_rows))
        .filter(|f| !f.builds_too_much() && !f.does_too_little())
        .filter(FusedAggregateExec::few_groups)?;
    Some(Arc::new(fused))
}

/// `plan` fused with joins below it, which it may already be.
pub(super) fn with_joins(
    plan: &Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Option<(Arc<dyn ExecutionPlan>, Star)> {
    let plan = match plan.is::<FusedAggregateExec>() {
        true => plan.clone(),
        false => fused(plan, min_rows, false)?,
    };
    let star = plan.downcast_ref::<FusedAggregateExec>()?.star()?;
    Some((plan, star))
}

/// Replace every supported aggregate left on the CPU whose input may have
/// `min_rows` rows or more; with `narrow`, only those over narrow columns and
/// without joins, whose scans were made for them.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
    narrow: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(plan
        .transform_down(|plan| {
            Ok(match fused(&plan, min_rows, narrow) {
                Some(fused) => Transformed::yes(fused),
                None => Transformed::no(plan),
            })
        })?
        .data)
}
