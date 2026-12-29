//! Lets a query be stopped while it joins without keys.
//!
//! A task ends, and a timer fires, only where the query gives its thread back.
//! DataFusion does so when a scan has handed on enough batches, but a nested
//! loop or cross join makes many batches out of one: under an aggregate, such
//! a join kept every thread for seconds. [`YieldExec`] above it returns the
//! thread after [`TURN`].
//!
//! In a browser there is only one thread, and nothing counts the batches of a
//! scan: there, [`OneThreadRule`] does the same above the scans and the joins
//! with keys, and joins that make few rows out of many pairs get their input in
//! slices. It also takes the place of what DataFusion does with tasks and
//! 64-bit sizes, see [`Work`].
//!
//! [`CompactRule`] is for a query that runs again with little memory: the same
//! node gives sorts batches that count only what they need.
use super::task;
use ::datafusion::{
    arrow::compute::concat_batches,
    common::{
        Result, Statistics,
        config::ConfigOptions,
        internal_err,
        stats::Precision,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, TaskContext},
    logical_expr::LogicalPlan,
    physical_expr::PhysicalExpr,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
        RecordBatchStream,
        analyze::AnalyzeExec,
        coalesce_partitions::CoalescePartitionsExec,
        display::DisplayableExecutionPlan,
        execution_plan::{CardinalityEffect, replace_children_if_necessary},
        joins::{CrossJoinExec, NestedLoopJoinExec},
        metrics::Time,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        statistics::{ChildStats, StatisticsArgs, StatisticsContext},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{Array, ArrayRef, RecordBatch, StringArray, cast::AsArray};
use arrow_schema::{DataType, FieldRef, SchemaRef};
use cubecl::benchmark::Instant;
use futures::{Stream, StreamExt, TryStreamExt};
use std::{
    fmt,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

/// How long an operator may keep its thread.
const TURN: Duration = Duration::from_millis(10);
/// The same for a join without keys, which is faster with more rows at a time.
const LONG_TURN: Duration = Duration::from_millis(250);
/// The same where it would need several times as long with fewer rows.
const LONGEST_TURN: Duration = Duration::from_secs(1);

/// The time an operator may keep its thread, for one that does much between two
/// batches.
pub(super) struct Turn {
    start: Option<Instant>,
    /// Where the time goes.
    spent: Time,
}

impl Turn {
    pub(super) fn new(spent: Time) -> Self {
        let start = Some(Instant::now());
        Self { start, spent }
    }

    /// Give the thread back if it is time to.
    pub(super) async fn rest(&mut self) {
        if self.start.is_some_and(|start| start.elapsed() > TURN) {
            self.pause();
            let mut gave = false;
            let turn = |cx: &mut Context<'_>| {
                if std::mem::replace(&mut gave, true) {
                    return Poll::Ready(());
                }
                cx.waker().wake_by_ref();
                Poll::Pending
            };
            std::future::poll_fn(turn).await;
            self.resume();
        }
    }

    /// Before something else is awaited.
    pub(super) fn pause(&mut self) {
        if let Some(start) = self.start.take() {
            self.spent.add_duration(start.elapsed());
        }
    }

    pub(super) fn resume(&mut self) {
        self.start = Some(Instant::now());
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.pause();
    }
}

/// Whether `plan` is a [`YieldExec`] with the rows of its input.
pub(super) fn same_rows(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let exec = plan.downcast_ref::<YieldExec>();
    exec.is_some_and(|exec| !matches!(exec.work, Work::Analyze { .. }))
}

/// Puts a [`YieldExec`] above every join without keys.
#[derive(Debug)]
pub(super) struct YieldRule;

impl PhysicalOptimizerRule for YieldRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            let multiplies = (plan.is::<NestedLoopJoinExec>() || plan.is::<CrossJoinExec>())
                && !plan.children().into_iter().any(one_row);
            Ok(match multiplies {
                true => Transformed::yes(YieldExec::above(plan, Work::Yield)),
                false => Transformed::no(plan),
            })
        })
        .data()
    }

    fn name(&self) -> &str {
        "cuberel_yield"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Puts a [`Work::Compact`] below whatever sorts text or merges sorted text.
#[derive(Debug)]
pub(super) struct CompactRule;

impl PhysicalOptimizerRule for CompactRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            // The first rows of an order copy what they keep on their own.
            let sort = plan.downcast_ref::<SortExec>();
            let holds = sort.is_some_and(|sort| sort.fetch().is_none())
                || plan.is::<SortPreservingMergeExec>();
            let views = |field: &FieldRef| {
                matches!(field.data_type(), DataType::Utf8View | DataType::BinaryView)
            };
            if !holds || !plan.schema().fields().iter().any(views) {
                return Ok(Transformed::no(plan));
            }
            let input = YieldExec::above(plan.children()[0].clone(), Work::Compact);
            replace_children_if_necessary(plan, vec![input]).map(Transformed::yes)
        })
        .data()
    }

    fn name(&self) -> &str {
        "cuberel_compact"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// `plan` for a program without a runtime, as in a browser. `EXPLAIN ANALYZE`
/// runs its query in tasks, and no optimizer rule gets to see more than that
/// query.
#[cfg(any(target_arch = "wasm32", test))]
pub fn without_tasks(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    match plan.downcast_ref::<AnalyzeExec>() {
        Some(analyze) => {
            let verbose = analyze.verbose();
            YieldExec::above(analyze.input().clone(), Work::Analyze { verbose })
        }
        None => plan,
    }
}

/// Puts a [`YieldExec`] wherever a browser needs one: see [`Work`].
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug)]
pub(super) struct OneThreadRule;

#[cfg(any(target_arch = "wasm32", test))]
impl PhysicalOptimizerRule for OneThreadRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        options: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use ::datafusion::physical_plan::joins::HashJoinExec;
        let parts = |p: &Arc<dyn ExecutionPlan>| p.output_partitioning().partition_count();
        let joins = |p: &Arc<dyn ExecutionPlan>| p.is::<HashJoinExec>();
        let large = options.execution.batch_size.get() > COMPARED_ROWS;
        let plan = plan.transform_up(|plan| {
            // Operators of the GPU wait for each request, and look at their scan.
            let on_gpu = plan.name().starts_with("Cube");
            let merges = plan.is::<CoalescePartitionsExec>();
            let sorts = plan.downcast_ref::<SortExec>();
            let sorts = sorts.is_some_and(|sort| sort.fetch().is_none());
            let slices = drops_pairs(&plan);
            let keys = joins(&plan);
            let compares = slices && !keys && large;
            let mut changed = false;
            let children = plan.children().into_iter().cloned().enumerate();
            let children = children.map(|(side, mut input)| {
                let scans = input.children().is_empty();
                let works = [
                    ((scans || joins(&input)) && !on_gpu, Work::Yield),
                    (compares, Work::Around),
                    (slices && side == 1, Work::Slice { keys }),
                    // It hands on a single partition as it is.
                    (merges && parts(&input) > 1, Work::InTurn),
                    (sorts, Work::Gather),
                ];
                for (_, work) in works.into_iter().filter(|(needed, _)| *needed) {
                    input = YieldExec::above(input, work);
                    changed = true;
                }
                input
            });
            let children = children.collect();
            if !changed {
                return Ok(Transformed::no(plan));
            }
            let plan = replace_children_if_necessary(plan, children)?;
            Ok(Transformed::yes(match compares {
                true => YieldExec::above(plan, Work::Compare),
                false => plan,
            }))
        });
        let plan = match plan.data()? {
            plan if joins(&plan) => YieldExec::above(plan, Work::Yield),
            plan => plan,
        };
        // Whoever reads the rows of the query merges its partitions, too.
        Ok(match parts(&plan) {
            0 | 1 => plan,
            _ => YieldExec::above(plan, Work::InTurn),
        })
    }

    fn name(&self) -> &str {
        "cuberel_one_thread"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Whether `plan` is a join that can compare many pairs of rows without making
/// rows of them. It asks for the next batch of its second input after all the
/// pairs of the last one.
#[cfg(any(target_arch = "wasm32", test))]
fn drops_pairs(plan: &Arc<dyn ExecutionPlan>) -> bool {
    use ::datafusion::{
        common::JoinType::{Full, Inner, Left, Right},
        physical_plan::joins::HashJoinExec,
    };
    match plan.downcast_ref::<HashJoinExec>() {
        Some(join) => {
            join.filter().is_some() || !matches!(join.join_type(), Inner | Left | Right | Full)
        }
        None => plan.is::<NestedLoopJoinExec>() && !plan.children().into_iter().any(one_row),
    }
}

/// Whether `plan` has at most one row, as an aggregate without groups does.
/// Joined with it, a batch stays one batch.
fn one_row(plan: &Arc<dyn ExecutionPlan>) -> bool {
    StatisticsContext::new()
        .compute(plan.as_ref(), &StatisticsArgs::new())
        .is_ok_and(|s| matches!(s.num_rows, Precision::Exact(0 | 1)))
}

/// What a [`YieldExec`] does. Only a browser needs more than the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(any(target_arch = "wasm32", test)), expect(dead_code))]
enum Work {
    /// Give the thread back now and then.
    Yield,
    /// The same, with batches so small that the join above needs about a
    /// [`TURN`] for each, or a [`LONG_TURN`] without keys.
    Slice { keys: bool },
    /// The same, and run a join without keys with batches of up to
    /// [`COMPARED_ROWS`]. The sessions of the GPU have batches of a million.
    Compare,
    /// Run an input of such a join as if it were not in one.
    Around,
    /// Read the partitions one after the other, as one. DataFusion merges those
    /// of a `UNION ALL` with a task for each, and there is no runtime for them.
    InTurn,
    /// Copy small batches together, up to [`GATHERED_ROWS`]. Many can be slices
    /// of the same large arrays, and a sort counts all of the arrays for each
    /// one. That sum does not fit a `usize` of 32 bits, and then the sort fails.
    Gather,
    /// Copy the text of each batch into a buffer of its own. A repartition
    /// starts a block for each batch, twice as large as the last one and up to a
    /// megabyte, however little text there is, and other batches are slices of
    /// large arrays. DataFusion counts all of that for each batch: 700 rows with
    /// names of 18 bytes counted 1.1 MB, more than the share of a sort.
    Compact,
    /// Read all, and return the plan with its metrics as `EXPLAIN ANALYZE` does,
    /// which DataFusion runs in tasks, too.
    Analyze { verbose: bool },
}

/// Rows of a batch that a sort gets, at least if there are more.
const GATHERED_ROWS: usize = 1 << 20;

/// Rows of a batch that a join without keys compares with a row.
const COMPARED_ROWS: usize = 8192;

/// The task that a [`Work::Compare`] is a part of, by whose identity shared
/// subplans recognize one execution.
struct Outside(Arc<TaskContext>);

/// Rows of the first [`Work::Slice`]. Compared with four million others each,
/// they take about 0.3 seconds.
const FIRST_SLICE: usize = 8;

/// The rows of its input, after some [`Work`].
#[derive(Debug)]
pub(super) struct YieldExec {
    input: Arc<dyn ExecutionPlan>,
    work: Work,
    properties: Arc<PlanProperties>,
}

impl YieldExec {
    fn above(input: Arc<dyn ExecutionPlan>, work: Work) -> Arc<dyn ExecutionPlan> {
        let properties = match work {
            Work::InTurn => CoalescePartitionsExec::new(input.clone())
                .properties()
                .clone(),
            Work::Yield
            | Work::Slice { .. }
            | Work::Compare
            | Work::Around
            | Work::Gather
            | Work::Compact => input.properties().clone(),
            Work::Analyze { verbose } => {
                let schema = LogicalPlan::explain_schema();
                let analyze = AnalyzeExec::builder(verbose, false, input.clone(), schema);
                analyze.build().properties().clone()
            }
        };
        Arc::new(Self {
            input,
            work,
            properties,
        })
    }
}

impl DisplayAs for YieldExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.work {
            Work::Yield => f.write_str("YieldExec"),
            work => write!(f, "YieldExec: {work:?}"),
        }
    }
}

impl ExecutionPlan for YieldExec {
    fn name(&self) -> &str {
        "YieldExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match (children.pop(), children.is_empty()) {
            (Some(input), true) => Ok(Self::above(input, self.work)),
            _ => internal_err!("YieldExec needs one child"),
        }
    }
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        let one = self.work != Work::InTurn;
        vec![ChildStats::At(partition.filter(|_| one))]
    }
    fn statistics_from_inputs(
        &self,
        inputs: &[Arc<Statistics>],
        _: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(match self.work {
            Work::Analyze { .. } => Arc::new(Statistics::new_unknown(&self.schema())),
            _ => inputs[0].clone(),
        })
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        match self.work {
            Work::Analyze { .. } => CardinalityEffect::Unknown,
            _ => CardinalityEffect::Equal,
        }
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let stream =
            |batches| Ok(Box::pin(RecordBatchStreamAdapter::new(self.schema(), batches)) as _);
        let yielding = |context, slices| -> Result<SendableRecordBatchStream> {
            Ok(Box::pin(Yielding {
                input: self.input.execute(partition, context)?,
                turn: None,
                slices,
            }))
        };
        match self.work {
            Work::Yield => yielding(context, None),
            Work::Compare => {
                let config = context.session_config().clone();
                let rows = config.batch_size().min(COMPARED_ROWS);
                let config = config.with_batch_size(rows);
                let config = config.with_extension(Arc::new(Outside(context.clone())));
                yielding(task::configured(&context, config), None)
            }
            Work::Around => {
                let outside = context.session_config().get_extension::<Outside>();
                let context = outside.map_or(context, |outside| outside.0.clone());
                self.input.execute(partition, context)
            }
            Work::Slice { keys } => {
                let batch = context.session_config().batch_size();
                let slices = Slices {
                    nested: (!keys).then(|| batch.div_ceil(6)),
                    rows: FIRST_SLICE,
                    last: None,
                    rest: None,
                };
                yielding(context, Some(slices))
            }
            Work::InTurn => stream(in_turn(self.input.clone(), context).boxed()),
            Work::Gather => stream(gather(self.input.execute(partition, context)?).boxed()),
            Work::Compact => {
                let input = self.input.execute(partition, context)?;
                stream(input.map(|batch| compact(batch?)).boxed())
            }
            Work::Analyze { verbose } => {
                let (input, schema) = (self.input.clone(), self.schema());
                let analyzed = analyze(input, context, schema, verbose);
                stream(futures::stream::once(analyzed).boxed())
            }
        }
    }
}

/// See [`Work::InTurn`].
fn in_turn(
    input: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
) -> impl Stream<Item = Result<RecordBatch>> {
    let partitions = 0..input.output_partitioning().partition_count();
    // Each starts when the one before it has ended.
    let streams = futures::stream::iter(partitions)
        .map(move |partition| input.execute(partition, context.clone()));
    streams.try_flatten()
}

/// See [`Work::Analyze`].
async fn analyze(
    plan: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    schema: SchemaRef,
    verbose: bool,
) -> Result<RecordBatch> {
    let start = Instant::now();
    let mut batches = Box::pin(in_turn(plan.clone(), context));
    let mut rows = 0;
    while let Some(batch) = batches.try_next().await? {
        rows += batch.num_rows();
    }
    drop(batches);
    let took = start.elapsed();
    let shown = |plan: DisplayableExecutionPlan| plan.indent(verbose).to_string();
    let plan = plan.as_ref();
    let mut lines = vec![(
        "Plan with Metrics",
        shown(DisplayableExecutionPlan::with_metrics(plan)),
    )];
    if verbose {
        let full = shown(DisplayableExecutionPlan::with_full_metrics(plan));
        lines.push(("Plan with Full Metrics", full));
        lines.push(("Output Rows", rows.to_string()));
        lines.push(("Duration", format!("{took:?}")));
    }
    let (types, plans): (Vec<_>, Vec<_>) = lines.into_iter().unzip();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(types)),
        Arc::new(StringArray::from(plans)),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// See [`Work::Gather`].
fn gather(input: SendableRecordBatchStream) -> impl Stream<Item = Result<RecordBatch>> {
    futures::stream::try_unfold(input, |mut input| async move {
        let (mut batches, mut rows) = (Vec::new(), 0);
        while rows < GATHERED_ROWS {
            let Some(batch) = input.try_next().await? else {
                break;
            };
            rows += batch.num_rows();
            batches.push(batch);
        }
        let batch = match batches.len() {
            0 => return Ok(None),
            1 => batches.remove(0),
            _ => concat_batches(&input.schema(), &batches)?,
        };
        Ok(Some((batch, input)))
    })
}

/// See [`Work::Compact`].
fn compact(batch: RecordBatch) -> Result<RecordBatch> {
    let columns = batch.columns().iter().map(|column| -> ArrayRef {
        match column.data_type() {
            DataType::Utf8View => Arc::new(column.as_string_view().gc()),
            DataType::BinaryView => Arc::new(column.as_binary_view().gc()),
            _ => column.clone(),
        }
    });
    // Views are in at least one column, so the rows need no count.
    Ok(RecordBatch::try_new(batch.schema(), columns.collect())?)
}

struct Yielding {
    input: SendableRecordBatchStream,
    /// Since when the thread is ours.
    turn: Option<Instant>,
    slices: Option<Slices>,
}

/// See [`Work::Slice`].
struct Slices {
    /// For a join without keys, the rows that it compares fast.
    nested: Option<usize>,
    /// Rows for the next slice.
    rows: usize,
    /// When the last one was handed on, and its rows.
    last: Option<(Instant, usize)>,
    /// What is left of a batch.
    rest: Option<RecordBatch>,
}

impl Slices {
    /// Learn from the time that the operator above had for the last slice.
    fn adapt(&mut self) {
        let Some((since, rows)) = self.last.take() else {
            return;
        };
        let took = since.elapsed();
        self.rows = match self.nested {
            Some(fast) => next_nested(fast, self.rows, rows, took),
            None => next_slice(TURN, self.rows, rows, took),
        };
    }
    /// The first rows of `batch`.
    fn cut(&mut self, batch: RecordBatch) -> RecordBatch {
        let mut rows = batch.num_rows().min(self.rows);
        let fast = self.nested.filter(|&fast| self.rows >= fast);
        if fast.is_some_and(|fast| batch.num_rows() - rows < fast) {
            rows = batch.num_rows();
        }
        self.last = (rows > 0).then(|| (Instant::now(), rows));
        if rows == batch.num_rows() {
            return batch;
        }
        self.rest = Some(batch.slice(rows, batch.num_rows() - rows));
        batch.slice(0, rows)
    }
}

/// How many rows to hand on after `rows` of up to `limit` took so long.
fn next_slice(turn: Duration, limit: usize, rows: usize, took: Duration) -> usize {
    if took > turn {
        let fit = rows as u128 * turn.as_nanos() / took.as_nanos();
        return (fit as usize).max(1);
    }
    // The end of a batch says little about more rows.
    match rows >= limit && took < turn / 2 {
        true => limit.saturating_mul(2),
        false => limit,
    }
}

/// The same for a `NestedLoopJoinExec`. It compares a batch with one row of its
/// other input at a time: the fewer rows, the more it costs to start. With a
/// sixth of the usual batch, `fast`, it took 25% longer, with a tenth 49%. With
/// less than that, it copies the rows of each pair instead, and took three
/// times as long. So it gets less only if `fast` rows take too long: then the
/// query takes minutes, and is likely to be stopped.
fn next_nested(fast: usize, limit: usize, rows: usize, took: Duration) -> usize {
    let next = next_slice(LONG_TURN, limit, rows, took);
    let expected = took.mul_f64(fast as f64 / rows as f64);
    let bearable = match rows >= fast {
        // Not back and forth between the two.
        true => expected <= 2 * LONGEST_TURN,
        false => expected / 3 <= LONGEST_TURN,
    };
    match bearable {
        true => next.max(fast),
        false => next.min(fast - 1).max(1),
    }
}

impl RecordBatchStream for Yielding {
    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }
}

impl Stream for Yielding {
    type Item = Result<RecordBatch>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Before the thread is given back: that time is not the operator's.
        if let Some(slices) = &mut self.slices {
            slices.adapt();
        }
        let start = *self.turn.get_or_insert_with(Instant::now);
        if start.elapsed() > TURN {
            self.turn = None;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        let rest = self.slices.as_mut().and_then(|s| s.rest.take());
        let polled = match rest {
            Some(rest) => Poll::Ready(Some(Ok(rest))),
            None => self.input.poll_next_unpin(cx),
        };
        if polled.is_pending() {
            self.turn = None;
        }
        match (&mut self.slices, polled) {
            (Some(slices), Poll::Ready(Some(Ok(batch)))) => {
                Poll::Ready(Some(Ok(slices.cut(batch))))
            }
            (_, polled) => polled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        arrow::{
            array::{Int32Array, StringViewArray},
            datatypes::Int32Type,
            util::pretty::pretty_format_batches,
        },
        datasource::MemTable,
        execution::SessionStateBuilder,
        physical_plan::{collect, displayable, execute_stream},
        prelude::{SessionConfig, SessionContext},
    };
    use futures::{FutureExt, executor::block_on, future::poll_fn};

    /// One table of `batches` batches.
    fn context(batches: usize) -> SessionContext {
        let config = SessionConfig::new().with_target_partitions(1);
        let ctx = SessionContext::new_with_config(config);
        let ids = Arc::new(Int32Array::from_iter_values(0..100));
        let batch = RecordBatch::try_from_iter([("id", ids as _)]).unwrap();
        let table = MemTable::try_new(batch.schema(), vec![vec![batch; batches]]).unwrap();
        ctx.register_table("t", Arc::new(table)).unwrap();
        ctx
    }

    #[tokio::test]
    async fn scans_give_their_thread_back() {
        let ctx = context(4);
        let sql = "SELECT a.id % 3 AS k, count(*) AS n FROM t a JOIN t b ON a.id = b.id \
                   WHERE a.id < 50 GROUP BY k ORDER BY k";
        let plan = ctx.sql(sql).await.unwrap();
        let plan = plan.create_physical_plan().await.unwrap();
        let expected = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let options = ConfigOptions::new();
        let yielding = OneThreadRule.optimize(plan, &options).unwrap();
        let shown = displayable(yielding.as_ref()).indent(true).to_string();
        let lines: Vec<&str> = shown.lines().map(str::trim).collect();
        let scans = lines.iter().enumerate();
        let scans: Vec<usize> = scans
            .filter(|(_, line)| line.starts_with("DataSourceExec"))
            .map(|(at, _)| at)
            .collect();
        assert_eq!(scans.len(), 2, "{shown}");
        assert!(
            scans.iter().all(|&at| lines[at - 1] == "YieldExec"),
            "{shown}"
        );
        let found = collect(yielding, ctx.task_ctx()).await.unwrap();
        let table = |batches: &[RecordBatch]| pretty_format_batches(batches).unwrap().to_string();
        assert_eq!(table(&found), table(&expected));
    }

    /// Device operators above are compiled again, and prove the same.
    #[tokio::test]
    async fn proofs_read_through_it() {
        use super::super::{dictionary::snapshot_arrays, global::row_bound, lineage::column_range};
        let ctx = context(2);
        let plan = ctx.sql("SELECT id FROM t WHERE id % 3 = 0").await.unwrap();
        let plan = plan.create_physical_plan().await.unwrap();
        let yielding = (OneThreadRule.optimize(plan.clone(), &ConfigOptions::new())).unwrap();
        assert!(yielding.children()[0].is::<YieldExec>());
        for plan in [plan, yielding] {
            assert!(column_range(&plan, 0, 0).is_some_and(|r| r.within(0, 99)));
            assert_eq!(row_bound(&plan, 0).unwrap(), 200);
            // What the codes of strings are made from.
            assert_eq!(snapshot_arrays(&plan, 0).unwrap().len(), 2);
        }
    }

    /// Nothing here has a runtime, as in a browser: a task would panic.
    #[test]
    fn partitions_run_in_turn_without_tasks() {
        let ctx = context(3);
        let union = "SELECT id FROM t UNION ALL SELECT -id FROM t";
        for (sql, rows) in [
            (union.to_string(), 600),
            (format!("SELECT count(*), sum(id) FROM ({union})"), 1),
            (format!("SELECT id FROM ({union}) ORDER BY id"), 600),
            (format!("SELECT id FROM ({union}) ORDER BY id LIMIT 7"), 7),
            (format!("SELECT id FROM ({union}) LIMIT 301"), 301),
            (
                format!("SELECT id, count(*) FROM ({union}) GROUP BY id"),
                199,
            ),
        ] {
            let found = block_on(async {
                let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
                let plan = OneThreadRule.optimize(plan, &ConfigOptions::new())?;
                assert_eq!(plan.output_partitioning().partition_count(), 1);
                collect(plan, ctx.task_ctx()).await
            });
            let found: usize = found.unwrap().iter().map(RecordBatch::num_rows).sum();
            assert_eq!(found, rows, "{sql}");
        }
    }

    #[test]
    fn explain_analyze_needs_no_tasks() {
        let state = SessionStateBuilder::new_from_existing(context(3).state());
        let state = state.with_physical_optimizer_rule(Arc::new(OneThreadRule));
        let ctx = SessionContext::new_with_state(state.build());
        for (verbose, lines) in [("", 1), ("VERBOSE ", 4)] {
            let sql = format!(
                "EXPLAIN ANALYZE {verbose}SELECT id FROM t WHERE id >= 0 UNION ALL SELECT id FROM t"
            );
            let found = block_on(async {
                let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
                let schema = plan.schema();
                let plan = without_tasks(plan);
                assert_eq!(plan.schema(), schema);
                collect(plan, ctx.task_ctx()).await
            });
            let found = found.unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].num_rows(), lines);
            let text = pretty_format_batches(&found).unwrap().to_string();
            assert!(text.contains("output_rows=300"), "{text}");
            assert_eq!(text.contains("Duration"), lines == 4, "{text}");
        }
    }

    /// Slices of one array become an array of their own before they are sorted.
    #[test]
    fn sorts_get_few_batches() {
        let ctx = context(1);
        let rows = GATHERED_ROWS + 10_000;
        let ids = Arc::new(Int32Array::from_iter_values(0..rows as i32));
        let batch = RecordBatch::try_from_iter([("id", ids as _)]).unwrap();
        ctx.register_batch("large", batch).unwrap();
        block_on(async {
            let sql = "SELECT id FROM large ORDER BY -id";
            let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await;
            let plan = OneThreadRule.optimize(plan.unwrap(), &ConfigOptions::new());
            let mut node = plan.unwrap();
            let sorted = collect(node.clone(), ctx.task_ctx()).await.unwrap();
            let sorted = concat_batches(&sorted[0].schema(), &sorted).unwrap();
            let first = sorted.column(0).as_primitive::<Int32Type>().value(0);
            assert_eq!((sorted.num_rows(), first as usize), (rows, rows - 1));
            while !node.is::<YieldExec>() {
                node = node.children()[0].clone();
            }
            let input = collect(node, ctx.task_ctx()).await.unwrap();
            let sizes: Vec<_> = input.iter().map(RecordBatch::num_rows).collect();
            assert_eq!(sizes.len(), 2, "{sizes:?}");
        });
    }

    /// The dictionary of a string is of the scan below the join.
    #[cfg(feature = "cpu")]
    #[tokio::test]
    async fn strings_of_a_join_keep_their_dictionary() {
        use super::super::{AdapterOptions, Placement, register};
        use ::datafusion::{arrow::array::StringArray, execution::SessionStateBuilder};
        let executor = crate::Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
        let options = AdapterOptions::with_executor(executor)
            .with_group_aggregate_placement(Placement::Device);
        let builder = SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1));
        let device = SessionContext::new_with_state(register(builder, options).build());
        let host = context(1);
        let ids = Arc::new(Int32Array::from_iter_values(0..100));
        let names = (0..100).map(|i| (i % 7 != 0).then(|| ["a", "b", "c"][i % 3]));
        let names = Arc::new(StringArray::from_iter(names));
        let batch = RecordBatch::try_from_iter([("id", ids as _), ("name", names as _)]).unwrap();
        for ctx in [&device, &host] {
            ctx.register_batch("names", batch.clone()).unwrap();
            ctx.register_batch("more", batch.slice(20, 50)).unwrap();
        }
        for sql in [
            // As a key, and in a predicate.
            "SELECT a.name, count(*) AS n FROM names a JOIN more b ON a.id = b.id \
             GROUP BY a.name ORDER BY a.name",
            "SELECT count(*) AS n FROM names a LEFT JOIN more b ON a.id = b.id \
             WHERE b.name = 'b' OR b.name IS NULL",
        ] {
            let expected = host.sql(sql).await.unwrap().collect().await.unwrap();
            for yields in [0, 2] {
                // Planned again: a rebuilt join shares the build of the first.
                let plan = device.sql(sql).await.unwrap();
                let mut plan = plan.create_physical_plan().await.unwrap();
                if yields > 0 {
                    plan = OneThreadRule.optimize(plan, &ConfigOptions::new()).unwrap();
                }
                let shown = displayable(plan.as_ref()).indent(true).to_string();
                assert!(shown.matches("YieldExec").count() >= yields, "{shown}");
                assert!(shown.contains("Cube"), "{shown}");
                let found = collect(plan, device.task_ctx()).await.unwrap();
                let table = |rows: &[RecordBatch]| pretty_format_batches(rows).unwrap().to_string();
                assert_eq!(table(&found), table(&expected), "{sql}");
            }
        }
    }

    /// Each of these joins compares tens of millions of pairs for one batch,
    /// and most of them make next to no rows of it.
    #[test]
    fn joins_give_their_thread_back() {
        for batch_rows in [8192, 1 << 20] {
            check_turns(batch_rows);
        }
    }

    fn check_turns(batch_rows: usize) {
        let config = SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(batch_rows);
        let ctx = SessionContext::new_with_config(config);
        for (name, rows) in [("small", 8000), ("large", 8192)] {
            let ids = Arc::new(Int32Array::from_iter_values(0..rows));
            let keys = Arc::new(Int32Array::from_iter_values((0..rows).map(|i| i % 2)));
            let batch = RecordBatch::try_from_iter([("id", ids as _), ("k", keys as _)]).unwrap();
            ctx.register_batch(name, batch).unwrap();
        }
        let semi =
            "SELECT count(*) FROM large b WHERE EXISTS (SELECT 1 FROM small a WHERE a.k = b.k";
        for (sql, join) in [
            (
                "SELECT count(*), sum(a.id + b.id) FROM small a JOIN large b ON a.k = b.k".into(),
                "HashJoinExec: mode=CollectLeft, join_type=Inner",
            ),
            (
                "SELECT a.id, b.id FROM small a JOIN large b ON a.k = b.k".into(),
                "HashJoinExec: mode=CollectLeft, join_type=Inner",
            ),
            (
                "SELECT count(*) FROM small a JOIN large b ON a.k = b.k AND a.id + b.id < 9".into(),
                "HashJoinExec: mode=CollectLeft, join_type=Inner",
            ),
            (format!("{semi})"), "join_type=RightSemi"),
            (
                format!("{semi} AND a.id + b.id < 9)"),
                "join_type=RightSemi",
            ),
            (
                "SELECT count(*) FROM small a LEFT JOIN large b ON a.id + b.id < 9".into(),
                "NestedLoopJoinExec: join_type=Left",
            ),
        ] {
            let plan = block_on(async { ctx.sql(&sql).await?.create_physical_plan().await });
            let plan = plan.unwrap();
            let expected = block_on(collect(plan.clone(), ctx.task_ctx())).unwrap();
            let options = ctx.copied_config();
            let plan = OneThreadRule.optimize(plan, options.options()).unwrap();
            let shown = displayable(plan.as_ref()).indent(true).to_string();
            assert!(shown.contains(join), "{shown}");
            let mut stream = plan.execute(0, ctx.task_ctx()).unwrap();
            let (mut found, mut turns) = (Vec::new(), 0);
            block_on(poll_fn(|cx| {
                while let Poll::Ready(next) = stream.poll_next_unpin(cx) {
                    match next {
                        Some(batch) => found.push(batch.unwrap()),
                        None => return Poll::Ready(()),
                    }
                }
                turns += 1;
                Poll::Pending
            }));
            let whole = |rows: &[RecordBatch]| concat_batches(&rows[0].schema(), rows).unwrap();
            assert_eq!(whole(&found), whole(&expected), "{sql}");
            // Without slices, no join that makes few rows had more than 3 turns.
            // The one without keys may take longer ones, and had 2.
            let least = match join.starts_with("Nested") {
                true => 3,
                false => 5,
            };
            assert!(turns >= least, "{turns} turns: {sql}\n{shown}");
        }
    }

    #[test]
    fn slices_take_about_a_turn() {
        let ms = Duration::from_millis;
        for (limit, rows, took, next) in [
            (64, 64, ms(1), 128),
            (64, 64, ms(7), 64),
            // The end of a batch.
            (64, 9, ms(1), 64),
            (4096, 4096, ms(40), 1024),
            (4096, 100, ms(20), 50),
            (3, 3, ms(5000), 1),
            (1, 1, ms(5000), 1),
            (1, 1, ms(0), 2),
            (usize::MAX, usize::MAX, ms(0), usize::MAX),
        ] {
            let found = next_slice(TURN, limit, rows, took);
            assert_eq!(found, next, "{limit} {rows} {took:?}");
        }
        for (limit, rows, took, next) in [
            // Thousands of rows on the other side.
            (8, 8, ms(1), 1366),
            (1366, 1366, ms(40), 2732),
            (2732, 2732, ms(200), 2732),
            (5464, 5464, ms(500), 2732),
            (2732, 2732, ms(900), 1366),
            // The end of a table.
            (2732, 5, ms(1), 2732),
            // A million: 1366 rows would take 4 seconds.
            (8, 8, ms(70), 16),
            (32, 32, ms(300), 26),
            (1366, 1366, ms(4000), 85),
            // Between the two, it stays as it is.
            (1366, 1366, ms(1500), 1366),
        ] {
            let found = next_nested(1366, limit, rows, took);
            assert_eq!(found, next, "{limit} {rows} {took:?}");
        }
    }

    #[tokio::test]
    async fn a_turn_ends_between_batches() {
        let ctx = context(3);
        let scan = ctx.table("t").await.unwrap();
        let input = scan.create_physical_plan().await.unwrap();
        let mut stream = YieldExec::above(input, Work::Yield)
            .execute(0, ctx.task_ctx())
            .unwrap();
        assert!(stream.next().now_or_never().flatten().is_some());
        std::thread::sleep(TURN + Duration::from_millis(1));
        // Once pending, and then the next batch.
        let first = poll_fn(|cx| Poll::Ready(stream.poll_next_unpin(cx).is_pending())).await;
        assert!(first);
        assert!(stream.next().now_or_never().flatten().is_some());
    }

    /// Batches that are slices of one array count all of its text each.
    #[tokio::test]
    async fn sorts_get_batches_that_count_their_own_text() {
        use ::datafusion::common::utils::memory::get_record_batch_memory_size;
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
        let text = (0..64 * 1024).map(|i| format!("a text of some length, {i}"));
        let text: ArrayRef = Arc::new(StringViewArray::from_iter_values(text));
        let ids: ArrayRef = Arc::new(Int32Array::from_iter_values((0..64 * 1024).rev()));
        let all = RecordBatch::try_from_iter([("id", ids), ("s", text)]).unwrap();
        let slices = |half: usize| (0..32).map(move |i| (half * 32 + i) * 1024);
        let slices = |half| slices(half).map(|at| all.slice(at, 1024)).collect();
        let table = MemTable::try_new(all.schema(), vec![slices(0), slices(1)]).unwrap();
        ctx.register_table("t", Arc::new(table)).unwrap();
        let plan = async |sql: &str| {
            let plan = ctx.sql(sql).await.unwrap();
            let plan = plan.create_physical_plan().await.unwrap();
            let compact = CompactRule.optimize(plan.clone(), &ConfigOptions::new());
            (plan, compact.unwrap())
        };
        let count = |plan: &Arc<dyn ExecutionPlan>| {
            let shown = displayable(plan.as_ref()).indent(false).to_string();
            shown.matches("YieldExec: Compact").count()
        };

        let (plain, compact) = plan("SELECT s, id FROM t ORDER BY id").await;
        assert_eq!(count(&compact), 2);
        let expected = collect(plain, ctx.task_ctx()).await.unwrap();
        let found = collect(compact.clone(), ctx.task_ctx()).await.unwrap();
        let one = |batches: &[RecordBatch]| concat_batches(&batches[0].schema(), batches).unwrap();
        assert_eq!(one(&found), one(&expected));

        let below_sort = |mut plan: Arc<dyn ExecutionPlan>| {
            while !plan.is::<SortExec>() {
                plan = plan.children()[0].clone();
            }
            plan.children()[0].clone()
        };
        let below = below_sort(compact);
        assert_eq!(count(&below), 1);
        let mut batches = execute_stream(below, ctx.task_ctx()).unwrap();
        let mut rows = 0;
        while let Some(batch) = batches.try_next().await.unwrap() {
            rows += batch.num_rows();
            let bytes = get_record_batch_memory_size(&batch);
            // The ids are still a slice of 256 KB; the text was one of 2 MB.
            assert!(bytes < 400 << 10, "{bytes} bytes");
        }
        assert_eq!(rows, 64 * 1024);

        // A sort that keeps the first rows copies them, and one without text
        // has nothing to copy.
        let (_, first) = plan("SELECT s, id FROM t ORDER BY id LIMIT 3").await;
        assert_eq!(count(&below_sort(first)), 0);
        assert_eq!(count(&plan("SELECT id FROM t ORDER BY id").await.1), 0);
    }
}
