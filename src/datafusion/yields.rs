//! Lets a query be stopped while it joins without keys.
//!
//! A task ends, and a timer fires, only where the query gives its thread back.
//! DataFusion does so when a scan has handed on enough batches, but a nested
//! loop or cross join makes many batches out of one: under an aggregate, such
//! a join kept every thread for seconds. [`YieldExec`] above it returns the
//! thread after [`TURN`].
//!
//! In a browser there is only one thread, and nothing counts the batches of a
//! scan: there, [`OneThreadRule`] does the same above the scans. It also takes
//! the place of what DataFusion does with tasks and 64-bit sizes, see [`Work`].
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
        execution_plan::CardinalityEffect,
        joins::{CrossJoinExec, NestedLoopJoinExec},
        statistics::{ChildStats, StatisticsArgs, StatisticsContext},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{ArrayRef, RecordBatch, StringArray};
use arrow_schema::SchemaRef;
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
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use ::datafusion::physical_plan::{
            execution_plan::replace_children_if_necessary, sorts::sort::SortExec,
        };
        let parts = |p: &Arc<dyn ExecutionPlan>| p.output_partitioning().partition_count();
        let plan = plan.transform_up(|plan| {
            // Operators of the GPU wait for each request, and look at their scan.
            let on_gpu = plan.name().starts_with("Cube");
            let merges = plan.is::<CoalescePartitionsExec>();
            let sorts = plan.downcast_ref::<SortExec>();
            let sorts = sorts.is_some_and(|sort| sort.fetch().is_none());
            let mut changed = false;
            let children = plan.children().into_iter().cloned().map(|mut input| {
                let works = [
                    (input.children().is_empty() && !on_gpu, Work::Yield),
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
            replace_children_if_necessary(plan, children).map(Transformed::yes)
        });
        let plan = plan.data()?;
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
    /// Read the partitions one after the other, as one. DataFusion merges those
    /// of a `UNION ALL` with a task for each, and there is no runtime for them.
    InTurn,
    /// Copy small batches together, up to [`GATHERED_ROWS`]. Many can be slices
    /// of the same large arrays, and a sort counts all of the arrays for each
    /// one. That sum does not fit a `usize` of 32 bits, and then the sort fails.
    Gather,
    /// Read all, and return the plan with its metrics as `EXPLAIN ANALYZE` does,
    /// which DataFusion runs in tasks, too.
    Analyze { verbose: bool },
}

/// Rows of a batch that a sort gets, at least if there are more.
const GATHERED_ROWS: usize = 1 << 20;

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
            Work::Yield | Work::Gather => input.properties().clone(),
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
        match self.work {
            Work::Yield => Ok(Box::pin(Yielding {
                input: self.input.execute(partition, context)?,
                turn: None,
            })),
            Work::InTurn => stream(in_turn(self.input.clone(), context).boxed()),
            Work::Gather => stream(gather(self.input.execute(partition, context)?).boxed()),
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

struct Yielding {
    input: SendableRecordBatchStream,
    /// Since when the thread is ours.
    turn: Option<Instant>,
}

impl RecordBatchStream for Yielding {
    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }
}

impl Stream for Yielding {
    type Item = Result<RecordBatch>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let start = *self.turn.get_or_insert_with(Instant::now);
        if start.elapsed() > TURN {
            self.turn = None;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        let polled = self.input.poll_next_unpin(cx);
        if polled.is_pending() {
            self.turn = None;
        }
        polled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::datafusion::{
        arrow::{
            array::{AsArray, Int32Array},
            datatypes::Int32Type,
            util::pretty::pretty_format_batches,
        },
        datasource::MemTable,
        execution::SessionStateBuilder,
        physical_plan::{collect, displayable},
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
}
