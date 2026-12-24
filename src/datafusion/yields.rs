//! Lets a query be stopped while it joins without keys.
//!
//! A task ends, and a timer fires, only where the query gives its thread back.
//! DataFusion does so when a scan has handed on enough batches, but a nested
//! loop or cross join makes many batches out of one: under an aggregate, such
//! a join kept every thread for seconds. [`YieldExec`] above it returns the
//! thread after [`TURN`].
//!
//! In a browser there is only one thread, and nothing counts the batches of a
//! scan: there, [`ScanYieldRule`] does the same above the scans.
use ::datafusion::{
    common::{
        Result, Statistics,
        config::ConfigOptions,
        internal_err,
        stats::Precision,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, TaskContext},
    physical_expr::PhysicalExpr,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, RecordBatchStream,
        execution_plan::CardinalityEffect,
        joins::{CrossJoinExec, NestedLoopJoinExec},
        statistics::{ChildStats, StatisticsArgs, StatisticsContext},
    },
};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use cubecl::benchmark::Instant;
use futures::{Stream, StreamExt};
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
                true => Transformed::yes(Arc::new(YieldExec { input: plan }) as _),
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

/// Puts a [`YieldExec`] above every scan that an operator of the CPU reads.
/// Those of the GPU wait for each request, and look at their scan.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug)]
pub(super) struct ScanYieldRule;

#[cfg(any(target_arch = "wasm32", test))]
impl PhysicalOptimizerRule for ScanYieldRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use ::datafusion::physical_plan::execution_plan::replace_children_if_necessary;
        plan.transform_up(|plan| {
            let scans = |p: &Arc<dyn ExecutionPlan>| p.children().is_empty();
            let children = plan.children();
            if plan.name().starts_with("Cube") || !children.iter().any(|c| scans(c)) {
                return Ok(Transformed::no(plan));
            }
            let children = children
                .into_iter()
                .cloned()
                .map(|input| match scans(&input) {
                    true => Arc::new(YieldExec { input }) as _,
                    false => input,
                });
            let children = children.collect();
            replace_children_if_necessary(plan, children).map(Transformed::yes)
        })
        .data()
    }

    fn name(&self) -> &str {
        "cuberel_yield_scans"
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

/// Its input, which gives its thread back now and then.
#[derive(Debug)]
pub(super) struct YieldExec {
    input: Arc<dyn ExecutionPlan>,
}

impl DisplayAs for YieldExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("YieldExec")
    }
}

impl ExecutionPlan for YieldExec {
    fn name(&self) -> &str {
        "YieldExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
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
            (Some(input), true) => Ok(Arc::new(Self { input })),
            _ => internal_err!("YieldExec needs one child"),
        }
    }
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }
    fn statistics_from_inputs(
        &self,
        inputs: &[Arc<Statistics>],
        _: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(inputs[0].clone())
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        Ok(Box::pin(Yielding {
            input: self.input.execute(partition, context)?,
            turn: None,
        }))
    }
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
        arrow::{array::Int32Array, util::pretty::pretty_format_batches},
        datasource::MemTable,
        physical_plan::{collect, displayable},
        prelude::{SessionConfig, SessionContext},
    };
    use futures::{FutureExt, future::poll_fn};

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
        let yielding = ScanYieldRule.optimize(plan, &options).unwrap();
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
        use super::super::{global::row_bound, lineage::column_range};
        let ctx = context(2);
        let plan = ctx.sql("SELECT id FROM t WHERE id % 3 = 0").await.unwrap();
        let plan = plan.create_physical_plan().await.unwrap();
        let yielding = (ScanYieldRule.optimize(plan.clone(), &ConfigOptions::new())).unwrap();
        assert!(yielding.children()[0].is::<YieldExec>());
        for plan in [plan, yielding] {
            assert!(column_range(&plan, 0, 0).is_some_and(|r| r.within(0, 99)));
            assert_eq!(row_bound(&plan, 0).unwrap(), 200);
        }
    }

    #[tokio::test]
    async fn a_turn_ends_between_batches() {
        let ctx = context(3);
        let scan = ctx.table("t").await.unwrap();
        let input = scan.create_physical_plan().await.unwrap();
        let mut stream = Arc::new(YieldExec { input })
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
