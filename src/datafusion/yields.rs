//! Lets a query be stopped while it joins without keys.
//!
//! A task ends, and a timer fires, only where the query gives its thread back.
//! DataFusion does so when a scan has handed on enough batches, but a nested
//! loop or cross join makes many batches out of one: under an aggregate, such
//! a join kept every thread for seconds. [`YieldExec`] above it returns the
//! thread after [`TURN`].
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

/// How long a join may keep its thread.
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

/// Whether `plan` has at most one row, as an aggregate without groups does.
/// Joined with it, a batch stays one batch.
fn one_row(plan: &Arc<dyn ExecutionPlan>) -> bool {
    StatisticsContext::new()
        .compute(plan.as_ref(), &StatisticsArgs::new())
        .is_ok_and(|s| matches!(s.num_rows, Precision::Exact(0 | 1)))
}

/// Its input, which gives its thread back now and then.
#[derive(Debug)]
struct YieldExec {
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
