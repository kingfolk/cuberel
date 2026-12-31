//! GROUP BY with several grouping sets, as CUBE and ROLLUP have them
//! (`docs/experiments/grouping-sets-2026-12-30.md`).
//!
//! DataFusion gives every row to a group of each set: a CUBE of three columns
//! looks for eight groups per row. Any set can also be made of the groups of
//! all the columns together:
//!
//! ```text
//! Final(PartialReduce(Expand(Aggregate(input) GROUP BY a, b, c)))
//! ```
//!
//! The lower aggregate is a plain one, for which there are faster operators.
//! [`ExpandExec`] gives each of its groups to a group of every set. That is
//! worth it when they are few next to the rows.
use super::*;
use ::datafusion::{
    common::{DataFusionError, tree_node::TreeNodeRecursion},
    execution::{SendableRecordBatchStream, TaskContext},
    physical_expr::EquivalenceProperties,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlanProperties, Partitioning, PlanProperties,
        aggregates::evaluate_group_by,
        empty::EmptyExec,
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, RecordOutput},
        stream::RecordBatchStreamAdapter,
    },
};
use futures::{StreamExt, TryStreamExt};
use std::{
    fmt,
    sync::atomic::{AtomicBool, Ordering},
};

/// `plan`, a GROUP BY with grouping sets, over the groups of all their columns.
pub(super) fn rewrite(
    plan: &Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some((last, first)) = phases(plan) else {
        return Ok(None);
    };
    let (group, input) = (first.group_expr(), first.input());
    let schema = input.schema();
    // Whether the query has the groups of all the columns itself.
    let whole = (group.groups().iter()).any(|nulls| !nulls.contains(&true));
    let mut found = vec![];
    for (aggregate, filter) in first.aggr_expr().iter().zip(first.filter_expr()) {
        let Some(early) = early(aggregate, filter.as_ref(), &schema, whole) else {
            return Ok(None);
        };
        found.extend(early);
    }
    let Some(rows) = estimate::rows(input).filter(|&rows| rows >= min_rows as f64) else {
        return Ok(None);
    };
    // Last, as it reads the tables.
    let (mut source, mut keys) = (input, group.input_exprs());
    while let Some(projection) = source.downcast_ref::<ProjectionExec>() {
        let below = |key: &Arc<dyn PhysicalExpr>| through(key, projection.expr());
        keys = keys.iter().map(below).collect::<Result<_>>()?;
        source = projection.input();
    }
    if up_to(source, &keys, (rows / ROWS_PER_KEY).floor()) != Some(true) {
        return Ok(None);
    }
    let grouped = grouped(*last.mode(), group.expr().to_vec(), &found, input)?;

    // Its columns with the types of the partial phase of the sets, which has
    // the number of the set after the keys.
    let (states, have) = (first.schema(), grouped.schema());
    let width = keys.len();
    if states.fields().len() != have.fields().len() + 1 {
        return Ok(None);
    }
    let mut exprs = vec![];
    for (from, field) in have.fields().iter().enumerate() {
        let to = states.field(from + usize::from(from >= width));
        let Some(expr) = state(column(&have, from), field.data_type(), to.data_type())? else {
            return Ok(None);
        };
        exprs.push(ProjectionExpr {
            expr,
            alias: to.name().clone(),
        });
    }
    let input = Arc::new(ProjectionExec::try_new(exprs, grouped)?);
    let columns = (group.expr().iter().enumerate())
        .map(|(at, (_, name))| (column(&input.schema(), at), name.clone()))
        .collect();
    let (nulls, sets) = (group.null_expr().to_vec(), group.groups().to_vec());
    let none = Arc::new(EmptyExec::new(schema));
    let expanded = ExpandExec::new(
        input,
        PhysicalGroupBy::new(columns, nulls, sets, true),
        with_children(plan.children()[0].clone(), vec![none])?,
    );
    let reduced = AggregateExec::try_new(
        AggregateMode::PartialReduce,
        group.as_final(),
        first.aggr_expr().to_vec(),
        vec![None; first.aggr_expr().len()],
        Arc::new(expanded),
        first.input_schema(),
    )?;
    let new = with_children(plan.clone(), vec![Arc::new(reduced)])?;
    Ok((new.schema() == plan.schema()).then_some(new))
}

/// The final and the partial phase of a GROUP BY with more than one set.
fn phases(plan: &Arc<dyn ExecutionPlan>) -> Option<(&AggregateExec, &AggregateExec)> {
    let last = plan.downcast_ref::<AggregateExec>()?;
    let first = last.input().downcast_ref::<AggregateExec>()?;
    let group = first.group_expr();
    (matches!(
        last.mode(),
        AggregateMode::Final | AggregateMode::FinalPartitioned
    ) && *first.mode() == AggregateMode::Partial
        && group.has_grouping_set()
        && group.groups().len() > 1
        && !group.expr().is_empty()
        && [last, first].iter().all(|a| a.limit_options().is_none()))
    .then_some((last, first))
}

/// Every row of its input once for each of some grouping sets: the columns of
/// the set and NULL for the others, the number of the set, and what follows the
/// keys as it is. A set without columns has a group even of no rows, whose
/// states come from `none`.
#[derive(Debug)]
struct ExpandExec {
    input: Arc<dyn ExecutionPlan>,
    /// Over the first columns of the input.
    sets: PhysicalGroupBy,
    /// The partial phase of the sets over no rows.
    none: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl ExpandExec {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        sets: PhysicalGroupBy,
        none: Arc<dyn ExecutionPlan>,
    ) -> Self {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(none.schema()),
            Partitioning::UnknownPartitioning(input.output_partitioning().partition_count()),
            input.pipeline_behavior(),
            input.boundedness(),
        );
        Self {
            input,
            sets,
            none,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for ExpandExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ExpandExec: sets={}", self.sets.groups().len())
    }
}

impl ExecutionPlan for ExpandExec {
    fn name(&self) -> &'static str {
        "ExpandExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for (expr, _) in self.sets.expr() {
            if f(expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input = children.remove(0);
        Ok(Arc::new(Self::new(
            input,
            self.sets.clone(),
            self.none.clone(),
        )))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let (sets, none, schema) = (self.sets.clone(), self.none.clone(), self.schema());
        let input = self.input.execute(partition, context.clone())?;
        let seen = Arc::new(AtomicBool::new(false));
        let any = seen.clone();
        let batches = input.map(move |batch| {
            let batch = batch?;
            let _timer = metrics.elapsed_compute().timer();
            any.fetch_or(batch.num_rows() > 0, Ordering::Relaxed);
            let states = &batch.columns()[sets.expr().len()..];
            let expanded = (evaluate_group_by(&sets, &batch)?.into_iter())
                .map(|mut columns| {
                    columns.extend_from_slice(states);
                    Ok(RecordBatch::try_new(schema.clone(), columns)?.record_output(&metrics))
                })
                .collect::<Vec<Result<_>>>();
            Ok::<_, DataFusionError>(futures::stream::iter(expanded))
        });
        let last = futures::stream::once(async move {
            match seen.load(Ordering::Relaxed) {
                true => Ok(futures::stream::empty().boxed()),
                false => Ok::<_, DataFusionError>(none.execute(0, context)?.boxed()),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            batches.try_flatten().chain(last.try_flatten()),
        )))
    }
}
