//! The first row of every group, as `DISTINCT ON` wants it.
//!
//! DataFusion plans `SELECT DISTINCT ON (k) a, b … ORDER BY k, t` as
//! `first_value(a ORDER BY k, t), first_value(b ORDER BY k, t) … GROUP BY k`.
//! Each of these functions keeps the best sort key of every group for itself
//! and compares all rows with it, once per input partition and once more for
//! the partial results.
//!
//! With many groups it is faster to sort the rows by the group and then by the
//! order, which [`super::sort`] does well. [`FirstRowsExec`] then takes all
//! columns from the row where a group starts. `last_value` is the first one in
//! the other direction.
use super::{
    early_groups::up_to,
    estimate, lineage,
    radix::{compact, partial},
    window::Starts,
};
use ::datafusion::{
    arrow::compute::take_record_batch,
    common::{
        Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, TaskContext},
    functions_aggregate::first_last::{FirstValue, LastValue},
    physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr, aggregate::AggregateFunctionExpr,
    },
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        PlanProperties,
        aggregates::{AggregateExec, AggregateMode},
        metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::sort::SortExec,
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{RecordBatch, UInt32Array};
use futures::StreamExt;
use std::{fmt, sync::Arc};

/// DataFusion's aggregate is faster with fewer groups than one for this many
/// rows and values: on an M1, for 2 values up to about 12 thousand groups of
/// 1.5 million rows and 35 thousand of 6 million, and for 5 values up to 4
/// thousand of 1.5 million.
const ROWS_PER_GROUP: f64 = 96.0;

/// See the module documentation.
#[derive(Debug)]
pub(crate) struct FirstRowsExec {
    /// The aggregate it replaced, for what can be told of its rows.
    source: Arc<dyn ExecutionPlan>,
    /// Rows of a group come one after the other, and its first one first.
    input: Arc<dyn ExecutionPlan>,
    groups: Vec<Arc<dyn PhysicalExpr>>,
    /// What to take from the first rows.
    values: Vec<Arc<dyn PhysicalExpr>>,
    metrics: ExecutionPlanMetricsSet,
}

impl FirstRowsExec {
    /// `plan` by a sort, if it is a supported aggregate.
    fn try_new(plan: &Arc<dyn ExecutionPlan>, min_rows: u64) -> Option<Self> {
        let last = plan.downcast_ref::<AggregateExec>()?;
        if *last.mode() != AggregateMode::FinalPartitioned {
            return None;
        }
        let first = partial(last)?;
        let group = first.group_expr();
        let order = order(first.aggr_expr().first()?)?;
        let supported = !group.expr().is_empty()
            && group.null_expr().is_empty()
            && group.groups().len() == 1
            && [last, first].iter().all(|a| {
                a.limit_options().is_none() && a.dynamic_expressions_produced().is_empty()
            })
            && first.aggr_expr() == last.aggr_expr()
            && first.filter_expr().iter().all(Option::is_none)
            && (first.aggr_expr().iter()).all(|a| self::order(a).as_ref() == Some(&order))
            && (group.expr().iter()).all(|(key, _)| {
                let key = key.data_type(&first.input().schema());
                // Zeros of both signs are one group, but not equal in a sort.
                key.is_ok_and(|key| super::sort::has_order(&key) && !key.is_floating())
            });
        if !supported {
            return None;
        }
        let input = first.input();
        let groups: Vec<_> = group.expr().iter().map(|(key, _)| key.clone()).collect();
        let rows = estimate::rows(input).filter(|&rows| rows >= min_rows as f64)?;
        let few = rows / ROWS_PER_GROUP / first.aggr_expr().len() as f64;
        // Without an estimate DataFusion's is the safe choice: its time grows
        // with the groups, that of a sort is spent in any case.
        if computed(input, groups.clone())
            .is_none_or(|(table, keys)| up_to(&table, &keys, few) != Some(false))
        {
            return None;
        }
        let partitions = plan.output_partitioning().partition_count();
        let partitioning = Partitioning::Hash(groups.clone(), partitions);
        let own = groups.iter().map(|key| PhysicalSortExpr {
            expr: key.clone(),
            options: Default::default(),
        });
        let by = LexOrdering::new(own.chain(order))?;
        let input = RepartitionExec::try_new(input.clone(), partitioning).ok()?;
        let input = SortExec::new(by, Arc::new(input)).with_preserve_partitioning(true);
        let values = first.aggr_expr().iter().flat_map(|a| a.expressions());
        Some(Self {
            input: Arc::new(input),
            values: groups.iter().cloned().chain(values).collect(),
            groups,
            source: plan.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    pub(crate) fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.source.clone()
    }

    /// The rows, in the order of the groups and then of the function. Only the
    /// first ones of groups are needed.
    pub(super) fn sorted(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// How many expressions a group has.
    pub(super) fn groups(&self) -> usize {
        self.groups.len()
    }
}

/// `keys` of `input` as expressions of what is below its projections.
fn computed(
    input: &Arc<dyn ExecutionPlan>,
    mut keys: Vec<Arc<dyn PhysicalExpr>>,
) -> Option<(Arc<dyn ExecutionPlan>, Vec<Arc<dyn PhysicalExpr>>)> {
    let mut plan = input;
    loop {
        if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
            let below = projection.projection_expr();
            let inlined = keys.iter().map(|key| below.unproject_expr(key));
            keys = inlined.collect::<Result<_>>().ok()?;
        } else if !lineage::passthrough(plan) {
            return Some((plan.clone(), keys));
        }
        plan = plan.children()[0];
    }
}

/// The order in which `function` takes the value of the first row, NULL or not.
fn order(function: &AggregateFunctionExpr) -> Option<Vec<PhysicalSortExpr>> {
    let order = function.order_bys();
    let kind = function.fun().inner();
    if function.is_distinct()
        || function.ignore_nulls()
        || order.is_empty()
        || function.expressions().len() != 1
    {
        return None;
    }
    if kind.is::<FirstValue>() {
        Some(order.to_vec())
    } else if kind.is::<LastValue>() {
        Some(order.iter().map(PhysicalSortExpr::reverse).collect())
    } else {
        None
    }
}

impl DisplayAs for FirstRowsExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let groups: Vec<_> = self.groups.iter().map(ToString::to_string).collect();
        write!(f, "FirstRowsExec: gby=[{}]", groups.join(", "))
    }
}

impl ExecutionPlan for FirstRowsExec {
    fn name(&self) -> &'static str {
        "FirstRowsExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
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
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for expr in &self.values {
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
        Ok(Arc::new(Self {
            input: children.remove(0),
            groups: self.groups.clone(),
            values: self.values.clone(),
            source: self.source.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let mut starts = Starts::new(self.groups.clone(), vec![]);
        let (values, schema) = (self.values.clone(), self.schema());
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let first = move |batch: Result<RecordBatch>| {
            let batch = batch?;
            if batch.num_rows() == 0 {
                return Ok(RecordBatch::new_empty(schema.clone()));
            }
            let _timer = metrics.elapsed_compute().timer();
            let rows = starts.partitions(&batch)?;
            let batch = if rows.len() == batch.num_rows() {
                batch
            } else {
                let rows = rows.into_iter().map(|row| row as u32);
                take_record_batch(&batch, &UInt32Array::from_iter_values(rows))?
            };
            let rows = batch.num_rows();
            let columns = values
                .iter()
                .map(|value| value.evaluate(&batch)?.into_array(rows));
            let columns = columns.collect::<Result<_>>()?;
            metrics.record_output(rows);
            // Most of the strings belong to other rows.
            compact(RecordBatch::try_new(schema.clone(), columns)?)
        };
        // A batch may have no first row.
        let some = |batch: &Result<RecordBatch>| {
            let some = batch.as_ref().map_or(true, |batch| batch.num_rows() > 0);
            futures::future::ready(some)
        };
        let some = input.map(first).filter(some);
        Ok(Box::pin(RecordBatchStreamAdapter::new(self.schema(), some)))
    }
}

/// Replace every aggregate that only wants first rows, if sorting is faster.
pub(super) fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    min_rows: u64,
) -> Result<Arc<dyn ExecutionPlan>> {
    let replaced = plan.transform_down(|plan| {
        Ok(match FirstRowsExec::try_new(&plan, min_rows) {
            Some(exec) => Transformed::yes(Arc::new(exec) as Arc<dyn ExecutionPlan>),
            None => Transformed::no(plan),
        })
    })?;
    Ok(replaced.data)
}
