//! G25: aggregates over memory snapshots clustered by their group key.
//!
//! A GROUP BY on one integer column of a memory snapshot whose partitions
//! each hold that column non-NULL and non-decreasing can stream: every group
//! ends where the key changes, so DataFusion keeps only the open group instead
//! of a hash table over all of them. Two rewrites use a proof scanned from
//! the snapshot (cached by array identity):
//!
//! - **sorted**: the scan of such a snapshot declares the order, and a
//!   partial or single aggregate directly over it runs in sorted mode;
//! - **collapsed**: when the partitions' key ranges are also disjoint, every
//!   group lives in one partition, so `Final(Repartition(Partial(scan)))`
//!   becomes one [`ClusteredAggregateExec`]: a `SinglePartitioned`
//!   aggregate per scan partition, without the repartition or the final
//!   hash table. Its output keeps the scan's partitioning instead of a hash
//!   partitioning on the key, so it is applied only below a
//!   `CoalescePartitionsExec` (through filters and projections). The wrapper
//!   states that partitioning: DataFusion's own `SinglePartitioned` would
//!   require a hash partitioned input, which a range partitioned snapshot
//!   does not claim.
//!
//! TPC-H Q18 groups 6M lineitem rows into 1.5M orders: generated lineitem
//! partitions are contiguous order key ranges. Unclustered data keeps its
//! plan.
use ::datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning,
        PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
        aggregates::{AggregateExec, AggregateMode},
        coalesce_partitions::CoalescePartitionsExec,
        filter::FilterExec,
        metrics::MetricsSet,
        projection::ProjectionExec,
        repartition::RepartitionExec,
    },
};
use arrow_array::{
    Array,
    cast::AsArray,
    types::{Date32Type, Int32Type, Int64Type},
};
use arrow_schema::{DataType, SortOptions};
use std::{
    fmt,
    sync::{Arc, Mutex, Weak},
};

/// How a snapshot column is laid out across its partitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Clustering {
    /// Non-NULL and non-decreasing within every partition.
    sorted: bool,
    /// Sorted, and no two partitions' key ranges overlap.
    disjoint: bool,
}

/// Scans already done, keyed by the scanned arrays' identities. `Weak`
/// handles keep each allocation's address from being reused while the entry
/// lives, without keeping the data alive.
struct Entry {
    partition_lengths: Vec<usize>,
    arrays: Vec<Weak<dyn Array>>,
    clustering: Clustering,
}
static CACHE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
const CACHE_ENTRIES: usize = 64;

fn cached(partition_lengths: &[usize], arrays: &[Arc<dyn Array>]) -> Option<Clustering> {
    let mut cache = CACHE.lock().unwrap();
    cache.retain(|e| e.arrays.iter().all(|w| w.strong_count() > 0));
    cache
        .iter()
        .find(|e| {
            e.partition_lengths == partition_lengths
                && e.arrays.len() == arrays.len()
                && e.arrays
                    .iter()
                    .zip(arrays)
                    .all(|(w, a)| std::ptr::addr_eq(w.as_ptr(), Arc::as_ptr(a)))
        })
        .map(|e| e.clustering)
}

/// The values of a non-NULL integer array widened to `i64`.
fn values(array: &dyn Array) -> Option<Box<dyn Iterator<Item = i64> + '_>> {
    if array.null_count() > 0 {
        return None;
    }
    Some(match array.data_type() {
        DataType::Int32 => Box::new(
            array
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .map(|&v| i64::from(v)),
        ),
        DataType::Int64 => Box::new(array.as_primitive::<Int64Type>().values().iter().copied()),
        DataType::Date32 => Box::new(
            array
                .as_primitive::<Date32Type>()
                .values()
                .iter()
                .map(|&v| i64::from(v)),
        ),
        _ => return None,
    })
}

/// The clustering of source column `column` of `memory`.
fn clustering(memory: &MemorySourceConfig, column: usize) -> Option<Clustering> {
    let partitions: Vec<Vec<Arc<dyn Array>>> = memory
        .partitions()
        .iter()
        .map(|p| {
            p.iter()
                .map(|b| b.columns().get(column).cloned())
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<_>>()?;
    let arrays: Vec<Arc<dyn Array>> = partitions.iter().flatten().cloned().collect();
    // Moving a batch to the next partition can split a group even if the
    // flattened sequence of arrays is unchanged.
    let lengths: Vec<_> = partitions.iter().map(Vec::len).collect();
    if let Some(c) = cached(&lengths, &arrays) {
        return Some(c);
    }
    let mut ranges = vec![];
    let mut sorted = true;
    'partitions: for partition in &partitions {
        let mut range: Option<(i64, i64)> = None;
        for array in partition {
            let Some(values) = values(array.as_ref()) else {
                sorted = false;
                break 'partitions;
            };
            for v in values {
                range = match range {
                    Some((_, last)) if v < last => {
                        sorted = false;
                        break 'partitions;
                    }
                    Some((first, _)) => Some((first, v)),
                    None => Some((v, v)),
                };
            }
        }
        ranges.extend(range);
    }
    ranges.sort_unstable();
    let disjoint = sorted && ranges.windows(2).all(|w| w[0].1 < w[1].0);
    let clustering = Clustering { sorted, disjoint };
    let mut cache = CACHE.lock().unwrap();
    if cache.len() >= CACHE_ENTRIES {
        cache.remove(0);
    }
    cache.push(Entry {
        partition_lengths: lengths,
        arrays: arrays.iter().map(Arc::downgrade).collect(),
        clustering,
    });
    Some(clustering)
}

/// A memory scan and the source column of output column `column`.
fn scan(plan: &Arc<dyn ExecutionPlan>, column: usize) -> Option<(&MemorySourceConfig, usize)> {
    let memory = plan
        .downcast_ref::<DataSourceExec>()?
        .data_source()
        .downcast_ref::<MemorySourceConfig>()?;
    let source = match memory.projection() {
        Some(p) => *p.get(column)?,
        None => column,
    };
    Some((memory, source))
}

/// The single plain group column of an aggregate without grouping sets,
/// limit or dynamic filter.
fn group_column(aggregate: &AggregateExec) -> Option<usize> {
    let group = aggregate.group_expr();
    if group.expr().len() != 1
        || !group.null_expr().is_empty()
        || group.groups().len() > 1
        || aggregate.limit_options().is_some()
        || !aggregate.dynamic_expressions_produced().is_empty()
    {
        return None;
    }
    Some(group.expr()[0].0.downcast_ref::<Column>()?.index())
}

/// The scan declaring ascending order on output column `column`, when every
/// partition holds it sorted; with whether the partitions are disjoint.
fn sorted_scan(
    plan: &Arc<dyn ExecutionPlan>,
    column: usize,
) -> Result<Option<(Arc<dyn ExecutionPlan>, bool)>> {
    let Some((memory, source)) = scan(plan, column) else {
        return Ok(None);
    };
    let Some(c) = clustering(memory, source) else {
        return Ok(None);
    };
    if !c.sorted {
        return Ok(None);
    }
    let field = memory.original_schema().field(source).clone();
    let ordering = LexOrdering::new([PhysicalSortExpr::new(
        Arc::new(Column::new(field.name(), source)),
        SortOptions::new(false, false),
    )]);
    let Some(ordering) = ordering else {
        return Ok(None);
    };
    let declared = memory.clone().try_with_sort_information(vec![ordering])?;
    Ok(Some((
        DataSourceExec::from_data_source(declared),
        c.disjoint,
    )))
}

fn rebuild(
    plan: &Arc<dyn ExecutionPlan>,
    child: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.clone().replace_children(
        vec![child],
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
}

/// `Final(Repartition(Partial(scan)))` as one streaming aggregate, when the
/// scan's partitions are sorted and disjoint on the group key.
fn collapse(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if plan.is::<FilterExec>() || plan.is::<ProjectionExec>() {
        let Some(child) = collapse(plan.children()[0])? else {
            return Ok(None);
        };
        let rebuilt = rebuild(plan, child)?;
        return Ok((rebuilt.schema() == plan.schema()).then_some(rebuilt));
    }
    let Some(last) = plan.downcast_ref::<AggregateExec>() else {
        return Ok(None);
    };
    if !matches!(
        last.mode(),
        AggregateMode::Final | AggregateMode::FinalPartitioned
    ) || group_column(last).is_none()
    {
        return Ok(None);
    }
    let mut input = last.input();
    if let Some(r) = input.downcast_ref::<RepartitionExec>() {
        if !matches!(r.partitioning(), Partitioning::Hash(..)) || r.preserve_order() {
            return Ok(None);
        }
        input = r.input();
    } else if let Some(c) = input.downcast_ref::<CoalescePartitionsExec>() {
        input = c.input();
    }
    let Some(partial) = input.downcast_ref::<AggregateExec>() else {
        return Ok(None);
    };
    if *partial.mode() != AggregateMode::Partial {
        return Ok(None);
    }
    let Some(column) = group_column(partial) else {
        return Ok(None);
    };
    let Some((scan, disjoint)) = sorted_scan(partial.input(), column)? else {
        return Ok(None);
    };
    if !disjoint {
        return Ok(None);
    }
    let single: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
        AggregateMode::SinglePartitioned,
        partial.group_expr().clone(),
        partial.aggr_expr().to_vec(),
        partial.filter_expr().to_vec(),
        scan.clone(),
        scan.schema(),
    )?);
    if single.schema() != plan.schema() {
        return Ok(None);
    }
    Ok(Some(Arc::new(ClusteredAggregateExec { inner: single })))
}

/// A `SinglePartitioned` [`AggregateExec`] over a memory scan whose
/// partitions are sorted and disjoint on the group key: every group is
/// complete in its partition. Requires nothing of its input's distribution
/// and reports the scan's (unknown) partitioning.
#[derive(Debug)]
pub(crate) struct ClusteredAggregateExec {
    inner: Arc<dyn ExecutionPlan>,
}

impl ClusteredAggregateExec {
    /// The aggregate it runs, over the same input.
    pub(crate) fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.inner.clone()
    }
}

impl DisplayAs for ClusteredAggregateExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ClusteredAggregateExec: ")?;
        self.inner.fmt_as(t, f)
    }
}

impl ExecutionPlan for ClusteredAggregateExec {
    fn name(&self) -> &'static str {
        "ClusteredAggregateExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        // A SinglePartitioned aggregate keeps its input's partitioning.
        self.inner.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.inner.children()
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.inner.apply_expressions(f)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let inner = self.inner.clone().replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        Ok(Arc::new(Self { inner }))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        self.inner.metrics()
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.inner.execute(partition, context)
    }
}

fn visit(plan: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>()
        && coalesce.fetch().is_none()
        && let Some(child) = collapse(coalesce.input())?
    {
        return Ok(Transformed::yes(rebuild(&plan, child)?));
    }
    let Some(aggregate) = plan.downcast_ref::<AggregateExec>() else {
        return Ok(Transformed::no(plan));
    };
    if !matches!(
        aggregate.mode(),
        AggregateMode::Partial | AggregateMode::Single | AggregateMode::SinglePartitioned
    ) {
        return Ok(Transformed::no(plan));
    }
    let Some(column) = group_column(aggregate) else {
        return Ok(Transformed::no(plan));
    };
    let Some((scan, _)) = sorted_scan(aggregate.input(), column)? else {
        return Ok(Transformed::no(plan));
    };
    let rebuilt = rebuild(&plan, scan)?;
    if rebuilt.schema() != plan.schema() {
        return Ok(Transformed::no(plan));
    }
    Ok(Transformed::yes(rebuilt))
}

/// Stream every eligible CPU aggregate over a clustered memory snapshot.
pub(super) fn rewrite(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    // Top-down, so a collapse sees the original two-phase aggregate.
    Ok(plan.transform_down(visit)?.data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{Field, Schema};

    fn memory(parts: &[&[&[Option<i64>]]]) -> MemorySourceConfig {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let partitions = parts
            .iter()
            .map(|p| {
                p.iter()
                    .map(|b| {
                        RecordBatch::try_new(
                            schema.clone(),
                            vec![Arc::new(Int64Array::from(b.to_vec()))],
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect::<Vec<Vec<RecordBatch>>>();
        MemorySourceConfig::try_new(&partitions, schema, None).unwrap()
    }

    #[test]
    fn clustering_of_partitions() {
        let c = |parts: &[&[&[Option<i64>]]]| clustering(&memory(parts), 0).unwrap();
        let yes = Clustering {
            sorted: true,
            disjoint: true,
        };
        let overlapping = Clustering {
            sorted: true,
            disjoint: false,
        };
        let no = Clustering {
            sorted: false,
            disjoint: false,
        };
        // Sorted across batches, equal keys repeat, an empty partition.
        assert_eq!(
            c(&[
                &[&[Some(1), Some(1)], &[Some(2)]],
                &[],
                &[&[Some(3), Some(9)]]
            ]),
            yes
        );
        // Partitions given out of key order are still disjoint.
        assert_eq!(c(&[&[&[Some(5), Some(6)]], &[&[Some(1), Some(4)]]]), yes);
        // A key shared by two partitions, and interleaved ranges.
        assert_eq!(
            c(&[&[&[Some(1), Some(2)]], &[&[Some(2), Some(3)]]]),
            overlapping
        );
        assert_eq!(
            c(&[&[&[Some(1), Some(5)]], &[&[Some(2), Some(3)]]]),
            overlapping
        );
        // Decreasing inside a partition or across its batches, and NULL.
        assert_eq!(c(&[&[&[Some(2), Some(1)]]]), no);
        assert_eq!(c(&[&[&[Some(2)], &[Some(1)]]]), no);
        assert_eq!(c(&[&[&[Some(1), None]]]), no);
    }
}
