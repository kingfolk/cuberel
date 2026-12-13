//! Execution-local reuse of a filtered snapshot feeding both sides of a
//! semi/anti join. A chain already collects both leaves. A streaming join
//! may retain the first leaf until its probe runs, so bound that extra work.
use super::{CubeHashJoinExec, chain};
use crate::datafusion::{CubeExec, observation::Observation};
use ::datafusion::{
    common::{JoinType, Result},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::expressions::{BinaryExpr, Column, Literal},
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties, SendableRecordBatchStream,
        coalesce_partitions::CoalescePartitionsExec, stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::RecordBatch;
use arrow_schema::DataType;
use futures::TryStreamExt;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Only direct snapshot filters comparing integral columns or constants and
/// passing fixed-width columns through. No dictionary or computed output.
fn snapshot(exec: &CubeExec) -> Option<&MemorySourceConfig> {
    let roots = &exec.fragment.roots;
    if exec.fragment_filters() != 1
        || exec.input.fetch().is_some()
        || !roots[1..].iter().all(|e| e.is::<Column>())
        || !exec
            .schema()
            .fields()
            .iter()
            .all(|f| matches!(f.data_type(), DataType::Int64 | DataType::Date32))
    {
        return None;
    }
    let predicate = roots[0].downcast_ref::<BinaryExpr>()?;
    for expr in [predicate.left(), predicate.right()] {
        if !(expr.is::<Column>() || expr.is::<Literal>())
            || !matches!(
                expr.data_type(&exec.input.schema()).ok()?,
                DataType::Int32 | DataType::Int64 | DataType::Date32
            )
        {
            return None;
        }
    }
    exec.input
        .downcast_ref::<DataSourceExec>()?
        .data_source()
        .downcast_ref()
}

/// The arrays themselves must be identical. A slice, even of the same
/// allocation, is a different array. Match every projected batch in order.
fn same(a: &CubeExec, b: &CubeExec) -> bool {
    let (Some(x), Some(y)) = (snapshot(a), snapshot(b)) else {
        return false;
    };
    if !Arc::ptr_eq(&a.engine, &b.engine)
        || a.schema() != b.schema()
        || a.input.schema() != b.input.schema()
        || a.fragment.roots != b.fragment.roots
        || x.projection() != y.projection()
        || x.partitions().len() != y.partitions().len()
    {
        return false;
    }
    x.partitions().iter().zip(y.partitions()).all(|(p, q)| {
        p.len() == q.len()
            && p.iter().zip(q).all(|(l, r)| {
                l.num_rows() == r.num_rows()
                    && match x.projection() {
                        Some(columns) => columns
                            .iter()
                            .all(|&i| Arc::ptr_eq(l.column(i), r.column(i))),
                        None => {
                            l.num_columns() == r.num_columns()
                                && l.columns()
                                    .iter()
                                    .zip(r.columns())
                                    .all(|(x, y)| Arc::ptr_eq(x, y))
                        }
                    }
            })
    })
}

/// Search only join inputs and coalesces. Stop at every other boundary.
fn find(plan: &Arc<dyn ExecutionPlan>, probe: &CubeExec) -> Option<Arc<dyn ExecutionPlan>> {
    if let Some(filter) = plan.downcast_ref::<CubeExec>() {
        return same(filter, probe).then(|| plan.clone());
    }
    if !plan.is::<CubeHashJoinExec>() && !plan.is::<CoalescePartitionsExec>() {
        return None;
    }
    plan.children()
        .into_iter()
        .find_map(|child| find(child, probe))
}

/// Only two readers. Keep one clone of a completed partition until the
/// second reader takes it. No blocking mutex or device permit is held by
/// the waiter. Dropping a pending initializer drops its partial result.
#[derive(Default)]
struct Partition(Mutex<Option<Vec<RecordBatch>>>);

impl Partition {
    async fn read(&self, input: SendableRecordBatchStream) -> Result<(Vec<RecordBatch>, bool)> {
        let mut saved = self.0.lock().await;
        if let Some(batches) = saved.take() {
            return Ok((batches, true));
        }
        let batches: Vec<RecordBatch> = input.try_collect().await?;
        *saved = Some(batches.clone());
        Ok((batches, false))
    }
}

pub(crate) struct FilterReuse {
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    partitions: Vec<Partition>,
}

impl FilterReuse {
    pub(super) fn context(exec: &CubeHashJoinExec, ctx: &TaskContext) -> Option<Arc<TaskContext>> {
        // A nested join must preserve an outer pair's scope.
        if ctx.session_config().get_extension::<Self>().is_some() {
            return None;
        }
        let join = exec.hash_join();
        if !matches!(join.join_type(), JoinType::LeftSemi | JoinType::LeftAnti)
            || CubeHashJoinExec::partitioned(join)
        {
            return None;
        }
        let right = join.right();
        let probe = right.downcast_ref::<CubeExec>()?;
        let memory = snapshot(probe)?;
        let left = find(join.left(), probe)?;
        if !chain::is_top(exec) || memory.partitions().len() != 1 {
            // The worst-case result (all rows, including validity) must
            // fit in a quarter of available host space, capped at 128 MiB.
            // Actual Arrow buffers retain their original output leases.
            let cap = (exec.engine.resources.headroom().host_bytes / 4).min(128 << 20);
            let columns = right.schema().fields().len() as u64;
            let bytes = memory
                .partitions()
                .iter()
                .flatten()
                .try_fold(0u64, |sum, b| {
                    sum.checked_add(
                        (b.num_rows() as u64)
                            .checked_mul(9)?
                            .checked_add(128)?
                            .checked_mul(columns)?,
                    )
                })?;
            if bytes > cap {
                return None;
            }
        }
        let reuse = Arc::new(Self {
            left,
            right: right.clone(),
            partitions: (0..right.output_partitioning().partition_count())
                .map(|_| Partition::default())
                .collect(),
        });
        // Install only for this chain execution or shared build, never on
        // the original task, session or physical plan.
        Some(Arc::new(TaskContext::new(
            ctx.task_id(),
            ctx.session_id(),
            ctx.session_config().clone().with_extension(reuse),
            ctx.scalar_functions().clone(),
            ctx.higher_order_functions().clone(),
            ctx.aggregate_functions().clone(),
            ctx.window_functions().clone(),
            ctx.runtime_env(),
        )))
    }

    pub(crate) fn matches(&self, exec: &CubeExec) -> bool {
        [&self.left, &self.right].iter().any(|p| {
            p.downcast_ref::<CubeExec>()
                .is_some_and(|f| std::ptr::eq(f, exec))
        })
    }

    /// Either child can arrive first. Report actual work only on the
    /// producer and count a hit even for an empty partition.
    pub(crate) fn stream(
        self: Arc<Self>,
        partition: usize,
        input: SendableRecordBatchStream,
        observation: Arc<Observation>,
    ) -> SendableRecordBatchStream {
        let schema = input.schema();
        let output = futures::stream::once(async move {
            let (batches, reused) = self.partitions[partition].read(input).await?;
            if reused {
                observation.add("filter_reuse_partitions", 1);
                observation.add(
                    "filter_reuse_rows",
                    batches.iter().map(|b| b.num_rows() as u64).sum(),
                );
            }
            Ok::<_, ::datafusion::common::DataFusionError>(futures::stream::iter(
                batches.into_iter().map(Ok),
            ))
        })
        .try_flatten();
        Box::pin(RecordBatchStreamAdapter::new(schema, output))
    }
}

#[cfg(test)]
mod tests {
    use super::Partition;
    use crate::datafusion::SharedResources;
    use ::datafusion::{
        common::DataFusionError,
        physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter},
    };
    use arrow_array::{Int64Array, RecordBatch};
    use futures::{FutureExt, StreamExt, stream};
    use std::sync::Arc;

    #[tokio::test]
    async fn partial_partitions_never_publish_and_replay_releases_ownership() {
        let resources = SharedResources::default();
        let mut lease = resources.stream(1).unwrap();
        let baseline = resources.snapshot().host_bytes;
        let mut input = |value| {
            let b = RecordBatch::try_from_iter([(
                "k",
                Arc::new(Int64Array::from(vec![value])) as arrow_array::ArrayRef,
            )])
            .unwrap();
            lease.own(b).unwrap()
        };
        let slot = Partition::default();
        let pending = input(1);
        let stream = RecordBatchStreamAdapter::new(
            pending.schema(),
            stream::iter([Ok(pending)]).chain(stream::pending()),
        );
        assert!(slot.read(Box::pin(stream)).now_or_never().is_none());
        assert_eq!(resources.snapshot().host_bytes, baseline);

        let failed = input(2);
        let stream = RecordBatchStreamAdapter::new(
            failed.schema(),
            stream::iter([
                Ok(failed),
                Err(DataFusionError::Execution("test failure".into())),
            ]),
        );
        assert!(slot.read(Box::pin(stream)).await.is_err());
        assert_eq!(resources.snapshot().host_bytes, baseline);

        let batch = input(3);
        let schema = batch.schema();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::iter([Ok(batch)]),
        ));
        let (batches, hit) = slot.read(stream).await.unwrap();
        assert!(!hit);
        drop(batches);
        assert!(resources.snapshot().host_bytes > baseline);
        let unread = RecordBatchStreamAdapter::new(schema, stream::pending());
        let (batches, hit) = slot.read(Box::pin(unread)).now_or_never().unwrap().unwrap();
        assert!(hit);
        assert_eq!(
            batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            3
        );
        drop(batches);
        assert_eq!(resources.snapshot().host_bytes, baseline);
        drop(lease);
        assert_eq!(resources.snapshot().host_bytes, 0);
    }
}
