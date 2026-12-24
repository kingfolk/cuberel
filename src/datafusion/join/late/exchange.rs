//! Carry snapshot row IDs through a private native hash exchange and
//! inner join. The public subtree always has its original decimal schema.
use super::{Payload, Values};
use crate::datafusion::{
    CubeExec,
    lineage::{Origin, join_origins},
    observation::Observation,
};
use ::datafusion::{
    common::{JoinType, Result},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::expressions::Column,
    physical_plan::{
        ExecutionPlan, Partitioning, SendableRecordBatchStream,
        joins::{HashJoinExec, PartitionMode},
        repartition::RepartitionExec,
        stream::RecordBatchStreamAdapter,
        streaming::{PartitionStream, StreamingTableExec},
    },
};
use arrow_schema::{DataType, SchemaRef};
use std::sync::Arc;

#[derive(Debug)]
struct Probe {
    plan: Arc<dyn ExecutionPlan>,
    partition: usize,
    schema: SchemaRef,
    base: u32,
}

impl PartitionStream for Probe {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let exec = self.plan.downcast_ref::<CubeExec>().expect("checked probe");
        exec.execute_stream(
            self.partition,
            context,
            Some((self.schema.clone(), self.base)),
            None,
        )
        .unwrap_or_else(|error| {
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                futures::stream::once(async move { Err(error) }),
            ))
        })
    }
}

/// All output partitions must consume the same exchange. Its lifetime is
/// that of the parent physical plan, just like the original RepartitionExec.
#[derive(Debug)]
pub(crate) struct Exchange {
    join: HashJoinExec,
    values: Arc<Values>,
}

impl Exchange {
    pub(crate) fn prepare(outer: &HashJoinExec) -> Option<Self> {
        let inner = outer.right().downcast_ref::<HashJoinExec>()?;
        if [outer, inner].iter().any(|j| {
            *j.join_type() != JoinType::Inner
                || j.filter().is_some()
                || j.fetch().is_some()
                || j.null_aware
                || !j.on().iter().all(|(_, e)| {
                    e.downcast_ref::<Column>().is_some_and(|c| {
                        !matches!(
                            j.right().schema().field(c.index()).data_type(),
                            DataType::Decimal128(..)
                        )
                    })
                })
        }) || *inner.partition_mode() != PartitionMode::Partitioned
        {
            return None;
        }
        // Target probes against an already joined build. A base dimension
        // may match every row, making late random reads more expensive.
        let build = inner.left().downcast_ref::<RepartitionExec>()?;
        if !build.input().is::<HashJoinExec>() {
            return None;
        }
        let exchange = inner.right().downcast_ref::<RepartitionExec>()?;
        let Partitioning::Hash(keys, _) = exchange.partitioning() else {
            return None;
        };
        let exec = exchange.input().downcast_ref::<CubeExec>()?;
        if exchange.preserve_order()
            || exchange.fetch().is_some()
            || !keys.iter().all(|e| {
                e.downcast_ref::<Column>().is_some_and(|c| {
                    !matches!(
                        exec.schema().field(c.index()).data_type(),
                        DataType::Decimal128(..)
                    )
                })
            })
        {
            return None;
        }
        let memory = exec
            .input
            .downcast_ref::<DataSourceExec>()?
            .data_source()
            .downcast_ref::<MemorySourceConfig>()?;
        let mut base = 0u32;
        let mut partitions = Vec::new();
        let (mut values, schema) = Values::prepare(exec, memory.partitions().iter().flatten())?;
        for (partition, batches) in memory.partitions().iter().enumerate() {
            partitions.push(Arc::new(Probe {
                plan: exchange.input().clone(),
                partition,
                schema: schema.clone(),
                base,
            }) as Arc<dyn PartitionStream>);
            for batch in batches {
                base = base.checked_add(u32::try_from(batch.num_rows()).ok()?)?;
            }
        }
        // The inner join may drop or reorder columns. Only probe-side
        // decimal outputs carry IDs, even if the build also has decimals.
        values.columns = join_origins(inner)
            .into_iter()
            .map(|origin| match origin {
                Origin::Right(i) => values.columns[i].clone(),
                _ => None,
            })
            .collect();
        if values.columns.iter().flatten().count() < 2 {
            return None;
        }
        let source = StreamingTableExec::try_new(schema, partitions, None, [], false, None).ok()?;
        let probe =
            RepartitionExec::try_new(Arc::new(source), exchange.partitioning().clone()).ok()?;
        // Retain DataFusion's original key-only dynamic filters and metrics.
        // Both the keys and their hash routing are unchanged.
        let join = inner
            .builder()
            .with_new_children(vec![inner.left().clone(), Arc::new(probe)])
            .ok()?
            .recompute_properties()
            .build()
            .ok()?;
        Some(Self {
            join,
            values: Arc::new(values),
        })
    }

    pub(crate) fn input(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
        observation: Arc<Observation>,
    ) -> Result<(SendableRecordBatchStream, Option<Payload>)> {
        let stream = self.join.execute(partition, context)?;
        Ok((
            stream,
            Some(Payload {
                values: self.values.clone(),
                observation,
            }),
        ))
    }
}
