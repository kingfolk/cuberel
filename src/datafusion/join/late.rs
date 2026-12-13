//! Private join inputs can carry a selection instead of gathering wide
//! payloads twice. Only a direct in-memory scan establishes the precise
//! per-partition row order and owns the backing arrays for the whole join.
use super::{CubeHashJoinExec, execution};
use crate::datafusion::{CubeExec, observation::Observation};
use ::datafusion::{
    common::{JoinType, Result},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    execution::TaskContext,
    physical_expr::expressions::Column,
    physical_plan::{
        ExecutionPlan, SendableRecordBatchStream, coalesce_partitions::CoalescePartitionsExec,
        joins::HashJoinExec,
    },
};
use arrow_array::{
    Array, ArrayRef, Decimal128Array,
    cast::AsArray,
    types::{Decimal128Type, UInt32Type},
};
use arrow_schema::{DataType, Schema, SchemaRef};
use std::sync::Arc;

pub(super) struct Payload {
    // One entry per output column. None keeps the normal Arrow column.
    columns: Vec<Option<Vec<Decimal128Array>>>,
    ends: Vec<usize>,
    observation: Arc<Observation>,
}

impl Payload {
    fn prepare(
        exec: &CubeExec,
        partition: usize,
        observation: Arc<Observation>,
    ) -> Option<(Self, SchemaRef)> {
        let schema = exec.schema();
        if exec.fragment_filters() == 0
            || exec.input.fetch().is_some()
            || !schema
                .fields()
                .iter()
                .any(|f| matches!(f.data_type(), DataType::Decimal128(..)))
        {
            return None;
        }
        let memory = exec
            .input
            .downcast_ref::<DataSourceExec>()?
            .data_source()
            .downcast_ref::<MemorySourceConfig>()?;
        let batches = memory.partitions().get(partition)?;
        if batches.is_empty() {
            return None;
        }
        let mut ends = Vec::with_capacity(batches.len());
        let mut rows = 0u32;
        for b in batches {
            rows = rows.checked_add(u32::try_from(b.num_rows()).ok()?)?;
            ends.push(rows as usize);
        }
        let mut fields = schema.fields().to_vec();
        let mut columns = vec![None; fields.len()];
        for (i, field) in fields.iter_mut().enumerate() {
            if !matches!(field.data_type(), DataType::Decimal128(..)) {
                continue;
            }
            let source = exec.fragment.passthrough[i]?;
            let c = match memory.projection() {
                Some(p) => *p.get(source)?,
                None => source,
            };
            let mut arrays = Vec::with_capacity(batches.len());
            for b in batches {
                let array = b.columns().get(c)?;
                if array.null_count() != 0 || array.data_type() != field.data_type() {
                    return None;
                }
                arrays.push(array.as_primitive::<Decimal128Type>().clone());
            }
            columns[i] = Some(arrays);
            *field = Arc::new(field.as_ref().clone().with_data_type(DataType::UInt32));
        }
        Some((
            Self {
                columns,
                ends,
                observation,
            },
            Arc::new(Schema::new(fields)),
        ))
    }

    /// Resolve only after the join's own gather. IDs may repeat or be in
    /// any order. Batch ends handle slices, empty and uneven source batches.
    pub(super) fn resolve(&self, c: usize, array: ArrayRef) -> Result<ArrayRef> {
        let Some(values) = &self.columns[c] else {
            return Ok(array);
        };
        let ids = array.as_primitive::<UInt32Type>();
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids.values() {
            let id = id as usize;
            let b = self.ends.partition_point(|&end| end <= id);
            let a = values
                .get(b)
                .ok_or_else(|| execution("join selection exceeds snapshot"))?;
            out.push(a.value(id - (self.ends[b] - a.len())));
        }
        self.observation
            .add("late_decimal_values", out.len() as u64);
        Ok(Arc::new(
            Decimal128Array::from(out).with_data_type(values[0].data_type().clone()),
        ))
    }
}

/// A streaming join immediately emits its matches. Keep the ordinary
/// path for base-table builds (often a full dimension with no reduction).
pub(super) fn streaming(join: &HashJoinExec) -> bool {
    let left = join.left();
    let left = left
        .downcast_ref::<CoalescePartitionsExec>()
        .map_or(left, |p| p.input());
    *join.join_type() == JoinType::Inner
        && join.filter().is_none()
        && left.is::<CubeHashJoinExec>()
        && join.on().iter().all(|(_, key)| {
            key.downcast_ref::<Column>().is_some_and(|c| {
                !matches!(
                    join.right().schema().field(c.index()).data_type(),
                    DataType::Decimal128(..)
                )
            })
        })
}

pub(super) fn input(
    plan: &Arc<dyn ExecutionPlan>,
    partition: usize,
    context: Arc<TaskContext>,
    observation: Arc<Observation>,
) -> Result<(SendableRecordBatchStream, Option<Payload>)> {
    if let Some(exec) = plan.downcast_ref::<CubeExec>()
        && let Some((payload, schema)) = Payload::prepare(exec, partition, observation)
    {
        let stream = exec.execute_stream(partition, context, Some(schema))?;
        return Ok((stream, Some(payload)));
    }
    Ok((plan.execute(partition, context)?, None))
}
