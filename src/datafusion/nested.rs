//! An aggregate over the groups of another one, without reading those back:
//! `count(DISTINCT x)`, which DataFusion plans as a count over `GROUP BY x`.
//!
//! The slots of the inner table become the rows of a batch on the device
//! ([`DeviceGroupTable::slots`](crate::DeviceGroupTable)), and a first
//! predicate skips the empty ones. That takes a one-word key, so that every
//! group has one slot, and only key columns that the outer aggregate reads.
//! Everything else, and an inner table that spilled, goes through the host.
use super::{
    exec::{Engine, execution},
    global::{GlobalPlan, KeyOutput, merge},
    group::{CubeGroupAggregateExec, Filled},
    observation::Observation,
    resources::DeviceHold,
};
use crate::{
    AggregateValue, DeviceBatch, Executor, KernelProgram, Pipeline, group::SlotColumn,
    pipeline::PipelineCache,
};
use ::datafusion::{
    common::Result,
    execution::TaskContext,
    physical_plan::{ExecutionPlan, SendableRecordBatchStream},
};
use arrow_array::RecordBatch;
use arrow_schema::{DataType as ArrowType, Schema};
use std::sync::{Arc, atomic::AtomicBool};

/// The column that is NULL in the row of an empty slot.
const PRESENT: &str = "__cuberel_group_present";

/// How an aggregate reads the slots of its input, a device aggregate.
#[derive(Debug)]
pub(crate) struct NestedPlan {
    input: Arc<dyn ExecutionPlan>,
    columns: Vec<SlotColumn>,
    /// The slot holds a group, then the filters of the plan.
    pub(crate) predicates: Vec<KernelProgram>,
}

impl NestedPlan {
    pub(crate) fn new(plan: &GlobalPlan) -> Option<Self> {
        let inner = Self::inner(&plan.input)?;
        let [_] = inner.plan.keys.as_slice() else {
            return None;
        };
        let mut columns = Vec::with_capacity(plan.columns.len());
        for (at, &index) in plan.columns.iter().enumerate() {
            // Not a sum or a count: their words are not a plane of one word.
            let output = inner.plan.key_outputs.get(index)?;
            let wide = match plan.device_schema.field(at).data_type() {
                ArrowType::Int32 | ArrowType::Date32 => false,
                ArrowType::Int64 => true,
                _ => return None,
            };
            let own = plan.dictionaries.get(&index);
            let base = match (output, own) {
                (KeyOutput::Int32 | KeyOutput::Date32, None) => 0,
                (KeyOutput::Narrow { base, .. }, None) => *base,
                (KeyOutput::Dictionary(a), Some(b)) if Arc::ptr_eq(a, b) => 0,
                _ => return None,
            };
            // Each output has a word when they are packed.
            let packed = inner.plan.packed_keys.as_ref();
            let digit = packed.map(|words| {
                let lower = words[index + 1..].iter().map(|w| w.radix);
                (lower.product(), words[index].radix)
            });
            let first = packed.map_or(0, |words| i128::from(words[index].base));
            columns.push(SlotColumn {
                name: plan.input_schema.field(at).name().clone(),
                digit,
                base: i64::try_from(base + first).ok()?,
                wide,
            });
        }
        let schema = crate::Schema::from_fields(
            &[crate::Field::new(PRESENT, crate::DataType::I32).with_nullable(true)],
            &[],
        );
        let present = crate::prepare(&!crate::col(PRESENT).is_null(), &schema.ok()?).ok()?;
        let filters = plan.filter_programs.iter().cloned();
        Some(Self {
            input: plan.input.clone(),
            columns,
            predicates: std::iter::once(present).chain(filters).collect(),
        })
    }

    fn inner(input: &Arc<dyn ExecutionPlan>) -> Option<&CubeGroupAggregateExec> {
        input.downcast_ref()
    }

    /// Fills the table of the inner aggregate.
    pub(crate) async fn open(
        &self,
        context: Arc<TaskContext>,
        canceled: Arc<AtomicBool>,
    ) -> Result<Groups<'_>> {
        let inner = Self::inner(&self.input).expect("checked when planned");
        Ok(Groups {
            plan: self,
            filled: inner.fill(context, canceled).await?,
        })
    }

    /// [`Self::new`] for a global aggregate, when the device can run it.
    pub(crate) fn global(plan: &GlobalPlan, executor: &Executor) -> Option<Self> {
        Self::new(plan).filter(|nested| nested.pipeline(plan).binds_on(executor))
    }

    /// The filters and aggregates of a global plan over the slots.
    fn pipeline(&self, plan: &GlobalPlan) -> Pipeline {
        let filters = self.predicates.iter().cloned();
        let filtered = filters.fold(Pipeline::new(), Pipeline::filter);
        let specs = plan.specs.iter().cloned();
        specs.fold(filtered, |p, (name, spec)| p.aggregate(name, spec))
    }
}

/// The groups of the inner aggregate, still on the device.
pub(crate) struct Groups<'a> {
    plan: &'a NestedPlan,
    filled: Filled,
}

impl Groups<'_> {
    /// `None` when some groups are on the host already, or for more slots than
    /// `rows`.
    pub(crate) async fn on_device(&self, rows: u64) -> Result<Option<(DeviceBatch, DeviceHold)>> {
        self.filled.slots(PRESENT, &self.plan.columns, rows).await
    }
    /// The groups as the inner aggregate hands them to any other operator.
    pub(crate) async fn read(self) -> Result<SendableRecordBatchStream> {
        self.filled.read().await
    }
}

/// What [`aggregate`] did.
pub(crate) enum Outcome {
    /// Not an aggregate over groups that are on the device.
    Other,
    /// The states hold the result.
    Done,
    /// The input of the aggregate, to go on as for any other.
    Input(SendableRecordBatchStream),
}

/// A global aggregate over the groups of its input.
pub(crate) async fn aggregate(
    (plan, nested): (&GlobalPlan, Option<&NestedPlan>),
    engine: &Arc<Engine>,
    context: Arc<TaskContext>,
    canceled: Arc<AtomicBool>,
    observation: Arc<Observation>,
    states: &mut [AggregateValue],
) -> Result<Outcome> {
    let Some(nested) = nested else {
        return Ok(Outcome::Other);
    };
    let pipeline = nested.pipeline(plan);
    let groups = nested.open(context, canceled.clone()).await?;
    let limit = engine.executor.max_pipeline_rows();
    let Some((batch, _hold)) = groups.on_device(limit).await? else {
        return Ok(Outcome::Input(groups.read().await?));
    };
    let parameters = plan.parameters.clone();
    let observed = observation.clone();
    let empty = RecordBatch::new_empty(Arc::new(Schema::empty()));
    let values = engine
        .run_observed(
            empty,
            0,
            canceled,
            Some(observation.clone()),
            async move |executor, _, lease| {
                let cache = PipelineCache::default();
                let prepared = executor
                    .prepare_pipeline_resident(&pipeline, &batch, &parameters, &cache)
                    .map_err(execution)?;
                let estimate = prepared.estimate();
                observed.estimate(&estimate);
                executor.budget().check(&estimate).map_err(execution)?;
                lease.device(estimate.device_bytes)?;
                let _execute = observed.execute_export.timer();
                let staged = executor
                    .stage_prepared_resident(batch.clone(), prepared)
                    .map_err(execution)?;
                let running = executor
                    .submit_staged_pipeline(&pipeline, staged, &parameters)
                    .map_err(execution)?;
                let results = running.materialize_async().await.map_err(execution)?;
                Ok(results.aggregates.into_iter().map(|r| r.value).collect())
            },
        )
        .await?;
    observation.add("nested_groups", 1);
    merge(&plan.kinds, states, values)?;
    Ok(Outcome::Done)
}
