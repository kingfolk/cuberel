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
    group::{CubeGroupAggregateExec, Filled, Slots},
    observation::Observation,
    resources::RequestLease,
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
use std::{
    ops::Range,
    sync::{Arc, atomic::AtomicBool},
};

/// Rows of a request of a global aggregate, at most.
const MAX_ROWS: u64 = (1 << 21) + 2;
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
                ArrowType::Int32 | ArrowType::Date32 | ArrowType::Boolean => false,
                ArrowType::Int64 | ArrowType::Timestamp(..) => true,
                _ => return None,
            };
            let own = plan.dictionaries.get(&index);
            let base = match (output, own) {
                (KeyOutput::Int32 | KeyOutput::Date32, None) => 0,
                (KeyOutput::Boolean, None) => 0,
                (KeyOutput::Narrow { base, step: 1, .. }, None) => *base,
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
                nullable: plan.input_schema.field(at).is_nullable(),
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

    /// The slots of `range` as the rows of the outer aggregate.
    pub(crate) async fn rows(&self, table: &Slots, range: &Range<u32>) -> Result<DeviceBatch> {
        table.rows(range, PRESENT, &self.columns).await
    }

    fn inner(input: &Arc<dyn ExecutionPlan>) -> Option<&CubeGroupAggregateExec> {
        input.downcast_ref()
    }

    /// Fills the table of the inner aggregate.
    pub(crate) async fn open(
        &self,
        context: Arc<TaskContext>,
        canceled: Arc<AtomicBool>,
    ) -> Result<Filled> {
        let inner = Self::inner(&self.input).expect("checked when planned");
        inner.fill(context, canceled).await
    }

    /// [`Self::new`] for a global aggregate, when the device can run it.
    pub(crate) fn global(plan: &GlobalPlan, executor: &Executor) -> Option<Self> {
        Self::new(plan).filter(|nested| pipeline(plan, &nested.predicates).binds_on(executor))
    }
}

/// The aggregates of a global plan over the rows that pass `predicates`.
pub(crate) fn pipeline(plan: &GlobalPlan, predicates: &[KernelProgram]) -> Pipeline {
    let filtered = predicates
        .iter()
        .cloned()
        .fold(Pipeline::new(), Pipeline::filter);
    let specs = plan.specs.iter().cloned();
    specs.fold(filtered, |p, (name, spec)| p.aggregate(name, spec))
}

/// Runs a [`pipeline`] of `plan` over a batch that is on the device. `lease`
/// holds the bytes `least` for it already.
pub(crate) async fn evaluate(
    plan: &GlobalPlan,
    (pipeline, cache): &(Pipeline, PipelineCache),
    executor: &Executor,
    batch: DeviceBatch,
    (lease, least): (&mut RequestLease, u64),
    observation: &Observation,
) -> Result<Vec<AggregateValue>> {
    let parameters = &plan.parameters;
    let prepared = executor
        .prepare_pipeline_resident(pipeline, &batch, parameters, cache)
        .map_err(execution)?;
    let estimate = prepared.estimate();
    observation.estimate(&estimate);
    executor.budget().check(&estimate).map_err(execution)?;
    lease.device(estimate.device_bytes.max(least))?;
    let _execute = observation.execute_export.timer();
    let staged = executor
        .stage_prepared_resident(batch, prepared)
        .map_err(execution)?;
    let running = executor
        .submit_staged_pipeline(pipeline, staged, parameters)
        .map_err(execution)?;
    let results = running.materialize_async().await.map_err(execution)?;
    Ok(results.aggregates.into_iter().map(|r| r.value).collect())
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
    (plan, nested): (&Arc<GlobalPlan>, Option<Arc<NestedPlan>>),
    engine: &Arc<Engine>,
    context: Arc<TaskContext>,
    canceled: Arc<AtomicBool>,
    observation: Arc<Observation>,
    states: &mut [AggregateValue],
) -> Result<Outcome> {
    let Some(nested) = nested else {
        return Ok(Outcome::Other);
    };
    let groups = nested.open(context, canceled.clone()).await?;
    // Room for the two fixed slots in the last range.
    let limit = engine.executor.max_pipeline_rows().min(MAX_ROWS) - 2;
    let table = groups.slots().await?.and_then(|table| {
        let plan = (&**plan, nested.predicates.len());
        let rows = table.request_rows(engine, plan, 1 << limit.ilog2(), 0)?;
        Some((Arc::new(table), rows))
    });
    let Some((table, rows)) = table else {
        return Ok(Outcome::Input(groups.read().await?));
    };
    let evaluated = Arc::new((pipeline(plan, &nested.predicates), PipelineCache::default()));
    for range in table.ranges(rows) {
        let (nested, table) = (nested.clone(), table.clone());
        let (plan, evaluated) = (plan.clone(), evaluated.clone());
        let observed = observation.clone();
        let empty = RecordBatch::new_empty(Arc::new(Schema::empty()));
        let kinds = plan.clone();
        let values = engine
            .run_observed(
                empty,
                0,
                canceled.clone(),
                Some(observation.clone()),
                async move |executor, _, lease| {
                    let batch = nested.rows(&table, &range).await?;
                    evaluate(&plan, &evaluated, executor, batch, (lease, 0), &observed).await
                },
            )
            .await?;
        merge(&kinds.kinds, states, values)?;
    }
    groups.finish();
    observation.add("nested_groups", 1);
    Ok(Outcome::Done)
}
