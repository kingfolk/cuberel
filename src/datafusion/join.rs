//! Device equi-join (TPC-H stage D1): replaces DataFusion's
//! `HashJoinExec(CollectLeft, Inner)` without a join filter. The build side is
//! collected once and shared by every probe partition; its keys are hashed
//! into the device join table (`crate::join`). Each probe request uploads its
//! key columns and reads back the matched (probe row, build row) pairs; the
//! output columns are gathered on the host with Arrow `take`, so payload
//! columns of any type pass through. See `docs/tpch-d1-join.md`.
use super::{
    Unsupported,
    exec::{CancelOnDrop, Engine, execution},
    fragment::reject,
    resources::StreamLease,
};
use crate::{DeviceJoinTable, JoinKeyColumn, JoinKeys, JoinMatches};
use ::datafusion::{
    arrow::{
        array::{Array, ArrayRef, AsArray, UInt32Array},
        compute::{concat_batches, take},
        datatypes::{DataType, Date32Type, Decimal128Type, Int32Type, Int64Type, SchemaRef},
    },
    common::{JoinType, NullEquality, Result, tree_node::TreeNodeRecursion},
    execution::TaskContext,
    physical_expr::PhysicalExpr,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, InputDistributionRequirements, PlanProperties,
        ReplaceChildrenOptions, SendableRecordBatchStream,
        joins::{HashJoinExec, PartitionMode},
        metrics::{ExecutionPlanMetricsSet, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{RecordBatch, RecordBatchOptions};
use futures::{StreamExt, TryStreamExt};
use std::{
    fmt,
    sync::{Arc, Mutex, Weak, atomic::AtomicBool},
};
use tokio::sync::OnceCell;

type Placement<T> = std::result::Result<T, Unsupported>;

/// Probe rows gathered on the host into one device request.
const REQUEST_ROWS: usize = 1 << 18;

/// Whether `ty` is a supported join key type, and its words per row.
pub(crate) fn key_width(ty: &DataType) -> Option<u32> {
    match ty {
        DataType::Int32 | DataType::Date32 => Some(1),
        DataType::Int64 => Some(2),
        DataType::Decimal128(precision, _) if *precision <= 18 => Some(2),
        _ => None,
    }
}

/// The checked shape of a placeable hash join.
pub(crate) fn check_join(plan: &Arc<dyn ExecutionPlan>) -> Placement<&HashJoinExec> {
    let join = plan
        .downcast_ref::<HashJoinExec>()
        .ok_or_else(|| reject("unsupported_operator", plan.name()))?;
    if *join.partition_mode() != PartitionMode::CollectLeft {
        return Err(reject("unsupported_join", "only CollectLeft hash joins"));
    }
    if *join.join_type() != JoinType::Inner {
        return Err(reject(
            "unsupported_join",
            format!("join type {}", join.join_type()),
        ));
    }
    if join.filter().is_some() {
        return Err(reject("unsupported_join", "join filter"));
    }
    if join.null_equality() != NullEquality::NullEqualsNothing || join.null_aware {
        return Err(reject("unsupported_join", "NULL-equal keys"));
    }
    if join.fetch().is_some() {
        return Err(reject("unsupported_join", "join with fetch"));
    }
    if join.left().output_partitioning().partition_count() != 1 {
        return Err(reject(
            "partition_contract",
            "build side must have one partition",
        ));
    }
    let (left, right) = (join.left().schema(), join.right().schema());
    for (l, r) in join.on() {
        let lt = l
            .data_type(&left)
            .map_err(|e| reject("unsupported_type", e.to_string()))?;
        let rt = r
            .data_type(&right)
            .map_err(|e| reject("unsupported_type", e.to_string()))?;
        if lt != rt || key_width(&lt).is_none() {
            return Err(reject("unsupported_type", format!("join key {lt} = {rt}")));
        }
    }
    Ok(join)
}

/// Key values owned for one request.
pub(crate) enum KeyData {
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// Evaluate `exprs` on `batch` into key columns and a combined validity.
pub(crate) fn evaluate_keys(
    exprs: &[Arc<dyn PhysicalExpr>],
    batch: &RecordBatch,
) -> Result<(Vec<KeyData>, Option<Vec<u32>>)> {
    let rows = batch.num_rows();
    let mut valid: Option<Vec<u32>> = None;
    let mut keys = Vec::with_capacity(exprs.len());
    for expr in exprs {
        let array = expr.evaluate(batch)?.into_array(rows)?;
        if let Some(nulls) = array.logical_nulls().filter(|n| n.null_count() > 0) {
            let plane = valid.get_or_insert_with(|| vec![1; rows]);
            for (v, ok) in plane.iter_mut().zip(nulls.iter()) {
                *v &= u32::from(ok);
            }
        }
        keys.push(key_data(&array)?);
    }
    Ok((keys, valid))
}

fn key_data(array: &ArrayRef) -> Result<KeyData> {
    Ok(match array.data_type() {
        DataType::Int32 => KeyData::I32(array.as_primitive::<Int32Type>().values().to_vec()),
        DataType::Date32 => KeyData::I32(array.as_primitive::<Date32Type>().values().to_vec()),
        DataType::Int64 => KeyData::I64(array.as_primitive::<Int64Type>().values().to_vec()),
        DataType::Decimal128(..) => {
            let a = array.as_primitive::<Decimal128Type>();
            let mut out = Vec::with_capacity(a.len());
            for i in 0..a.len() {
                // NULL slots hold arbitrary values; they never match.
                out.push(if a.is_valid(i) {
                    i64::try_from(a.value(i))
                        .map_err(|_| execution("decimal join key exceeds 18 digits"))?
                } else {
                    0
                });
            }
            KeyData::I64(out)
        }
        other => return Err(execution(format!("unsupported join key type {other}"))),
    })
}

pub(crate) fn join_keys<'a>(keys: &'a [KeyData], valid: &'a Option<Vec<u32>>) -> JoinKeys<'a> {
    JoinKeys {
        columns: keys
            .iter()
            .map(|k| match k {
                KeyData::I32(v) => JoinKeyColumn::I32(v),
                KeyData::I64(v) => JoinKeyColumn::I64(v),
            })
            .collect(),
        valid: valid.as_deref(),
    }
}

/// The collected build side and its device table, shared by the probe
/// streams of one execution.
pub(crate) struct Build {
    pub(crate) batch: RecordBatch,
    pub(crate) table: Mutex<DeviceJoinTable>,
    /// Holds the table's device bytes until every probe stream ends.
    _lease: Mutex<StreamLease>,
}

type SharedBuild = Arc<OnceCell<Arc<Build>>>;

/// Inner equi-join on device-hashed keys with host gather of the output.
#[derive(Debug)]
pub struct CubeHashJoinExec {
    /// The replaced `HashJoinExec`, including its inputs.
    source: Arc<dyn ExecutionPlan>,
    pub(crate) id: String,
    engine: Arc<Engine>,
    metrics: ExecutionPlanMetricsSet,
    observations: super::observation::ObservationCache,
    build: Mutex<Weak<OnceCell<Arc<Build>>>>,
}

impl fmt::Debug for Build {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Build({} rows)", self.batch.num_rows())
    }
}

impl CubeHashJoinExec {
    /// The original DataFusion join, including its inputs.
    pub fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.source.clone()
    }
    pub(crate) fn hash_join(&self) -> &HashJoinExec {
        self.source.downcast_ref().expect("hash join source")
    }
    pub(crate) fn try_new(plan: Arc<dyn ExecutionPlan>, engine: Arc<Engine>) -> Placement<Self> {
        let join = check_join(&plan)?;
        if engine.min_device_rows > 0
            && let Ok(rows) = super::global::row_bound(join.right(), 0)
            && rows < engine.min_device_rows
        {
            return Err(reject(
                "placement_policy",
                "probe side below min_device_rows",
            ));
        }
        Ok(Self {
            source: plan,
            id: "root".into(),
            engine,
            metrics: ExecutionPlanMetricsSet::new(),
            observations: Default::default(),
            build: Mutex::new(Weak::new()),
        })
    }

    /// The shared build of the current execution, created by the first
    /// stream that asks after the previous one ended.
    fn shared_build(&self) -> SharedBuild {
        let mut weak = self.build.lock().unwrap();
        if let Some(shared) = weak.upgrade() {
            return shared;
        }
        let shared = Arc::new(OnceCell::new());
        *weak = Arc::downgrade(&shared);
        shared
    }

    /// The build of the current execution (shared with this join's own
    /// probe streams), built on first use.
    pub(crate) fn build_future(
        &self,
        context: Arc<TaskContext>,
        cancel: Arc<AtomicBool>,
    ) -> impl std::future::Future<Output = Result<Arc<Build>>> + Send + 'static {
        let shared = self.shared_build();
        let source = self.source.clone();
        let engine = self.engine.clone();
        async move {
            shared
                .get_or_try_init(|| Self::collect_build(source, engine, context, cancel))
                .await
                .cloned()
        }
    }

    /// Collect the build side and build its device table.
    async fn collect_build(
        source: Arc<dyn ExecutionPlan>,
        engine: Arc<Engine>,
        context: Arc<TaskContext>,
        cancel: Arc<AtomicBool>,
    ) -> Result<Arc<Build>> {
        let join: &HashJoinExec = source.downcast_ref().expect("hash join source");
        let left = join.left().clone();
        let batches: Vec<RecordBatch> = left.execute(0, context)?.try_collect().await?;
        let batch = concat_batches(&left.schema(), &batches).map_err(execution)?;
        drop(batches);
        let exprs: Vec<_> = join.on().iter().map(|(l, _)| l.clone()).collect();
        let rows = batch.num_rows() as u64;
        let key_bytes: u64 = join
            .on()
            .iter()
            .map(|(l, _)| {
                let ty = l.data_type(&left.schema()).expect("checked key type");
                u64::from(key_width(&ty).expect("checked key type")) * 4 * rows
            })
            .sum();
        let table_bytes = (rows * 2).next_power_of_two().max(2) * 4 + key_bytes + 4 * rows;
        let mut lease = engine.resources.stream(1)?;
        lease.device(table_bytes)?;
        let table = engine
            .run_observed(batch.clone(), 0, cancel, None, move |executor, batch, _| {
                let (keys, valid) = evaluate_keys(&exprs, batch)?;
                executor
                    .join_table(&join_keys(&keys, &valid))
                    .map_err(execution)
            })
            .await?;
        lease.finish(false);
        Ok(Arc::new(Build {
            batch,
            table: Mutex::new(table),
            _lease: Mutex::new(lease),
        }))
    }

    /// The output columns of matched pairs: `take` from the build batch and
    /// the probe batch, in the join's projected order.
    fn gather(
        join: &HashJoinExec,
        schema: &SchemaRef,
        build: &RecordBatch,
        probe: &RecordBatch,
        matches: &JoinMatches,
    ) -> Result<RecordBatch> {
        let left_columns = build.num_columns();
        let build_rows = UInt32Array::from(matches.build.clone());
        let probe_rows = UInt32Array::from(matches.probe.clone());
        let all: Vec<usize> = (0..left_columns + probe.num_columns()).collect();
        let indices = join.projection.as_deref().unwrap_or(&all);
        let columns = indices
            .iter()
            .map(|&i| {
                if i < left_columns {
                    take(build.column(i), &build_rows, None)
                } else {
                    take(probe.column(i - left_columns), &probe_rows, None)
                }
                .map_err(execution)
            })
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(matches.probe.len())),
        )
        .map_err(execution)
    }
}

impl DisplayAs for CubeHashJoinExec {
    fn fmt_as(&self, _kind: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let join = self.hash_join();
        let on: Vec<String> = join
            .on()
            .iter()
            .map(|(l, r)| format!("({l}, {r})"))
            .collect();
        write!(
            f,
            "CubeHashJoinExec: join_type=Inner, on=[{}], table=device_row_id_hash, gather=host_take, fragment_id={}, device={}",
            on.join(", "),
            self.id,
            self.engine.executor.client.name(),
        )
    }
}

struct ProbeState {
    input: SendableRecordBatchStream,
    shared: SharedBuild,
    source: Arc<dyn ExecutionPlan>,
    engine: Arc<Engine>,
    context: Arc<TaskContext>,
    cancellation: CancelOnDrop,
    observation: Arc<super::observation::Observation>,
    lease: StreamLease,
    schema: SchemaRef,
    batch_size: usize,
    done: bool,
}

impl ProbeState {
    /// One probe request: the next up to [`REQUEST_ROWS`] input rows.
    async fn step(&mut self) -> Result<Option<Vec<RecordBatch>>> {
        if self.done {
            return Ok(None);
        }
        let build = self
            .shared
            .get_or_try_init(|| {
                CubeHashJoinExec::collect_build(
                    self.source.clone(),
                    self.engine.clone(),
                    self.context.clone(),
                    self.cancellation.0.clone(),
                )
            })
            .await?
            .clone();
        let mut pending = Vec::new();
        let mut rows = 0;
        while rows < REQUEST_ROWS {
            match self.input.next().await.transpose()? {
                Some(batch) => {
                    self.observation.input(batch.num_rows());
                    rows += batch.num_rows();
                    if batch.num_rows() > 0 {
                        pending.push(batch);
                    }
                }
                None => {
                    self.done = true;
                    break;
                }
            }
        }
        if rows == 0 {
            return Ok(if self.done { None } else { Some(Vec::new()) });
        }
        let probe = match pending.len() {
            1 => pending.pop().expect("one batch"),
            _ => concat_batches(&self.input.schema(), &pending).map_err(execution)?,
        };
        let join: &HashJoinExec = self.source.downcast_ref().expect("hash join source");
        let exprs: Vec<_> = join.on().iter().map(|(_, r)| r.clone()).collect();
        let worker = build.clone();
        let scratch = super::resources::workspace(rows, exprs.len(), 2)?;
        let matches = self
            .engine
            .run_observed(
                probe.clone(),
                scratch,
                self.cancellation.0.clone(),
                Some(self.observation.clone()),
                move |_, batch, _| {
                    let (keys, valid) = evaluate_keys(&exprs, batch)?;
                    let table = worker
                        .table
                        .lock()
                        .map_err(|_| execution("join table poisoned"))?;
                    table.probe(&join_keys(&keys, &valid)).map_err(execution)
                },
            )
            .await?;
        self.observation
            .add("join_pairs", matches.probe.len() as u64);
        let mut out = Vec::new();
        let mut start = 0;
        while start < matches.probe.len() {
            let end = (start + self.batch_size).min(matches.probe.len());
            let part = JoinMatches {
                probe: matches.probe[start..end].to_vec(),
                build: matches.build[start..end].to_vec(),
            };
            let batch = CubeHashJoinExec::gather(join, &self.schema, &build.batch, &probe, &part)?;
            self.lease.workspace(batch.get_array_memory_size() as u64)?;
            out.push(self.lease.output(batch)?);
            start = end;
        }
        Ok(Some(out))
    }
}

impl ExecutionPlan for CubeHashJoinExec {
    fn name(&self) -> &'static str {
        "CubeHashJoinExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.source.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.source.children()
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.source.apply_expressions(f)
    }
    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        self.source.input_distribution_requirements()
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        self.source.maintains_input_order()
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let source = self.source.clone().replace_children(children, options)?;
        let mut rebuilt = Self::try_new(source, self.engine.clone()).map_err(execution)?;
        rebuilt.id = self.id.clone();
        Ok(Arc::new(rebuilt))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let join = self.hash_join();
        let input = join.right().execute(partition, context.clone())?;
        let observation = super::observation::Observation::cached(
            &self.observations,
            &self.metrics,
            partition,
            self.engine.profiling_mode,
            self.engine.stage_graph_limit,
            &self.id,
        );
        let state = ProbeState {
            input,
            shared: self.shared_build(),
            source: self.source.clone(),
            engine: self.engine.clone(),
            batch_size: context.session_config().batch_size().max(1),
            context,
            cancellation: CancelOnDrop(Arc::new(AtomicBool::new(false))),
            observation: observation.clone(),
            lease: self.engine.resources.stream(1)?,
            schema: self.schema(),
            done: false,
        };
        let stream = futures::stream::try_unfold(state, |mut state| async move {
            match state.step().await {
                Ok(Some(batches)) => Ok(Some((batches, state))),
                Ok(None) => {
                    state.lease.finish(false);
                    Ok(None)
                }
                Err(e) => {
                    state.lease.finish(true);
                    Err(e)
                }
            }
        })
        .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
        .try_flatten();
        Ok(observation.stream(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        ))))
    }
}

/// One build-side column as device payload words (I32/Date32/F32: one word,
/// Int64 and Decimal128 narrowed to I64: two) and dense validity.
pub(crate) fn payload_column(array: &ArrayRef) -> Result<crate::join::PayloadColumn> {
    use ::datafusion::arrow::datatypes::Float32Type;
    let valid: Vec<u32> = (0..array.len())
        .map(|i| u32::from(array.is_valid(i)))
        .collect();
    let (values, width) = match array.data_type() {
        DataType::Int32 => (
            crate::input_bytes::copy(
                array
                    .as_primitive::<Int32Type>()
                    .values()
                    .inner()
                    .as_slice(),
            ),
            1,
        ),
        DataType::Date32 => (
            crate::input_bytes::copy(
                array
                    .as_primitive::<Date32Type>()
                    .values()
                    .inner()
                    .as_slice(),
            ),
            1,
        ),
        DataType::Float32 => (
            crate::input_bytes::copy(
                array
                    .as_primitive::<Float32Type>()
                    .values()
                    .inner()
                    .as_slice(),
            ),
            1,
        ),
        DataType::Int64 => (
            crate::input_bytes::copy(
                array
                    .as_primitive::<Int64Type>()
                    .values()
                    .inner()
                    .as_slice(),
            ),
            2,
        ),
        DataType::Decimal128(..) => {
            let KeyData::I64(v) = key_data(array)? else {
                unreachable!("decimal narrows to I64")
            };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            (crate::input_bytes::copy(&bytes), 2)
        }
        other => return Err(execution(format!("unsupported join payload type {other}"))),
    };
    Ok(crate::join::PayloadColumn {
        values,
        width,
        valid,
    })
}
