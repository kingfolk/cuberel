//! Bounded SQL GROUP BY (GB2, GB4, C2): raw rows accumulate into one device
//! hash table per stream, which grows on the device up to its cap; the host
//! only merges tables spilled at the cap. Keys are Int32 expressions or
//! dictionary-coded string columns (B4). See `docs/sql-group-by.md`.
use super::{
    Unsupported,
    exec::{CancelOnDrop, Engine, execution},
    fragment::reject,
    global::{GlobalPlan, KeyOutput, Kind, merge},
};
use crate::{
    AggregateValue, DeviceGroupTable, Executor, MAX_GROUPS, arrow::ArrowBatch,
    group::MAX_GROUP_INPUT_ROWS,
};
use ::datafusion::{
    common::{Result, tree_node::TreeNodeRecursion},
    execution::TaskContext,
    physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr},
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
        PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        metrics::{ExecutionPlanMetricsSet, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{ArrayRef, Int32Array, Int64Array, RecordBatch, RecordBatchOptions};
use arrow_schema::SchemaRef;
use futures::TryStreamExt;
use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, atomic::AtomicBool},
};

type Placement<T> = std::result::Result<T, Unsupported>;

/// Smallest group capacity worth placing; smaller budgets stay on CPU.
const MIN_GROUPS: u32 = 1024;
/// Input rows gathered on the host into one device request. DataFusion
/// sources often yield 8K-row batches; one request (upload, kernels, one
/// completion wait) per 256K rows amortizes the per-request round trip.
const REQUEST_ROWS: usize = 1 << 18;
/// Rows a request leaves unused below [`REQUEST_ROWS`]: with up to this many
/// groups held, a full request still fits the initial table.
const REQUEST_SLACK: usize = 1 << 12;
/// Groups the stream's table starts with: one request's rows plus the slack.
/// The table grows on the device from here.
const INITIAL_GROUPS: u32 = REQUEST_ROWS as u32;
/// Smallest piece of a request worth accumulating before a spill: when less
/// room than this (or than the rows left) remains under the cap, the table
/// spills to the host instead of being filled in ever smaller pieces.
const MIN_PIECE: u64 = 1 << 14;

/// Exact device bytes of a table for `max_groups` groups of the plan's
/// aggregates (the layout the table itself will use).
fn table_bytes(plan: &GlobalPlan, max_groups: u32) -> Placement<u64> {
    let aggregates: Vec<_> = plan
        .specs
        .iter()
        .map(|(name, spec)| (name.as_str(), spec.clone()))
        .collect();
    crate::group::group_table_bytes(&plan.keys, &aggregates, max_groups)
        .map_err(|_| reject("aggregate", "grouped aggregates have no device layout"))
}

/// Planning-only evidence for a grouped region.
#[derive(Clone, Debug)]
pub struct GroupAggregateInspection {
    pub input_upper_bound: u64,
    pub aggregates: usize,
    pub filters: usize,
    /// Distinct groups the device table may grow to before spilling to the
    /// host.
    pub max_groups: u32,
    /// Groups the table starts with.
    pub initial_groups: u32,
    /// Device bytes reserved for the table for the whole stream: the table at
    /// its cap, plus the at most half-capacity table it last grows from.
    pub table_bytes: u64,
}

/// Device bytes the table needs at its peak when it may grow to `max_groups`
/// from `initial`: growth goes through power-of-two limits, and the last
/// rehash holds the cap's table and one of at most half its capacity.
fn peak_bytes(plan: &GlobalPlan, max_groups: u32, initial: u32) -> Placement<u64> {
    let last = table_bytes(plan, max_groups)?;
    Ok(if max_groups > initial {
        last + table_bytes(plan, max_groups.div_ceil(2).max(initial))?
    } else {
        last
    })
}

/// The largest table cap (at most the proven row bound and [`MAX_GROUPS`])
/// whose conservative peak size fits half the shared device limit and the
/// executor budget's device bytes and output rows, with its initial groups.
fn capacity(
    plan: &GlobalPlan,
    (device_limit, output_rows): (u64, u64),
) -> Placement<(u32, u32, u64)> {
    let mut groups = plan
        .inspection
        .input_upper_bound
        .clamp(1, u64::from(MAX_GROUPS))
        .min(output_rows) as u32;
    while groups >= MIN_GROUPS.min(plan.inspection.input_upper_bound.max(1) as u32) {
        let initial = groups.min(INITIAL_GROUPS);
        let bytes = peak_bytes(plan, groups, initial)?;
        if bytes <= device_limit {
            return Ok((groups, initial, bytes));
        }
        groups /= 2;
    }
    Err(reject(
        "resource_budget",
        "group table does not fit the device limits",
    ))
}

/// Per-stream device table and host spill, owned by the worker requests.
struct State {
    table: Option<DeviceGroupTable>,
    spilled: HashMap<Vec<Option<i32>>, Vec<AggregateValue>>,
    spills: u64,
}
impl State {
    /// Fold a materialized table into the host map.
    fn spill(&mut self, kinds: &[Kind]) -> Result<()> {
        let table = self.table.as_mut().expect("table");
        let groups = table.materialize().map_err(execution)?;
        for row in 0..groups.keys.len() {
            let key = groups.key(row);
            let values: Vec<AggregateValue> = groups
                .columns
                .iter()
                .map(|(_, column)| column[row].clone())
                .collect();
            match self.spilled.get_mut(&key) {
                Some(states) => merge(kinds, states, values)?,
                None => {
                    self.spilled.insert(key, values);
                }
            }
        }
        table.reset().map_err(execution)?;
        self.spills += 1;
        Ok(())
    }
}

/// GROUP BY 1-16 keys (Int32 expressions or dictionary string columns) and
/// COUNT/SUM/MIN/MAX over raw rows on the device. Emits every group at EOF,
/// in unspecified order, as one partition.
#[derive(Debug)]
pub struct CubeGroupAggregateExec {
    pub(crate) plan: Arc<GlobalPlan>,
    pub(crate) id: String,
    max_groups: u32,
    initial_groups: u32,
    table_bytes: u64,
    properties: Arc<PlanProperties>,
    engine: Arc<Engine>,
    metrics: ExecutionPlanMetricsSet,
    observations: super::observation::ObservationCache,
}
impl CubeGroupAggregateExec {
    /// Original DataFusion region, including its input subtree.
    pub fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.plan.nodes[0].clone()
    }
    pub fn inspection(&self) -> GroupAggregateInspection {
        GroupAggregateInspection {
            input_upper_bound: self.plan.inspection.input_upper_bound,
            aggregates: self.plan.kinds.len(),
            filters: self.plan.inspection.filters,
            max_groups: self.max_groups,
            initial_groups: self.initial_groups,
            table_bytes: self.table_bytes,
        }
    }
    fn limits(engine: &Engine) -> (u64, u64) {
        let budget = engine.executor.budget();
        (
            budget
                .max_device_bytes
                .min(engine.resources.limits().max_device_bytes / 2),
            budget.max_output_rows,
        )
    }
    pub(crate) fn try_new(root: Arc<dyn ExecutionPlan>, engine: Arc<Engine>) -> Placement<Self> {
        let plan = GlobalPlan::compile_with(root, true, Some(engine.dictionaries.as_ref()))?;
        let (max_groups, initial_groups, table_bytes) = capacity(&plan, Self::limits(&engine))?;
        let schema = plan.nodes[0].schema();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            plan: Arc::new(plan),
            id: "root".into(),
            max_groups,
            initial_groups,
            table_bytes,
            properties,
            engine,
            metrics: ExecutionPlanMetricsSet::new(),
            observations: Default::default(),
        })
    }

    /// Accumulate one request (at most `max_groups - 2` rows) in pieces that
    /// each fit the table's remaining room. Before a piece the table grows on
    /// the device when needed, or spills to the host when the room left under
    /// the cap is below [`MIN_PIECE`]. After each piece the local
    /// pre-aggregation plan follows the groups seen so far.
    #[allow(clippy::too_many_arguments)]
    fn run(
        plan: &GlobalPlan,
        (initial_groups, max_groups, fusion): (u32, u32, bool),
        state: &Mutex<State>,
        executor: &Executor,
        batch: &RecordBatch,
        lease: &mut super::resources::RequestLease,
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let mut state = state
            .lock()
            .map_err(|_| execution("group state poisoned"))?;
        if state.table.is_none() {
            let aggregates: Vec<_> = plan
                .specs
                .iter()
                .map(|(name, spec)| (name.as_str(), spec.clone()))
                .collect();
            let mut table = executor
                .group_table_keys(&plan.keys, &aggregates, initial_groups)
                .map_err(execution)?;
            table.set_fusion(fusion);
            state.table = Some(table);
        }
        // Conservative: every input column and evaluated program as two
        // 4-byte planes per row (values and validity). Pieces run one after
        // another, each within this estimate.
        let total = batch.num_rows();
        let programs = plan.filter_programs.len() + plan.specs.len() + 1;
        lease.device(total as u64 * 8 * (plan.columns.len() + programs) as u64 + 4096)?;
        let cap = u64::from(max_groups);
        let mut start = 0;
        while start < total {
            let remaining = (total - start) as u64;
            let table = state.table.as_mut().expect("table");
            let input_overflow = table.stats().input_rows + remaining > MAX_GROUP_INPUT_ROWS;
            // Groups after a piece <= groups now + its rows. Groups now are
            // at most the claimed slots plus the fixed ones (cached at each
            // completion) and at most the rows since the last reset.
            let mut held = table
                .groups_upper_bound()
                .map_err(execution)?
                .min(table.stats().input_rows);
            if cap.saturating_sub(held) < remaining.min(MIN_PIECE) || input_overflow {
                state.spill(&plan.kinds)?;
                observation.add("group_spills", 1);
                held = 0;
            }
            let len = remaining.min(cap - held);
            let table = state.table.as_mut().expect("table");
            let current = table.stats().max_groups;
            if held + len > u64::from(current) {
                // The smallest power-of-two limit that fits: a dense table
                // probes and caches better than one sized for the cap.
                let target = (held + len).next_power_of_two().min(cap) as u32;
                table.grow(target).map_err(execution)?;
                observation.add("group_grows", 1);
            }
            let piece = batch.slice(start, len as usize);
            Self::accumulate(plan, table, executor, &piece, observation)?;
            start += len as usize;
        }
        Ok(())
    }

    /// Upload one piece (an input batch, see [`GlobalPlan::input_batch`]),
    /// apply the filters, accumulate and complete it.
    fn accumulate(
        plan: &GlobalPlan,
        table: &mut DeviceGroupTable,
        executor: &Executor,
        batch: &RecordBatch,
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let _prepare = observation.prepare.timer();
        let arrow = ArrowBatch::try_new_with_mode(
            &plan.input_program,
            batch,
            executor.input_validity_mode(),
        )
        .map_err(execution)?;
        let host = arrow.as_batch().map_err(execution)?;
        drop(_prepare);
        let _submit = observation.upload_submit.timer();
        let resident = executor.upload(&host).map_err(execution)?;
        let fused = table.stats().fused_batches;
        // Fused (default): filters, key and arguments run in the hash kernel;
        // otherwise as a selection chain and expression kernels.
        table
            .accumulate_filtered(&resident, &plan.filter_programs, &plan.parameters)
            .map_err(execution)?;
        observation.add("group_fused_batches", table.stats().fused_batches - fused);
        drop(_submit);
        let _complete = observation.complete_export.timer();
        // Per-piece completion keeps checked-error order, caches the claim
        // count, and releases the piece's planes before its lease ends.
        table.complete().map_err(execution)?;
        table.adapt_local_plan();
        Ok(())
    }

    /// Materialize the table and merge any spills into one host map.
    fn finish(plan: &GlobalPlan, state: &Mutex<State>) -> Result<GroupRows> {
        let mut state = state
            .lock()
            .map_err(|_| execution("group state poisoned"))?;
        let spills = state.spills;
        let Some(table) = state.table.as_mut() else {
            return Ok(GroupRows {
                keys: vec![Vec::new(); plan.keys.len()],
                values: vec![Vec::new(); plan.kinds.len()],
                spills: 0,
            });
        };
        if spills == 0 {
            let groups = table.materialize().map_err(execution)?;
            let mut values = vec![Vec::with_capacity(groups.keys.len()); plan.kinds.len()];
            for (column, (_, out)) in values.iter_mut().zip(groups.columns) {
                *column = out;
            }
            let mut keys = vec![groups.keys];
            keys.extend(groups.extra_keys);
            return Ok(GroupRows {
                keys,
                values,
                spills: 0,
            });
        }
        state.spill(&plan.kinds)?;
        let spills = state.spills - 1;
        let groups = state.spilled.len();
        let mut rows = GroupRows {
            keys: vec![Vec::with_capacity(groups); plan.keys.len()],
            values: vec![Vec::with_capacity(groups); plan.kinds.len()],
            spills,
        };
        for (key, states) in state.spilled.drain() {
            for (column, key) in rows.keys.iter_mut().zip(key) {
                column.push(key);
            }
            for (column, value) in rows.values.iter_mut().zip(states) {
                column.push(value);
            }
        }
        Ok(rows)
    }

    fn output(&self, rows: &GroupRows, start: usize, end: usize) -> Result<RecordBatch> {
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(rows.len() + rows.values.len());
        for (output, keys) in self.plan.key_outputs.iter().zip(&rows.keys) {
            let keys = &keys[start..end];
            arrays.push(match output {
                KeyOutput::Int32 => Arc::new(Int32Array::from(keys.to_vec())),
                KeyOutput::Dictionary(dictionary) => dictionary.decode(keys).map_err(execution)?,
            });
        }
        for (kind, column) in self.plan.kinds.iter().zip(&rows.values) {
            let column = &column[start..end];
            let state = || execution("aggregate state type");
            arrays.push(match kind {
                Kind::Count => Arc::new(Int64Array::from(
                    column
                        .iter()
                        .map(|v| match v {
                            AggregateValue::Count(n) => i64::try_from(*n).map_err(execution),
                            _ => Err(state()),
                        })
                        .collect::<Result<Vec<_>>>()?,
                )),
                Kind::Sum => Arc::new(Int64Array::from(
                    column
                        .iter()
                        .map(|v| match v {
                            AggregateValue::I64(n) => Ok(*n),
                            _ => Err(state()),
                        })
                        .collect::<Result<Vec<_>>>()?,
                )),
                Kind::Min | Kind::Max => Arc::new(Int32Array::from(
                    column
                        .iter()
                        .map(|v| match v {
                            AggregateValue::I32(n) => Ok(*n),
                            _ => Err(state()),
                        })
                        .collect::<Result<Vec<_>>>()?,
                )),
            });
        }
        RecordBatch::try_new(self.plan.nodes[0].schema(), arrays).map_err(execution)
    }
}

/// Completed groups, column-major, in unspecified order.
struct GroupRows {
    /// One column per key.
    keys: Vec<Vec<Option<i32>>>,
    values: Vec<Vec<AggregateValue>>,
    spills: u64,
}
impl GroupRows {
    fn len(&self) -> usize {
        self.keys.first().map_or(0, Vec::len)
    }
}

impl DisplayAs for CubeGroupAggregateExec {
    fn fmt_as(&self, _kind: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CubeGroupAggregateExec: keys={}, string_keys={}, aggregates={}, filters={}, input_upper_bound={}, max_groups={}, initial_groups={}, table_bytes={}, local_preaggregation={}, fusion={}, merge=device_table+device_grow+host_spill, partitions=1, semantic_profile=df55-i32-v1, fragment_id={}, device={}",
            self.plan.keys.len(),
            self.plan
                .key_outputs
                .iter()
                .filter(|k| matches!(k, KeyOutput::Dictionary(_)))
                .count(),
            self.plan.kinds.len(),
            self.plan.inspection.filters,
            self.plan.inspection.input_upper_bound,
            self.max_groups,
            self.initial_groups,
            self.table_bytes,
            if self.engine.executor.client.name() == "cpu" {
                "off"
            } else {
                "adaptive"
            },
            if self.engine.group_fusion {
                "hash_kernel"
            } else {
                "off"
            },
            self.id,
            self.engine.executor.client.name(),
        )
    }
}

impl ExecutionPlan for CubeGroupAggregateExec {
    fn name(&self) -> &'static str {
        "CubeGroupAggregateExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.plan.input]
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for root in &self.plan.roots {
            if f(root)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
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
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 || children[0].schema() != self.plan.input.schema() {
            return Err(execution("group aggregate replacement child schema/arity"));
        }
        let mut root = children[0].clone();
        for node in self.plan.nodes.iter().rev() {
            root = node.clone().replace_children(
                vec![root],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
        }
        let mut rebuilt = Self::try_new(root, self.engine.clone()).map_err(execution)?;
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
        if partition != 0 {
            return Err(execution("grouped aggregate requires partition 0"));
        }
        let batch_size = context.session_config().batch_size().max(1);
        let mut input = self.plan.input.execute(0, context)?;
        let exec = Arc::new(Self {
            plan: self.plan.clone(),
            id: self.id.clone(),
            max_groups: self.max_groups,
            initial_groups: self.initial_groups,
            table_bytes: self.table_bytes,
            properties: self.properties.clone(),
            engine: self.engine.clone(),
            metrics: self.metrics.clone(),
            observations: Default::default(),
        });
        let engine = self.engine.clone();
        let cancellation = CancelOnDrop(Arc::new(AtomicBool::new(false)));
        let observation = super::observation::Observation::cached(
            &self.observations,
            &self.metrics,
            0,
            self.engine.profiling_mode,
            self.engine.stage_graph_limit,
            &self.id,
        );
        let stream_observation = observation.clone();
        let fragment_id = self.id.clone();
        let stream = futures::stream::once(async move {
            let context = |e| {
                ::datafusion::common::DataFusionError::Context(
                    format!("Cuberel fragment={fragment_id} partition=0"),
                    Box::new(e),
                )
            };
            let mut lease = engine
                .resources
                .stream(exec.plan.kinds.len() + 1)
                .map_err(context)?;
            let result = async {
                lease.device(exec.table_bytes)?;
                let state = Arc::new(Mutex::new(State {
                    table: None,
                    spilled: HashMap::new(),
                    spills: 0,
                }));
                // Slices keep every request within the table's cap, and leave
                // the initial table room for `REQUEST_SLACK` groups already
                // held, so low and mid cardinalities never grow it.
                let slice = (exec.max_groups as usize)
                    .saturating_sub(2)
                    .clamp(1, REQUEST_ROWS - REQUEST_SLACK);
                let misses = exec.plan.dictionary_misses();
                let mut seen = 0_u64;
                let mut pending: Vec<RecordBatch> = Vec::new();
                let mut pending_rows = 0;
                loop {
                    let next = input.try_next().await?;
                    if let Some(batch) = &next {
                        stream_observation.input(batch.num_rows());
                        seen = seen
                            .checked_add(batch.num_rows() as u64)
                            .ok_or_else(|| execution("input count overflow"))?;
                        if seen > exec.plan.inspection.input_upper_bound {
                            return Err(execution("input violated proven aggregate row bound"));
                        }
                        if batch.num_rows() != 0 {
                            pending_rows += batch.num_rows();
                            // Project and dictionary-encode before any
                            // concatenation, which would hide the snapshot
                            // arrays the codes are cached for.
                            pending.push(exec.plan.input_batch(batch)?);
                        }
                    }
                    if pending_rows < slice && next.is_some() {
                        continue;
                    }
                    let batch = match pending.len() {
                        1 => pending.pop().expect("one batch"),
                        _ => concat_input(&exec.plan.input_schema, &pending)?,
                    };
                    pending.clear();
                    pending_rows = 0;
                    let mut start = 0;
                    while start < batch.num_rows() {
                        let len = slice.min(batch.num_rows() - start);
                        if len < slice && next.is_some() {
                            // A partial slice waits for more input rather
                            // than becoming its own small request.
                            pending.push(batch.slice(start, len));
                            pending_rows = len;
                            break;
                        }
                        let part = batch.slice(start, len);
                        start += len;
                        let scratch = super::resources::aggregate_workspace(
                            len,
                            exec.plan.columns.len(),
                            exec.plan.kinds.len() + 1,
                        )?;
                        let worker = exec.clone();
                        let worker_state = state.clone();
                        let worker_observation = stream_observation.clone();
                        engine
                            .run_observed(
                                part,
                                scratch,
                                cancellation.0.clone(),
                                Some(stream_observation.clone()),
                                move |executor, batch, lease| {
                                    Self::run(
                                        &worker.plan,
                                        (
                                            worker.initial_groups,
                                            worker.max_groups,
                                            worker.engine.group_fusion,
                                        ),
                                        &worker_state,
                                        executor,
                                        batch,
                                        lease,
                                        &worker_observation,
                                    )
                                },
                            )
                            .await?;
                    }
                    if next.is_none() {
                        break;
                    }
                }
                let worker = exec.clone();
                let worker_state = state.clone();
                let empty = RecordBatch::new_empty(exec.plan.input_schema.clone());
                let rows = engine
                    .run_observed(
                        empty,
                        0,
                        cancellation.0.clone(),
                        Some(stream_observation.clone()),
                        move |_, _, _| Self::finish(&worker.plan, &worker_state),
                    )
                    .await?;
                stream_observation.add("group_spills", rows.spills);
                stream_observation.add(
                    "dictionary_misses",
                    exec.plan.dictionary_misses().saturating_sub(misses),
                );
                stream_observation.add("output_groups", rows.len() as u64);
                let mut batches = Vec::new();
                let mut start = 0;
                while start < rows.len() {
                    let end = (start + batch_size).min(rows.len());
                    let batch = exec.output(&rows, start, end)?;
                    lease.workspace(batch.get_array_memory_size() as u64)?;
                    batches.push(lease.output(batch)?);
                    start = end;
                }
                Ok(batches)
            }
            .await;
            lease.finish(result.is_err());
            result
        });
        let stream = futures::TryStreamExt::map_ok(stream, |batches| {
            futures::stream::iter(batches.into_iter().map(Ok))
        })
        .try_flatten();
        Ok(observation.stream(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        ))))
    }
}

/// Concatenate input batches (which may have no columns).
fn concat_input(schema: &SchemaRef, batches: &[RecordBatch]) -> Result<RecordBatch> {
    if schema.fields().is_empty() {
        let rows = batches.iter().map(RecordBatch::num_rows).sum();
        return RecordBatch::try_new_with_options(
            schema.clone(),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution);
    }
    ::datafusion::arrow::compute::concat_batches(schema, batches).map_err(execution)
}
