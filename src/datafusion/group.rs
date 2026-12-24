//! Bounded SQL GROUP BY (GB2, GB4, C2): raw rows accumulate into one device
//! hash table per stream, which grows on the device up to its cap; the host
//! only merges tables spilled at the cap. Keys are Int32 expressions,
//! dictionary-coded string columns (B4, through joins and filters: G2), and
//! Date32 / Int64 / decimal columns as one or two I32 words (G2). See
//! `docs/design/sql-group-by.md` and `docs/experiments/tpch-g2-group-keys.md`.
use super::task::Task;
use super::{
    Unsupported,
    exec::{CancelOnDrop, Engine, execution},
    fragment::reject,
    global::{GlobalPlan, KeyOutput, Kind, Prune, Snapshot, merge_one},
    input_cache::{InputCache, Pinned, StreamKey, WindowCache},
    nested::NestedPlan,
};
use crate::{
    AggregateValue, DeviceBatch, DeviceGroupTable, Executor, MAX_GROUPS, arrow::ArrowBatch,
    group::MAX_GROUP_INPUT_ROWS,
};
use ::datafusion::{
    common::{Result, tree_node::TreeNodeRecursion},
    execution::TaskContext,
    physical_expr::{Partitioning, PhysicalExpr},
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
        ExecutionPlanProperties, PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        metrics::{ExecutionPlanMetricsSet, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::Schema as ArrowSchema;
use futures::TryStreamExt;
use std::{
    collections::{HashMap, VecDeque},
    fmt,
    ops::Range,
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
/// Batches a table may hold uncompleted (see
/// [`CubeGroupAggregateExec::accumulate_resident`] and
/// [`CubeGroupAggregateExec::accumulate`]).
const MAX_DEFERRED: usize = 64;
/// Uploads a stream may keep on the device while their work runs (see
/// [`CubeGroupAggregateExec::accumulate`]); the oldest is retired first.
const MAX_DEFERRED_UPLOADS: usize = 8;
/// Slots of the aggregate below that one request reads, at most.
const SLOT_ROWS: u32 = 1 << 20;
/// Fewer are not worth a request when more slots are left: the groups then go
/// through the host.
const MIN_SLOT_ROWS: u32 = 1 << 16;

/// An uploaded request left uncompleted: the table retains its inputs until
/// it is retired.
struct DeferredUpload {
    /// The table's `fused_batches` after its submission.
    through: u64,
    /// `sync_buffers` of its inputs, taken right after the submission: it
    /// waits for that work only, then checks the inputs.
    done: cubecl::future::DynFut<std::result::Result<(), cubecl::server::ServerError>>,
    /// Its device bytes, moved off the request lease.
    hold: super::resources::DeviceHold,
}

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

/// Conservative device bytes of a request: every input column and evaluated
/// program as two 4-byte planes per row (values and validity).
fn request_bytes(plan: &GlobalPlan, predicates: usize, rows: u64) -> u64 {
    let programs = predicates + plan.specs.len() + 1;
    rows * 12 * (plan.columns.len() + programs) as u64 + 4096
}

/// Whether the device can accumulate the plan's rows that pass `predicates`.
fn accumulates_on(
    plan: &GlobalPlan,
    predicates: &[crate::KernelProgram],
    executor: &crate::Executor,
) -> bool {
    let aggregates: Vec<_> = plan
        .specs
        .iter()
        .map(|(name, spec)| (name.as_str(), spec.clone()))
        .collect();
    crate::group::accumulates_on(executor, &plan.keys, &aggregates, predicates)
}

/// Planning-only evidence for a grouped region.
#[derive(Clone, Debug)]
pub struct GroupAggregateInspection {
    pub input_upper_bound: u64,
    /// Proven upper bound on the groups: the input row bound, or the product
    /// of the keys' domains (proven value ranges and dictionaries, plus NULL)
    /// when smaller. A one-word key's table is sized for it.
    pub groups_upper_bound: u64,
    pub aggregates: usize,
    pub filters: usize,
    /// Distinct groups the device table may grow to before spilling to the
    /// host.
    pub max_groups: u32,
    /// Groups the table starts with.
    pub initial_groups: u32,
    /// Device bytes of the table at its peak: the table at its cap, plus the
    /// at most half-capacity table it last grows from. Reserved as it grows.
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
        .claim_bound()
        .clamp(1, u64::from(MAX_GROUPS))
        .min(output_rows) as u32;
    while groups >= MIN_GROUPS.min(plan.claim_bound().max(1) as u32) {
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

/// The stream's one request in flight. Dropping the stream aborts the task
/// awaiting it (the worker sees the stream's cancellation).
struct InFlight(Option<Task<()>>);
impl InFlight {
    /// Wait for the request in flight, if any, and return its outcome.
    async fn wait(&mut self) -> Result<()> {
        match self.0.take() {
            Some(task) => task.outcome().await,
            None => Ok(()),
        }
    }
}

/// Per-stream device table and host spill, owned by the worker requests.
struct State {
    table: Option<DeviceGroupTable>,
    spilled: Spilled,
    spills: u64,
    /// The table's device bytes: its initial size, raised before each grow
    /// to the grow's peak (old and new tables).
    hold: super::resources::DeviceHold,
    /// The upload of the last request asked to be retained (an input cache
    /// miss), when it was accumulated whole.
    uploaded: Option<DeviceBatch>,
    /// Uploads left uncompleted, oldest first; at most
    /// [`MAX_DEFERRED_UPLOADS`]. Emptied whenever the table completes.
    deferred: VecDeque<DeferredUpload>,
}
impl State {
    /// Wait for the oldest deferred upload's work and stop retaining its
    /// inputs (its errors stay pending), releasing its bytes.
    async fn retire_oldest(&mut self) -> Result<bool> {
        let Some(upload) = self.deferred.pop_front() else {
            return Ok(false);
        };
        upload.done.await.map_err(execution)?;
        if let Some(table) = self.table.as_mut() {
            table.release_inputs(upload.through);
        }
        drop(upload.hold);
        Ok(true)
    }
}

/// Held by a worker request while it waits for the device; never contended.
type StateLock = futures::lock::Mutex<State>;

/// How one request's rows reach the device.
enum Source {
    /// Upload the request batch; `retain` keeps the upload for the input
    /// cache.
    Host { retain: bool },
    /// A resident upload of snapshot rows `start..` (an input cache hit). The
    /// request batch then has no columns; the snapshot gives the rows again
    /// should the request have to be split into pieces.
    Resident {
        batch: DeviceBatch,
        snapshot: Arc<Snapshot>,
        start: usize,
    },
    /// Slots of the aggregate below, see [`NestedPlan`]. They cannot be
    /// split: the table has room for all of their groups.
    Slots {
        table: Arc<Slots>,
        range: Range<u32>,
        nested: Arc<NestedPlan>,
    },
}

/// The table of an aggregate that has read its input, for another one that
/// reads the groups there.
pub(crate) struct Slots {
    state: Arc<StateLock>,
    count: u32,
}
impl Slots {
    /// The slots, `most` at once or fewer, that a request of `plan` reads when
    /// it leaves `reserve` of the free device memory. `None` without room.
    pub(crate) fn request_rows(
        &self,
        engine: &Engine,
        (plan, predicates): (&GlobalPlan, usize),
        most: u32,
        reserve: u64,
    ) -> Option<u32> {
        let free = engine.resources.headroom().device_bytes;
        let free = free.min(engine.executor.budget().max_device_bytes);
        let free = free.saturating_sub(reserve);
        let slots = (self.count - 2).next_power_of_two();
        let mut rows = most.min(slots);
        while request_bytes(plan, predicates, u64::from(rows) + 2) > free {
            rows /= 2;
            if rows < MIN_SLOT_ROWS {
                return None;
            }
        }
        Some(rows)
    }
    /// All slots, in ranges of `rows` but for the last one.
    pub(crate) fn ranges(&self, rows: u32) -> impl Iterator<Item = Range<u32>> + use<> {
        // The last range takes the two fixed slots as well.
        let count = self.count;
        let last = (count.saturating_sub(3)) / rows;
        (0..=last).map(move |i| i * rows..if i == last { count } else { (i + 1) * rows })
    }
    /// The slots of `range` as rows, see [`DeviceGroupTable::slots`].
    pub(crate) async fn rows(
        &self,
        range: &Range<u32>,
        present: &str,
        columns: &[crate::group::SlotColumn],
    ) -> Result<DeviceBatch> {
        let state = self.state.lock().await;
        let table = state.table.as_ref().ok_or_else(|| execution("no slots"))?;
        table.slots(range, present, columns).map_err(execution)
    }
}

/// The first `len` rows of `parts`, slicing (not copying) the batch that
/// straddles the boundary and leaving its rest at the front.
fn take_rows(parts: &mut VecDeque<RecordBatch>, mut len: usize) -> Vec<RecordBatch> {
    let mut out = Vec::new();
    while len > 0 {
        let front = parts.pop_front().expect("rows to take");
        if front.num_rows() <= len {
            len -= front.num_rows();
            out.push(front);
        } else {
            out.push(front.slice(0, len));
            parts.push_front(front.slice(len, front.num_rows() - len));
            len = 0;
        }
    }
    out
}
impl State {
    /// Fold a materialized table into the host map.
    async fn spill(&mut self, kinds: &[Kind]) -> Result<()> {
        let table = self.table.as_mut().expect("table");
        let groups = table.materialize_async().await.map_err(execution)?;
        self.spilled.fold(kinds, groups)?;
        table.reset_async().await.map_err(execution)?;
        self.spills += 1;
        Ok(())
    }
}

/// Groups spilled to the host, as columns: one per key word and one per
/// aggregate state, indexed by key. Keys of up to three words are packed
/// into a `u128` (33 bits a word: validity and value) with a multiplicative
/// hash; wider keys use their words.
struct Spilled {
    packed: HashMap<u128, u32, BuildMix>,
    wide: HashMap<Vec<Option<i32>>, u32>,
    keys: Vec<Vec<Option<i32>>>,
    values: Vec<Vec<AggregateValue>>,
}
impl Spilled {
    fn new(words: usize, aggregates: usize) -> Self {
        Self {
            packed: HashMap::default(),
            wide: HashMap::new(),
            keys: vec![Vec::new(); words],
            values: vec![Vec::new(); aggregates],
        }
    }
    fn len(&self) -> usize {
        self.keys.first().map_or(0, Vec::len)
    }
    /// Merge a materialized table into the spilled groups.
    fn fold(&mut self, kinds: &[Kind], groups: crate::GroupedResult) -> Result<()> {
        let mut words = vec![groups.keys];
        words.extend(groups.extra_keys);
        if words.len() != self.keys.len() || groups.columns.len() != self.values.len() {
            return Err(execution("spilled group width"));
        }
        let mut columns: Vec<_> = groups
            .columns
            .into_iter()
            .map(|(_, column)| column.into_iter())
            .collect();
        let packs = words.len() <= 3;
        let mut wide = Vec::new();
        for row in 0..words[0].len() {
            let next = self.len() as u32;
            let slot = if packs {
                let key = words.iter().fold(0u128, |key, column| {
                    let word = column[row].map_or(0, |v| (1u64 << 32) | u64::from(v as u32));
                    (key << 33) | u128::from(word)
                });
                *self.packed.entry(key).or_insert(next)
            } else {
                wide.clear();
                wide.extend(words.iter().map(|column| column[row]));
                match self.wide.get(&wide) {
                    Some(&slot) => slot,
                    None => {
                        self.wide.insert(wide.clone(), next);
                        next
                    }
                }
            };
            if slot == next {
                for (out, column) in self.keys.iter_mut().zip(&words) {
                    out.push(column[row]);
                }
                for (out, column) in self.values.iter_mut().zip(&mut columns) {
                    out.push(
                        column
                            .next()
                            .ok_or_else(|| execution("spilled group column"))?,
                    );
                }
            } else {
                for ((kind, out), column) in kinds.iter().zip(&mut self.values).zip(&mut columns) {
                    let value = column
                        .next()
                        .ok_or_else(|| execution("spilled group column"))?;
                    merge_one(kind, &mut out[slot as usize], value)?;
                }
            }
        }
        Ok(())
    }
}

/// Hasher for packed spill keys: a multiply-xorshift of the key's words.
#[derive(Clone, Copy, Default)]
struct BuildMix;
impl std::hash::BuildHasher for BuildMix {
    type Hasher = Mix;
    fn build_hasher(&self) -> Mix {
        Mix(0)
    }
}
struct Mix(u64);
impl std::hash::Hasher for Mix {
    fn finish(&self) -> u64 {
        let x = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^ (x >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x100_0000_01B3);
        }
    }
    fn write_u128(&mut self, v: u128) {
        let mixed = (v as u64) ^ ((v >> 64) as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        self.0 = (self.0 ^ mixed).rotate_left(23);
    }
}

/// Name of the device-only match column of a fused lookup.
const MATCHED: &str = "__cuberel_join_matched";

/// A fused lookup (TPC-H D2): the region's input is a device inner join whose
/// build keys are proven unique, so each probe row matches at most once, or
/// a right semi/anti join (D3), which only asks whether a match exists. The
/// aggregate then reads probe batches directly; per request the probe keys
/// are matched on the device and the build columns the aggregate reads are
/// gathered on the device into probe-aligned planes. The pairs never come
/// back to the host. A match flag, as a nullable column, is the first
/// predicate.
pub(crate) struct LookupPlan {
    join: Arc<dyn ExecutionPlan>,
    /// Program column name and probe column, for probe-side inputs.
    probe: Vec<(String, usize)>,
    /// Program column name, build column, device type and nullability, for
    /// build-side inputs.
    build: Vec<(String, usize, crate::DataType, bool)>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    /// The match predicate, then the plan's filters.
    predicates: Vec<crate::KernelProgram>,
}
impl LookupPlan {
    fn binds_on(&self, plan: &GlobalPlan, executor: &crate::Executor) -> bool {
        crate::join::gathers_on(executor, self.keys.len(), self.build.len())
            && accumulates_on(plan, &self.predicates, executor)
    }
}
impl fmt::Debug for LookupPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LookupPlan(probe={}, build={})",
            self.probe.len(),
            self.build.len()
        )
    }
}

fn lookup_plan(plan: &GlobalPlan) -> Option<LookupPlan> {
    use ::datafusion::common::JoinType;
    // Probe rows are uploaded as they are: no dictionary encoding.
    if !plan.dictionaries.is_empty() {
        return None;
    }
    let exec = plan.input.downcast_ref::<super::join::CubeHashJoinExec>()?;
    let join = exec.hash_join();
    if join.filter().is_some() {
        return None;
    }
    if ::datafusion::physical_plan::ExecutionPlanProperties::output_partitioning(join.right())
        .partition_count()
        != 1
    {
        return None;
    }
    let anti = match join.join_type() {
        JoinType::Inner => {
            let keys = super::lineage::key_columns(join, true)?;
            if !super::lineage::unique(join.left(), &keys, 0) {
                return None;
            }
            false
        }
        // Existence only: the first match decides, duplicates are harmless.
        JoinType::RightSemi => false,
        JoinType::RightAnti => true,
        _ => return None,
    };
    let origins = super::lineage::join_origins(join);
    let mut probe = Vec::new();
    let mut build = Vec::new();
    for (pos, &c) in plan.columns.iter().enumerate() {
        let field = plan.input_schema.field(pos);
        match origins[c] {
            super::lineage::Origin::Right(i) => probe.push((field.name().clone(), i)),
            super::lineage::Origin::Left(i) => {
                // Build payloads are gathered in their input type; a column
                // the plan narrows (an Int64 proven to fit Int32) is bound
                // narrower than the payload.
                if plan.device_schema.field(pos).data_type() != field.data_type() {
                    return None;
                }
                let ty = super::capability::device_type(field.data_type()).ok()?;
                build.push((field.name().clone(), i, ty, field.is_nullable()));
            }
            super::lineage::Origin::Mark => return None,
        }
    }
    // A filtered dimension used only for membership (Q11). Fusing the
    // lookup here would force the lower join to materialize every pair and
    // upload every aggregate argument before applying the match flag.
    if *join.join_type() == JoinType::Inner
        && build.is_empty()
        && join
            .left()
            .downcast_ref::<super::CubeExec>()
            .is_some_and(|f| f.fragment_filters() > 0)
        && exec.probes_build_origin()
    {
        return None;
    }
    let schema = crate::Schema::from_fields(
        &[crate::Field::new(MATCHED, crate::DataType::I32).with_nullable(true)],
        &[],
    )
    .ok()?;
    let matched = if anti {
        crate::col(MATCHED).is_null()
    } else {
        !crate::col(MATCHED).is_null()
    };
    let matched = crate::prepare(&matched, &schema).ok()?;
    let mut predicates = vec![matched];
    predicates.extend(plan.filter_programs.iter().cloned());
    Some(LookupPlan {
        join: plan.input.clone(),
        probe,
        build,
        keys: join.on().iter().map(|(_, r)| r.clone()).collect(),
        predicates,
    })
}

/// A fused lookup's build for one stream, and its payload once uploaded.
struct JoinRuntime {
    plan: Arc<LookupPlan>,
    build: Arc<super::join::Build>,
    payload: Mutex<Option<crate::join::BuildPayload>>,
    /// Device bytes of the payload columns.
    payload_bytes: u64,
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
    lookup: Option<Arc<LookupPlan>>,
    nested: Option<Arc<NestedPlan>>,
    borrowed: super::exec::Borrowed,
    /// The placement estimate, when a cost model placed it.
    pub(crate) cost: Option<super::cost::CostEstimate>,
}
impl CubeGroupAggregateExec {
    /// Original DataFusion region, including its input subtree.
    pub fn source_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.plan.nodes[0].clone()
    }
    pub fn inspection(&self) -> GroupAggregateInspection {
        GroupAggregateInspection {
            input_upper_bound: self.plan.inspection.input_upper_bound,
            groups_upper_bound: self.plan.groups_upper_bound,
            aggregates: self.plan.kinds.len(),
            filters: self.plan.inspection.filters,
            max_groups: self.max_groups,
            initial_groups: self.initial_groups,
            table_bytes: self.table_bytes,
        }
    }
    /// Whether the region reads its join's probe rows and looks them up
    /// itself ([`LookupPlan`]).
    pub(crate) fn fused_lookup(&self) -> bool {
        self.lookup.is_some()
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
    /// `prune` applies to initial placement only.
    pub(crate) fn try_new(
        root: Arc<dyn ExecutionPlan>,
        engine: Arc<Engine>,
        prune: Prune<'_>,
    ) -> Placement<Self> {
        let prune = Prune {
            device: Some(&engine.executor),
            ..prune
        };
        let plan = GlobalPlan::compile_for(root, true, Some(engine.dictionaries.as_ref()), prune)?;
        if !accumulates_on(&plan, &plan.filter_programs, &engine.executor) {
            return Err(super::fragment::too_many_buffers());
        }
        let (max_groups, initial_groups, table_bytes) = capacity(&plan, Self::limits(&engine))?;
        // The same rows in another order: a sort above may rely on two columns
        // being equal, or on one being constant.
        let mut equivalences = plan.nodes[0].equivalence_properties().clone();
        equivalences.clear_orderings();
        equivalences.clear_per_partition_constants();
        let properties = Arc::new(PlanProperties::new(
            equivalences,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        let lookup = lookup_plan(&plan)
            .filter(|lookup| lookup.binds_on(&plan, &engine.executor))
            .map(Arc::new);
        let nested = NestedPlan::new(&plan)
            .filter(|nested| {
                plan.claim_bound() <= u64::from(max_groups)
                    && accumulates_on(&plan, &nested.predicates, &engine.executor)
            })
            .map(Arc::new);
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
            lookup,
            nested,
            borrowed: Default::default(),
            cost: None,
        })
    }

    /// One stream with one request of up to [`REQUEST_ROWS`] rows in flight.
    pub(crate) fn admission(&self) -> super::exec::Admission {
        let rows = self
            .plan
            .inspection
            .input_upper_bound
            .min(REQUEST_ROWS as u64) as usize;
        super::exec::Admission {
            streams: 1,
            host_bytes: super::resources::aggregate_workspace(
                rows,
                self.plan.columns.len(),
                self.plan.kinds.len() + 1,
            )
            .unwrap_or(u64::MAX),
        }
    }

    /// Accumulate one request (sliced so its groups fit the cap) in pieces that
    /// each fit the table's remaining room. Before a piece the table grows on
    /// the device when needed, or spills to the host when the room left under
    /// the cap is below [`MIN_PIECE`]. After each piece the local
    /// pre-aggregation plan follows the groups seen so far.
    #[allow(clippy::too_many_arguments)]
    async fn run(
        plan: &GlobalPlan,
        (initial_groups, max_groups, fusion): (u32, u32, bool),
        state: &StateLock,
        executor: &Executor,
        batch: &RecordBatch,
        source: &Source,
        lease: &mut super::resources::RequestLease,
        observation: &super::observation::Observation,
        runtime: Option<&JoinRuntime>,
    ) -> Result<()> {
        // A resident request gathered again because it is split into pieces.
        let mut gathered: Option<RecordBatch> = None;
        let mut state = state.lock().await;
        let state = &mut *state;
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
        // Pieces run one after another, each within this estimate.
        let total = batch.num_rows();
        // A fused lookup also holds its payload, the probe keys, the first
        // match plane and the gathered planes (at most three words per row
        // and column, plus the flag).
        let lookup_bytes = runtime.map_or(0, |r| {
            r.payload_bytes + total as u64 * 4 * (3 * r.plan.build.len() as u64 + 6)
        });
        let predicates = plan.filter_programs.len();
        lease.device(request_bytes(plan, predicates, total as u64) + lookup_bytes)?;
        let mut cap = u64::from(max_groups);
        // Slots claimed after a piece of `len` rows when at most `held` are:
        // at most one more per row, and never more than the claim bound.
        let bound = plan.claim_bound();
        let after = |held: u64, len: u64| held.saturating_add(len).min(bound);
        // The longest piece whose groups fit `cap`: all of it when the bound
        // fits, else the room left.
        let fit = |cap: u64, held: u64, remaining: u64| {
            if bound <= cap {
                remaining
            } else {
                remaining.min(cap - held)
            }
        };
        let mut start = 0;
        while start < total {
            let remaining = (total - start) as u64;
            let table = state.table.as_mut().expect("table");
            let input_overflow = table.stats().input_rows + remaining > MAX_GROUP_INPUT_ROWS;
            // When every claim the plan can make fits both the cap and the
            // table, no piece spills or grows, so the groups held need not be
            // read (and pending resident batches stay uncompleted).
            let fits = bound <= cap && bound <= u64::from(table.stats().max_groups);
            // Otherwise groups now are at most the claimed slots plus the
            // fixed ones (cached at each completion) and at most the rows
            // since the last reset.
            let mut held = if fits {
                bound
            } else {
                table
                    .groups_upper_bound_async()
                    .await
                    .map_err(execution)?
                    .min(table.stats().input_rows)
            };
            if after(held, remaining.min(MIN_PIECE)) > cap || input_overflow {
                state.spill(&plan.kinds).await?;
                observation.add("group_spills", 1);
                held = 0;
            }
            let mut len = fit(cap, held, remaining);
            let current = state.table.as_ref().expect("table").stats().max_groups;
            if after(held, len) > u64::from(current) {
                // The smallest power-of-two limit that fits: a dense table
                // probes and caches better than one sized for the cap.
                let target = after(held, len).next_power_of_two().min(cap) as u32;
                let peak = table_bytes(plan, target)
                    .and_then(|t| Ok(t + table_bytes(plan, current)?))
                    .map_err(execution)?;
                if state.hold.reserve(peak).is_ok() {
                    let table = state.table.as_mut().expect("table");
                    table.grow_async(target).await.map_err(execution)?;
                    observation.add("group_grows", 1);
                } else {
                    // Other streams hold the device memory: keep this
                    // table's size and spill to the host when it fills.
                    observation.add("group_grows_denied", 1);
                    cap = u64::from(current);
                    if after(held, remaining.min(MIN_PIECE)) > cap {
                        state.spill(&plan.kinds).await?;
                        observation.add("group_spills", 1);
                        held = 0;
                    }
                    len = fit(cap, held, remaining);
                }
            }
            let whole = start == 0 && len as usize == total;
            let table = state.table.as_mut().expect("table");
            match (runtime, source) {
                (Some(runtime), _) => {
                    let piece = batch.slice(start, len as usize);
                    Self::accumulate_joined(plan, table, executor, &piece, runtime, observation)
                        .await?
                }
                (None, Source::Resident { batch: device, .. }) if whole => {
                    let defer = fits && !input_overflow;
                    Self::accumulate_resident(
                        (plan, &plan.filter_programs),
                        table,
                        executor,
                        device,
                        total,
                        defer,
                        observation,
                    )
                    .await?
                }
                (
                    None,
                    Source::Slots {
                        table: below,
                        range,
                        nested,
                    },
                ) if whole => {
                    let submit = observation.upload_submit.timer();
                    let device = nested.rows(below, range).await?;
                    let fused = table.stats().fused_batches;
                    let predicates = &nested.predicates;
                    Self::submit((plan, predicates), table, &device, observation)?;
                    drop(submit);
                    Self::defer(state, executor, &device, (fits, fused), observation).await?;
                }
                (None, Source::Slots { .. }) => return Err(execution("split groups")),
                (
                    None,
                    Source::Resident {
                        snapshot,
                        start: from,
                        ..
                    },
                ) => {
                    if gathered.is_none() {
                        gathered = Some(plan.snapshot_request(snapshot, *from, total)?);
                    }
                    let piece = gathered
                        .as_ref()
                        .expect("gathered")
                        .slice(start, len as usize);
                    let defer = fits && !input_overflow;
                    Self::accumulate(plan, state, executor, &piece, defer, observation).await?;
                }
                (None, Source::Host { retain }) => {
                    let piece = batch.slice(start, len as usize);
                    let defer = fits && !input_overflow;
                    let uploaded =
                        Self::accumulate(plan, state, executor, &piece, defer, observation).await?;
                    if *retain && whole {
                        state.uploaded = Some(uploaded);
                    }
                }
            }
            // A completion synchronized every deferred upload.
            if state
                .table
                .as_ref()
                .is_some_and(|t| t.pending_batches() == 0)
            {
                state.deferred.clear();
            }
            start += len as usize;
        }
        Ok(())
    }

    /// Upload one piece (an input batch, see [`GlobalPlan::input_batch`]),
    /// apply the filters, accumulate and complete it. Returns the upload.
    ///
    /// With `defer` (no claim can exceed the table or the cap), a fused
    /// submission is left uncompleted, as in [`Self::accumulate_resident`],
    /// while the stream can hold its upload's bytes: they move off the
    /// request lease to a hold of their own, and the table retains the
    /// upload. At most [`MAX_DEFERRED_UPLOADS`] are kept; to make room (for
    /// the count, or for the bytes) the oldest is retired: its own work is
    /// waited for, not the stream's, and its inputs and bytes are released.
    /// Its errors are checked at the next completion, in row order. Without
    /// this, every uncached request waited for its own work, so host and
    /// device never overlapped (see `docs/experiments/gpudb-roadmap.md`, 8a).
    async fn accumulate(
        plan: &GlobalPlan,
        state: &mut State,
        executor: &Executor,
        batch: &RecordBatch,
        defer: bool,
        observation: &super::observation::Observation,
    ) -> Result<DeviceBatch> {
        let table = state.table.as_mut().expect("table");
        let _prepare = observation.prepare.timer();
        let batch = &plan.store_columns(batch.clone())?;
        let arrow = ArrowBatch::try_new_with_mode(
            &plan.input_program,
            batch,
            executor.input_validity_mode(),
        )
        .map_err(execution)?;
        let host = arrow.as_batch().map_err(execution)?;
        drop(_prepare);
        // Profiling Device only: one GPU window per nonempty piece, over the
        // work its upload and submission commit. Closing it waits for nothing;
        // the stream reads it when it ends.
        let device_window =
            crate::profiling::DeviceWindow::begin(&executor.client, batch.num_rows() != 0);
        let submit = observation.upload_submit.timer();
        let resident = executor.upload(&host).map_err(execution)?;
        let fused = table.stats().fused_batches;
        Self::submit((plan, &plan.filter_programs), table, &resident, observation)?;
        drop(submit);
        if let Some(window) = device_window {
            window.finish();
        }
        Self::defer(state, executor, &resident, (defer, fused), observation).await?;
        Ok(resident)
    }

    /// Completes the submission of `resident`, or leaves it uncompleted when
    /// `defer` allows it; see [`Self::accumulate`]. The table had `fused`
    /// batches before it.
    async fn defer(
        state: &mut State,
        executor: &Executor,
        resident: &DeviceBatch,
        (defer, fused): (bool, u64),
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let table = state.table.as_mut().expect("table");
        let through = table.stats().fused_batches;
        if defer
            && through > fused
            && table.pending_batches() < MAX_DEFERRED
            && let Ok(bytes) = resident.logical_bytes()
        {
            let mut hold = state.hold.sibling();
            loop {
                if state.deferred.len() < MAX_DEFERRED_UPLOADS && hold.reserve(bytes).is_ok() {
                    let done = executor.client.sync_buffers(resident.handles().iter());
                    state.deferred.push_back(DeferredUpload {
                        through,
                        done,
                        hold,
                    });
                    observation.add("group_deferred_completions", 1);
                    observation.deferred_uploads(
                        state.deferred.len(),
                        state.deferred.iter().map(|u| u.hold.bytes()).sum(),
                    );
                    return Ok(());
                }
                let _complete = observation.complete_export.timer();
                if !state.retire_oldest().await? {
                    break;
                }
            }
        }
        Self::complete(state.table.as_mut().expect("table"), observation).await
    }

    /// [`Self::accumulate`] of a whole request whose input is already
    /// resident (an input cache hit): nothing is gathered or uploaded.
    ///
    /// With `defer` (no claim can exceed the table or the cap), a fused
    /// submission is left uncompleted: it allocates no planes under the
    /// lease, and the table retains its input until the next completion (a
    /// later request's, or materialization's), which checks its errors in
    /// row order. At most [`MAX_DEFERRED`] batches wait.
    #[allow(clippy::too_many_arguments)]
    async fn accumulate_resident(
        plan: (&GlobalPlan, &[crate::KernelProgram]),
        table: &mut DeviceGroupTable,
        executor: &Executor,
        resident: &DeviceBatch,
        rows: usize,
        defer: bool,
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let device_window = crate::profiling::DeviceWindow::begin(&executor.client, rows != 0);
        let submit = observation.upload_submit.timer();
        let fused = table.stats().fused_batches;
        Self::submit(plan, table, resident, observation)?;
        drop(submit);
        if let Some(window) = device_window {
            window.finish();
        }
        if defer && table.stats().fused_batches > fused && table.pending_batches() < MAX_DEFERRED {
            observation.add("group_deferred_completions", 1);
            return Ok(());
        }
        Self::complete(table, observation).await?;
        Ok(())
    }

    /// Apply the predicates and accumulate one uploaded piece.
    fn submit(
        (plan, predicates): (&GlobalPlan, &[crate::KernelProgram]),
        table: &mut DeviceGroupTable,
        resident: &DeviceBatch,
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let fused = table.stats().fused_batches;
        // Fused (default): filters, key and arguments run in the hash kernel;
        // otherwise as a selection chain and expression kernels.
        table
            .accumulate_filtered(resident, predicates, &plan.parameters)
            .map_err(execution)?;
        observation.add("group_fused_batches", table.stats().fused_batches - fused);
        Ok(())
    }

    /// Per-piece completion keeps checked-error order, caches the claim
    /// count, and releases the piece's planes before its lease ends.
    async fn complete(
        table: &mut DeviceGroupTable,
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let _complete = observation.complete_export.timer();
        table.complete_async().await.map_err(execution)?;
        table.adapt_local_plan();
        Ok(())
    }

    /// [`Self::accumulate`] for a fused lookup: `batch` holds probe rows.
    async fn accumulate_joined(
        plan: &GlobalPlan,
        table: &mut DeviceGroupTable,
        executor: &Executor,
        batch: &RecordBatch,
        runtime: &JoinRuntime,
        observation: &super::observation::Observation,
    ) -> Result<()> {
        let lookup = &runtime.plan;
        let _prepare = observation.prepare.timer();
        let fields: Vec<_> = lookup
            .probe
            .iter()
            .map(|(name, i)| {
                let field = batch.schema().field(*i).clone();
                Arc::new(field.with_name(name))
            })
            .collect();
        let input = RecordBatch::try_new_with_options(
            Arc::new(::datafusion::arrow::datatypes::Schema::new(fields)),
            lookup
                .probe
                .iter()
                .map(|(_, i)| batch.column(*i).clone())
                .collect(),
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(execution)?;
        let input = plan.store_columns(input)?;
        let arrow = ArrowBatch::try_new_partial(
            &plan.input_program,
            &input,
            executor.input_validity_mode(),
        )
        .map_err(execution)?;
        let host = arrow.as_batch().map_err(execution)?;
        let (keys, valid) = super::join::evaluate_keys(&lookup.keys, batch)?;
        drop(_prepare);
        let _submit = observation.upload_submit.timer();
        let resident = executor.upload(&host).map_err(execution)?;
        let build = &runtime.build.table;
        let gathered = {
            let mut payload = runtime
                .payload
                .lock()
                .map_err(|_| execution("join payload poisoned"))?;
            if payload.is_none() {
                let columns = lookup
                    .build
                    .iter()
                    .map(|(_, i, _, _)| super::join::payload_column(runtime.build.batch.column(*i)))
                    .collect::<Result<Vec<_>>>()?;
                *payload = Some(build.payload(columns).map_err(execution)?);
            }
            build
                .lookup(
                    &super::join::join_keys(&keys, &valid),
                    payload.as_ref().expect("payload"),
                )
                .map_err(execution)?
        };
        let mut planes = vec![(
            MATCHED.to_string(),
            crate::DataType::I32,
            true,
            gathered.flag,
            gathered.flag_valid,
        )];
        for ((name, _, ty, nullable), (values, validity)) in
            lookup.build.iter().zip(gathered.columns)
        {
            planes.push((name.clone(), *ty, *nullable, values, validity));
        }
        let resident = resident.with_planes(planes).map_err(execution)?;
        let fused = table.stats().fused_batches;
        table
            .accumulate_filtered(&resident, &lookup.predicates, &plan.parameters)
            .map_err(execution)?;
        observation.add("group_fused_batches", table.stats().fused_batches - fused);
        observation.add("join_lookups", 1);
        drop(_submit);
        let _complete = observation.complete_export.timer();
        table.complete_async().await.map_err(execution)?;
        table.adapt_local_plan();
        Ok(())
    }

    /// Materialize the table and merge any spills into one host map.
    async fn finish(plan: &GlobalPlan, state: &StateLock) -> Result<GroupRows> {
        let mut rows = Self::finish_words(plan, state).await?;
        if let Some(words) = &plan.packed_keys {
            let packed = rows.keys.first().map(Vec::as_slice).unwrap_or(&[]);
            rows.keys = super::global::unpack_keys(words, packed).map_err(execution)?;
        }
        Ok(rows)
    }

    /// [`Self::finish`] in device key words.
    async fn finish_words(plan: &GlobalPlan, state: &StateLock) -> Result<GroupRows> {
        let mut state = state.lock().await;
        let spills = state.spills;
        let Some(table) = state.table.as_mut() else {
            return Ok(GroupRows {
                keys: vec![Vec::new(); plan.keys.len()],
                values: vec![Vec::new(); plan.kinds.len()],
                spills: 0,
            });
        };
        if spills == 0 {
            let groups = table.materialize_async().await.map_err(execution)?;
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
        state.spill(&plan.kinds).await?;
        let spills = state.spills - 1;
        let spilled = std::mem::replace(&mut state.spilled, Spilled::new(0, 0));
        Ok(GroupRows {
            keys: spilled.keys,
            values: spilled.values,
            spills,
        })
    }

    fn output(&self, rows: &GroupRows, start: usize, end: usize) -> Result<RecordBatch> {
        let mut arrays: Vec<ArrayRef> =
            Vec::with_capacity(rows.keys.len() + self.plan.outputs.len());
        let mut word = 0;
        for output in &self.plan.key_outputs {
            let words = &rows.keys[word..word + output.words()];
            word += output.words();
            arrays.push(output.array(words, start, end).map_err(execution)?);
        }
        for output in &self.plan.outputs {
            arrays.push(output.array(end - start, |row, entry| &rows.values[entry][start + row])?);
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
            "CubeGroupAggregateExec: keys={}, string_keys={}, aggregates={}, filters={}, input_upper_bound={}, groups_upper_bound={}, max_groups={}, initial_groups={}, table_bytes={}, local_preaggregation={}, fusion={}, packed_keys={}, merge=device_table+device_grow+host_spill, partitions=1, semantic_profile=df55-i32-v1, fragment_id={}, device={}, join_lookup={}",
            self.plan
                .key_outputs
                .iter()
                .map(KeyOutput::words)
                .sum::<usize>(),
            self.plan
                .key_outputs
                .iter()
                .filter(|k| matches!(k, KeyOutput::Dictionary(_)))
                .count(),
            self.plan.kinds.len(),
            self.plan.inspection.filters,
            self.plan.inspection.input_upper_bound,
            self.plan.groups_upper_bound,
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
            self.plan.packed_keys.as_ref().map_or(0, Vec::len),
            self.id,
            self.engine.executor.client.name(),
            if self.lookup.is_some() {
                "fused"
            } else {
                "off"
            },
        )?;
        if self.nested.is_some() {
            f.write_str(", input=groups_on_device")?;
        }
        match &self.cost {
            Some(cost) => write!(f, ", {cost}"),
            None => Ok(()),
        }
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
        if self.plan.needs_groups && !children[0].is::<Self>() {
            return Ok(root);
        }
        let mut rebuilt =
            Self::try_new(root, self.engine.clone(), Prune::default()).map_err(execution)?;
        rebuilt.id = self.id.clone();
        rebuilt.cost = self.cost;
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
        let filling = self.start(context)?;
        let observation = filling.observation.clone();
        let cancellation = CancelOnDrop(Arc::new(AtomicBool::new(false)));
        let stream = futures::stream::once(async move {
            let filled = filling.fill(cancellation.0.clone()).await?;
            filled.batches().await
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

impl CubeGroupAggregateExec {
    /// Opens the input, which some operators start to work on right away.
    fn start(&self, context: Arc<TaskContext>) -> Result<Filling> {
        self.engine.borrow_sources(&self.borrowed, &self.plan.input);
        let batch_size = context.session_config().batch_size().max(1);
        // Slices keep every request within the table's cap, and leave
        // the initial table room for `REQUEST_SLACK` groups already
        // held, so low and mid cardinalities never grow it. A cap that
        // holds every proven group needs no slicing.
        let slice = if self.plan.claim_bound() <= u64::from(self.max_groups) {
            REQUEST_ROWS - REQUEST_SLACK
        } else {
            (self.max_groups as usize)
                .saturating_sub(2)
                .clamp(1, REQUEST_ROWS - REQUEST_SLACK)
        };
        let mut writer = None;
        let mut replay = false;
        // A fused lookup reads the join's probe side after its build, and an
        // aggregate over groups opens the one below it.
        let input = match (&self.lookup, &self.nested) {
            (None, None) => {
                let input = super::result_cache::grouped::open(&self.plan, slice, context.clone())?;
                writer = input.writer;
                replay = input.replay;
                Some(input.stream)
            }
            _ => None,
        };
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
            lookup: self.lookup.clone(),
            nested: self.nested.clone(),
            // `self` holds the registration for as long as it holds the plan.
            borrowed: Default::default(),
            cost: self.cost,
        });
        let observation = super::observation::Observation::cached(
            &self.observations,
            &self.metrics,
            0,
            self.engine.profiling_mode,
            self.engine.stage_graph_limit,
            &self.id,
        );
        Ok(Filling {
            exec,
            input,
            replay,
            writer,
            slice,
            batch_size,
            context,
            observation,
        })
    }

    /// Accumulates the whole input, for an aggregate over its groups.
    pub(crate) fn fill(
        &self,
        context: Arc<TaskContext>,
        canceled: Arc<AtomicBool>,
    ) -> futures::future::BoxFuture<'static, Result<Filled>> {
        let filling = self.start(context);
        // Boxed: the input can be an aggregate over groups itself.
        Box::pin(async move { filling?.fill(canceled).await })
    }
}

/// One execution, before any row is read.
struct Filling {
    exec: Arc<CubeGroupAggregateExec>,
    /// `None` for a fused lookup, or an aggregate over groups.
    input: Option<SendableRecordBatchStream>,
    replay: bool,
    writer: Option<super::result_cache::grouped::Writer>,
    /// Rows of a request.
    slice: usize,
    batch_size: usize,
    context: Arc<TaskContext>,
    observation: Arc<super::observation::Observation>,
}

/// One execution that has read its input. The groups are in the table, except
/// for those that spilled.
pub(crate) struct Filled {
    exec: Arc<CubeGroupAggregateExec>,
    state: Arc<StateLock>,
    lease: super::resources::StreamLease,
    canceled: Arc<AtomicBool>,
    observation: Arc<super::observation::Observation>,
    batch_size: usize,
    misses: u64,
    /// What to keep once the last request succeeded.
    cache: Mutex<Option<WindowCache>>,
    writer: Option<super::result_cache::grouped::Writer>,
}

impl Filling {
    async fn fill(self, canceled: Arc<AtomicBool>) -> Result<Filled> {
        let engine = self.exec.engine.clone();
        let fragment_id = self.exec.id.clone();
        let context = |e| {
            ::datafusion::common::DataFusionError::Context(
                format!("Cuberel fragment={fragment_id} partition=0"),
                Box::new(e),
            )
        };
        let mut lease = engine
            .resources
            .stream(self.exec.plan.kinds.len() + 1)
            .map_err(context)?;
        match self.accumulate(&mut lease, canceled).await {
            Ok(filled) => Ok(filled(lease)),
            Err(e) => {
                lease.finish(true);
                Err(e)
            }
        }
    }

    async fn accumulate(
        self,
        lease: &mut super::resources::StreamLease,
        canceled: Arc<AtomicBool>,
    ) -> Result<impl FnOnce(super::resources::StreamLease) -> Filled + use<>> {
        type Exec = CubeGroupAggregateExec;
        let Self {
            exec,
            input,
            replay,
            mut writer,
            slice,
            batch_size,
            context: task,
            observation: stream_observation,
        } = self;
        let engine = exec.engine.clone();
        let mut hold = super::resources::DeviceHold::new(&engine.resources);
        hold.reserve(table_bytes(&exec.plan, exec.initial_groups).map_err(execution)?)?;
        let mut initial_groups = exec.initial_groups;
        let mut slots = None;
        let (input, runtime) = match (input, &exec.lookup, &exec.nested) {
            (Some(input), ..) => (input, None),
            (None, None, Some(nested)) => {
                let groups = nested.open(task.clone(), canceled.clone()).await?;
                // Room for every group: the slots cannot be split.
                let bound = exec.plan.claim_bound().max(1).next_power_of_two();
                let bound = bound.clamp(1, u64::from(exec.max_groups)) as u32;
                let bound = bound.max(initial_groups);
                let bytes = table_bytes(&exec.plan, bound).map_err(execution)?;
                let more = bytes.saturating_sub(hold.bytes());
                let predicates = exec.plan.filter_programs.len();
                let table = groups.slots().await?.and_then(|table| {
                    let plan = (&*exec.plan, predicates);
                    let rows = table.request_rows(&engine, plan, SLOT_ROWS, more)?;
                    Some((Arc::new(table), rows))
                });
                if let Some((table, rows)) = table
                    && hold.reserve(bytes).is_ok()
                {
                    initial_groups = bound;
                    slots = Some((groups, table, rows, nested.clone()));
                    let empty = RecordBatch::new_empty(exec.plan.input.schema());
                    let none = futures::stream::iter([Ok(empty)]);
                    let schema = exec.plan.input.schema();
                    (
                        Box::pin(RecordBatchStreamAdapter::new(schema, none)) as _,
                        None,
                    )
                } else {
                    (groups.read().await?, None)
                }
            }
            (None, Some(lookup), _) => {
                let join: &super::join::CubeHashJoinExec =
                    lookup.join.downcast_ref().expect("lookup join");
                let build = join.build_future(task.clone(), canceled.clone()).await?;
                let unique = build.table.unique();
                if !unique && !lookup.build.is_empty() {
                    // The plan proved the build keys unique on the
                    // same snapshot; anything else is a bug.
                    return Err(execution("fused lookup found duplicate build keys"));
                }
                let rows = build.batch.num_rows() as u64;
                let payload_bytes = lookup
                    .build
                    .iter()
                    .map(|(_, _, ty, _)| {
                        let width = if *ty == crate::DataType::I64 { 2 } else { 1 };
                        rows * 4 * (width + 1)
                    })
                    .sum();
                lease.device(payload_bytes)?;
                let input = join.hash_join().right().execute(0, task.clone())?;
                let runtime = JoinRuntime {
                    plan: lookup.clone(),
                    build,
                    payload: Mutex::new(None),
                    payload_bytes,
                };
                (input, Some(Arc::new(runtime)))
            }
            (None, None, None) => unreachable!("input, lookup or groups"),
        };
        let input_schema = input.schema();
        let state = Arc::new(StateLock::new(State {
            table: None,
            spilled: Spilled::new(exec.plan.keys.len(), exec.plan.kinds.len()),
            spills: 0,
            hold,
            uploaded: None,
            deferred: VecDeque::new(),
        }));
        let misses = exec.plan.dictionary_misses();
        let mut seen = 0_u64;
        // At most one request is in flight: the next one is gathered
        // while it runs, and submitted only after it completes, so
        // requests (and checked errors) keep row order.
        let mut inflight = InFlight(None);
        // Opt-in input cache, for an input that streams a memory
        // snapshot (not for fused lookups, whose probe rows are joined
        // on the device): requests are then cut from the snapshot
        // itself, as row ranges, and keyed by them. Entries are
        // inserted only when the whole stream succeeds; any failure
        // or cancellation invalidates every key the stream used.
        let stream_key = engine
            .input_cache
            .as_ref()
            .filter(|_| runtime.is_none())
            .and_then(|_| StreamKey::new(&exec.plan));
        let mut cache = stream_key
            .as_ref()
            .and(engine.input_cache.as_ref())
            .map(WindowCache::new);
        // The key of the request in flight, when its upload is to be
        // retained.
        let mut inflight_pin: Option<Pinned> = None;
        let settle = |pin: &mut Option<Pinned>, cache: &mut Option<WindowCache>| {
            let Some(pin) = pin.take() else { return };
            // Free: no request is in flight.
            let uploaded = state.try_lock().and_then(|mut s| s.uploaded.take());
            if let (Some(cache), Some(uploaded)) = (cache.as_mut(), uploaded) {
                cache.miss(pin, uploaded);
            }
        };
        let spawn = |part: RecordBatch, source: Source, len: usize| -> Result<_> {
            // Slots never are on the host.
            let len = if exec.nested.is_some() && part.num_columns() == 0 {
                0
            } else {
                len
            };
            let scratch = super::resources::aggregate_workspace(
                len,
                exec.plan.columns.len(),
                exec.plan.kinds.len() + 1,
            )?;
            let worker = exec.clone();
            let worker_state = state.clone();
            let worker_observation = stream_observation.clone();
            let worker_runtime = runtime.clone();
            let request_engine = engine.clone();
            let canceled = canceled.clone();
            let observed = Some(stream_observation.clone());
            Ok(Task::spawn(async move {
                request_engine
                    .run_observed(
                        part,
                        scratch,
                        canceled,
                        observed,
                        async move |executor, batch, lease| {
                            let run = Exec::run(
                                &worker.plan,
                                (
                                    initial_groups,
                                    worker.max_groups,
                                    worker.engine.group_fusion,
                                ),
                                &worker_state,
                                executor,
                                batch,
                                &source,
                                lease,
                                &worker_observation,
                                worker_runtime.as_deref(),
                            );
                            run.await
                        },
                    )
                    .await
            }))
        };
        if let Some((groups, table, rows, nested)) = slots {
            stream_observation.add("nested_groups", 1);
            for range in table.ranges(rows) {
                let rows = range.len();
                let empty = RecordBatch::try_new_with_options(
                    Arc::new(ArrowSchema::empty()),
                    vec![],
                    &RecordBatchOptions::new().with_row_count(Some(rows)),
                )
                .map_err(execution)?;
                let source = Source::Slots {
                    table: table.clone(),
                    range,
                    nested: nested.clone(),
                };
                inflight.wait().await?;
                inflight.0 = Some(spawn(empty, source, rows)?);
            }
            inflight.wait().await?;
            groups.finish();
        } else if let (Some(stream), Some(snapshot)) = (&stream_key, &exec.plan.snapshot) {
            // The input is not polled: every request is a range of
            // the snapshot it would stream, read only on a miss.
            drop(input);
            let total = snapshot.rows;
            if total as u64 > exec.plan.inspection.input_upper_bound {
                return Err(execution("input violated proven aggregate row bound"));
            }
            let mut start = 0;
            while start < total {
                let len = slice.min(total - start);
                stream_observation.input(len);
                let pin = InputCache::range(&engine.executor, stream, start, len);
                let cache_use = cache.as_mut().expect("cache");
                let built = match cache_use.cache().get(&pin.key) {
                    Some(device) => {
                        stream_observation.add("input_cache_hits", 1);
                        cache_use.hit(pin.key);
                        RecordBatch::try_new_with_options(
                            Arc::new(ArrowSchema::empty()),
                            vec![],
                            &RecordBatchOptions::new().with_row_count(Some(len)),
                        )
                        .map_err(execution)
                        .map(|rows| {
                            let source = Source::Resident {
                                batch: device,
                                snapshot: snapshot.clone(),
                                start,
                            };
                            (rows, source, None)
                        })
                    }
                    None => {
                        stream_observation.add("input_cache_misses", 1);
                        exec.plan
                            .snapshot_request(snapshot, start, len)
                            .map(|batch| (batch, Source::Host { retain: true }, Some(pin)))
                    }
                };
                let (part, source, pin) = match built {
                    Ok(built) => built,
                    Err(e) => {
                        inflight.wait().await?;
                        return Err(e);
                    }
                };
                inflight.wait().await?;
                settle(&mut inflight_pin, &mut cache);
                inflight_pin = pin;
                inflight.0 = Some(spawn(part, source, len)?);
                start += len;
            }
        } else {
            let mut input = input;
            let mut pending: Vec<RecordBatch> = Vec::new();
            let mut pending_rows = 0;
            loop {
                // Host-side gathering; an error here surfaces only
                // after the request in flight, whose rows came first.
                let gathered = async {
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
                            // Project and dictionary-encode before
                            // any concatenation, which would hide
                            // the snapshot arrays the codes are
                            // cached for. A fused lookup reads raw
                            // probe rows instead.
                            // A compact hit already has dictionary codes
                            // and the device storage for every column.
                            pending.push(if replay || runtime.is_some() {
                                batch.clone()
                            } else {
                                exec.plan.input_batch(batch)?
                            });
                        }
                    }
                    if pending_rows < slice && next.is_some() {
                        return Ok((next.is_some(), None));
                    }
                    pending_rows = 0;
                    Ok((next.is_some(), Some(std::mem::take(&mut pending))))
                }
                .await;
                let (more, parts) = match gathered {
                    Ok(gathered) => gathered,
                    Err(e) => {
                        inflight.wait().await?;
                        return Err(e);
                    }
                };
                if inflight.0.as_ref().is_some_and(|task| task.is_finished()) {
                    // Fail fast: stop gathering after a failed request.
                    inflight.wait().await?;
                }
                let Some(parts) = parts else { continue };
                let mut total: usize = parts.iter().map(RecordBatch::num_rows).sum();
                let mut parts = VecDeque::from(parts);
                while total > 0 {
                    let len = slice.min(total);
                    if len < slice && more {
                        // A partial request waits for more input
                        // rather than becoming its own small request.
                        pending.extend(parts.drain(..));
                        pending_rows = len;
                        break;
                    }
                    let request = take_rows(&mut parts, len);
                    total -= len;
                    // Gather the request (host-side; an error surfaces
                    // only after the request in flight).
                    let built = match &request[..] {
                        [one] if writer.is_none() => Ok(one.clone()),
                        _ if runtime.is_some() => {
                            ::datafusion::arrow::compute::concat_batches(&input_schema, &request)
                                .map_err(execution)
                        }
                        _ => exec.plan.concat_input(&request),
                    };
                    let part = match built {
                        Ok(part) => part,
                        Err(e) => {
                            inflight.wait().await?;
                            return Err(e);
                        }
                    };
                    inflight.wait().await?;
                    // A refusal consumes the entire partial collection.
                    writer = writer.and_then(|w| w.append(&part));
                    inflight.0 = Some(spawn(part, Source::Host { retain: false }, len)?);
                }
                if !more {
                    break;
                }
            }
        }
        inflight.wait().await?;
        settle(&mut inflight_pin, &mut cache);
        Ok(move |lease| Filled {
            exec,
            state,
            lease,
            canceled,
            observation: stream_observation,
            batch_size,
            misses,
            cache: Mutex::new(cache),
            writer,
        })
    }
}

impl Filled {
    fn commit(&self) {
        let cache = self.cache.lock().ok().and_then(|mut cache| cache.take());
        if let Some(cache) = cache {
            cache.commit();
        }
        let misses = self.exec.plan.dictionary_misses();
        self.observation
            .add("dictionary_misses", misses.saturating_sub(self.misses));
    }

    /// The completed table, `None` when some groups are on the host already.
    pub(crate) async fn slots(&self) -> Result<Option<Slots>> {
        let state = self.state.clone();
        let empty = RecordBatch::new_empty(self.exec.plan.input_schema.clone());
        let observed = self.observation.clone();
        let count = self
            .exec
            .engine
            .run_observed(
                empty,
                0,
                self.canceled.clone(),
                Some(self.observation.clone()),
                async move |_, _, _| {
                    let mut state = state.lock().await;
                    let spilled = state.spills != 0;
                    let Some(table) = state.table.as_mut().filter(|_| !spilled) else {
                        return Ok(None);
                    };
                    CubeGroupAggregateExec::complete(table, &observed).await?;
                    state.deferred.clear();
                    let table = state.table.as_ref().expect("completed");
                    Ok(Some(table.stats().capacity + 2))
                },
            )
            .await?;
        Ok(count.map(|count| Slots {
            state: self.state.clone(),
            count,
        }))
    }

    /// The end of an execution whose groups were read from [`Self::slots`].
    pub(crate) fn finish(mut self) {
        self.commit();
        self.lease.finish(false);
    }

    /// The groups, as a stream that owns what is left of the execution.
    pub(crate) async fn read(self) -> Result<SendableRecordBatchStream> {
        let schema = self.exec.schema();
        let batches = self.batches().await?;
        let batches = futures::stream::iter(batches.into_iter().map(Ok));
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }

    async fn batches(mut self) -> Result<Vec<RecordBatch>> {
        let result = self.materialize().await;
        self.lease.finish(result.is_err());
        result
    }

    async fn materialize(&mut self) -> Result<Vec<RecordBatch>> {
        let plan = self.exec.plan.clone();
        let state = self.state.clone();
        let empty = RecordBatch::new_empty(plan.input_schema.clone());
        let rows = self
            .exec
            .engine
            .run_observed(
                empty,
                0,
                self.canceled.clone(),
                Some(self.observation.clone()),
                async move |_, _, _| CubeGroupAggregateExec::finish(&plan, &state).await,
            )
            .await?;
        self.commit();
        self.observation.add("group_spills", rows.spills);
        self.observation.add("output_groups", rows.len() as u64);
        let mut batches = Vec::new();
        let mut start = 0;
        while start < rows.len() {
            let end = (start + self.batch_size).min(rows.len());
            let batch = self.exec.output(&rows, start, end)?;
            // Charge each buffer once: the batches' string views
            // share data buffers, which `get_array_memory_size`
            // counts again in every batch.
            batches.push(self.lease.own(batch)?);
            start = end;
        }
        if let Some(writer) = self.writer.take() {
            writer.commit();
        }
        Ok(batches)
    }
}
