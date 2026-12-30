//! Device equi-join (TPC-H stages D1, D3, D4, G7): replaces DataFusion's
//! `HashJoinExec` of every join type but mark joins, with or without a join
//! filter (not NULL-aware). In `CollectLeft` mode the build side is collected
//! once and shared by every probe partition; in `Partitioned` mode probe
//! partition `i` joins build partition `i` alone, as DataFusion does. Build
//! keys are hashed into the device join table (`crate::join`).
//! Each probe request uploads its key columns, then
//!
//! - inner (and, below, outer and filtered joins): reads back the matched (probe row, build row) pairs; the output
//!   columns are gathered on the host with Arrow `take`, so payload columns
//!   of any type pass through;
//! - right semi/anti without a filter: reads back each probe row's first match and keeps the
//!   probe rows with (without) one;
//! - left semi/anti without a filter: marks the matched build rows in a device plane; the
//!   last probe stream to finish reads it and emits the build rows that
//!   were (were not) marked. Only the key (and device filter) columns of
//!   the build side are concatenated: the other columns stay in the
//!   collected batches and are taken for the emitted rows alone.
//!
//! Outer joins and joins with a filter (D4) read their pairs back, filter
//! them on the host, and mark matched build rows in a host bitmap.
//!
//! See `docs/experiments/tpch-d1-join.md`, `docs/experiments/tpch-d3-semi-anti.md` and
//! `docs/experiments/tpch-d4-outer-filters.md`.
use super::{
    Unsupported,
    exec::{CancelOnDrop, Engine, execution},
    fragment::reject,
    resources::StreamLease,
};
use crate::{
    DeviceBatch, DeviceJoinTable, Executor, JoinKeyColumn, JoinKeys, JoinMatches, KernelProgram,
    Parameters, VisitedRows, arrow::ArrowBatch, join::PairFilter,
};
use ::datafusion::arrow::array::ByteView;
use ::datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, AsArray, BooleanArray, GenericByteViewArray, UInt32Array,
            new_null_array,
        },
        buffer::{Buffer, ScalarBuffer},
        compute::{concat, concat_batches, filter_record_batch, take},
        datatypes::{
            ByteViewType, DataType, Date32Type, Decimal128Type, Int32Type, Int64Type, Schema,
            SchemaRef,
        },
    },
    common::{
        DataFusionError, JoinSide, JoinType, NullEquality, Result,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::source::DataSourceExec,
    execution::TaskContext,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
        ExecutionPlanProperties, InputDistributionRequirements, PlanProperties,
        ReplaceChildrenOptions, SendableRecordBatchStream,
        coalesce_partitions::CoalescePartitionsExec,
        joins::{HashJoinExec, PartitionMode, utils::JoinFilter},
        metrics::{ExecutionPlanMetricsSet, MetricsSet},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{RecordBatch, RecordBatchOptions};
use futures::{StreamExt, TryStreamExt};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use tokio::sync::OnceCell;

#[path = "join/chain.rs"]
mod chain;
mod resident;
mod shared;
pub(crate) use resident::detached;
pub use resident::{JoinBuildCache, JoinBuildCacheStats};
pub(crate) use shared::BuildCache;
mod late;
mod reuse;
pub(crate) use reuse::FilterReuse;

type Placement<T> = std::result::Result<T, Unsupported>;

/// Probe rows gathered on the host into one device request.
const REQUEST_ROWS: usize = 1 << 18;
/// Pairs that a request returns, unless a single probe row has more. The rows
/// after these are probed again. All the pairs of [`REQUEST_ROWS`] rows and
/// the output made of them can need more memory than there is, above all in a
/// browser, where that ends the program.
const REQUEST_PAIRS: u64 = 1 << 23;

/// Whether a join's probe input is a table scan, possibly projected,
/// repartitioned or coalesced: no device operator produces it.
fn probes_scan(probe: &Arc<dyn ExecutionPlan>) -> bool {
    let mut probe = probe;
    while probe.is::<ProjectionExec>()
        || probe.is::<CoalescePartitionsExec>()
        || probe.is::<RepartitionExec>()
    {
        probe = probe.children()[0];
    }
    probe.is::<DataSourceExec>()
}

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
    if *join.partition_mode() == PartitionMode::Auto {
        return Err(reject("unsupported_join", "hash join mode Auto"));
    }
    if matches!(join.join_type(), JoinType::LeftMark | JoinType::RightMark) {
        return Err(reject(
            "unsupported_join",
            format!("join type {}", join.join_type()),
        ));
    }
    if let Some(filter) = join.filter()
        && filter
            .column_indices()
            .iter()
            .any(|c| c.side == JoinSide::None)
    {
        return Err(reject("unsupported_join", "join filter over mark columns"));
    }
    if join.null_equality() != NullEquality::NullEqualsNothing || join.null_aware {
        return Err(reject("unsupported_join", "NULL-equal keys"));
    }
    if join.fetch().is_some() {
        return Err(reject("unsupported_join", "join with fetch"));
    }
    let (builds, probes) = (
        join.left().output_partitioning().partition_count(),
        join.right().output_partitioning().partition_count(),
    );
    if *join.partition_mode() == PartitionMode::CollectLeft && builds != 1 {
        return Err(reject(
            "partition_contract",
            "CollectLeft build side must have one partition",
        ));
    }
    if *join.partition_mode() == PartitionMode::Partitioned && builds != probes {
        return Err(reject(
            "partition_contract",
            "Partitioned join sides have different partition counts",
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

/// Key values for one request. Arrow buffers are shared, not copied; a
/// Decimal key is narrowed into a new buffer.
pub(crate) enum KeyData {
    I32(ScalarBuffer<i32>),
    I64(ScalarBuffer<i64>),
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
        DataType::Int32 => KeyData::I32(array.as_primitive::<Int32Type>().values().clone()),
        DataType::Date32 => KeyData::I32(array.as_primitive::<Date32Type>().values().clone()),
        DataType::Int64 => KeyData::I64(array.as_primitive::<Int64Type>().values().clone()),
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
            KeyData::I64(out.into())
        }
        other => return Err(execution(format!("unsupported join key type {other}"))),
    })
}

pub(crate) fn join_keys<'a>(keys: &'a [KeyData], valid: &'a Option<Vec<u32>>) -> JoinKeys<'a> {
    let columns = keys
        .iter()
        .map(|k| match k {
            KeyData::I32(v) => JoinKeyColumn::I32(v),
            KeyData::I64(v) => JoinKeyColumn::I64(v),
        })
        .collect();
    let mut join = JoinKeys::new(columns, valid.as_deref());
    join.owners = keys
        .iter()
        .map(|k| {
            let buffer = match k {
                KeyData::I32(v) => v.inner(),
                KeyData::I64(v) => v.inner(),
            };
            Some(bytes::Bytes::from_owner(crate::arrow::ArrowOwner(
                buffer.clone(),
            )))
        })
        .collect();
    join
}

/// The collected build side and its device table, shared by the probe
/// streams of one execution.
pub(crate) struct Build {
    /// The concatenated build side; for joins that mark build rows on the
    /// device, only its key and device filter columns.
    pub(crate) batch: RecordBatch,
    /// Joins that mark build rows on the device: the collected build
    /// batches, all columns, for the rows emitted at the end.
    segments: Option<Vec<RecordBatch>>,
    pub(crate) table: Arc<DeviceJoinTable>,
    /// Left semi/anti joins without a filter, or with a [`DeviceFilter`]:
    /// the build rows some probe row matched (with a passing pair), marked
    /// on the device.
    visited: Option<VisitedRows>,
    /// The device filter and its build-side columns, uploaded once.
    filter: Option<(Arc<DeviceFilter>, DeviceBatch)>,
    /// Left outer, full, and filtered left semi/anti joins: the build rows
    /// with a (filter-passing) match, marked on the host from the pairs.
    host_visited: Option<Mutex<Vec<bool>>>,
    /// Left semi/anti joins: probe streams that have not finished; the last
    /// one emits the build rows.
    unfinished: AtomicUsize,
    /// Holds the table's device bytes until every probe stream ends.
    _lease: Mutex<StreamLease>,
}

#[derive(Debug)]
struct BuildState {
    /// Also an error: another partition must not run the input again.
    table: OnceCell<Result<Arc<Build>, Arc<DataFusionError>>>,
    // Never replay into a different task, even if a caller has kept a
    // previous build alive while beginning another execution.
    reuse: Option<(Weak<TaskContext>, Arc<TaskContext>)>,
}
type SharedBuild = Arc<BuildState>;

impl BuildState {
    /// The build, or why it failed; `collect` runs for the first that asks.
    async fn get<F: Future<Output = Result<Arc<Build>>>>(
        &self,
        collect: impl FnOnce() -> F,
    ) -> Result<Arc<Build>> {
        let table = self
            .table
            .get_or_init(|| async { collect().await.map_err(Arc::new) });
        table.await.clone().map_err(DataFusionError::Shared)
    }
}

/// The build of one build partition in one task.
#[derive(Debug)]
struct BuildSlot {
    /// Of the build side.
    partition: usize,
    /// One plan may run in several tasks at once, each with its own build.
    task: Weak<TaskContext>,
    state: Weak<BuildState>,
    /// Probe partitions that asked for it.
    opened: Vec<bool>,
    /// Keeps the build until every probe partition asked: one may end before
    /// the next starts. After that only the streams hold it, so it is freed
    /// with them, not with the plan.
    held: Option<SharedBuild>,
}

/// A left semi/anti join's filter, evaluated in the device mark kernel:
/// the build-side columns it reads are uploaded once with the table, the
/// probe-side ones with each probe request, and no pair leaves the device.
pub(crate) struct DeviceFilter {
    program: KernelProgram,
    parameters: Parameters,
    /// (program column name, column index in the build input).
    build: Vec<(String, usize)>,
    /// (program column name, column index in the probe input).
    probe: Vec<(String, usize)>,
}

impl DeviceFilter {
    /// `join`'s filter, when it is a left semi/anti join's and the filter
    /// translates to a program `executor` can run that reads both sides and
    /// raises no row errors.
    fn try_new(join: &HashJoinExec, executor: &Executor) -> Option<Self> {
        let filter = join.filter()?;
        if !matches!(join.join_type(), JoinType::LeftSemi | JoinType::LeftAnti) {
            return None;
        }
        let translated = super::capability::translate_named(
            filter.expression(),
            filter.schema(),
            "join_filter",
            &|_| None,
        )
        .ok()?;
        if translated.effect || !translated.dictionaries.is_empty() {
            return None;
        }
        let (mut build, mut probe) = (Vec::new(), Vec::new());
        for &i in &translated.input_columns {
            // The translator names schema column `i` `c{i}`.
            let column = &filter.column_indices()[i];
            let entry = (format!("c{i}"), column.index);
            match column.side {
                JoinSide::Left => build.push(entry),
                JoinSide::Right => probe.push(entry),
                JoinSide::None => return None,
            }
        }
        if build.is_empty() || probe.is_empty() {
            return None;
        }
        let program = &translated.program;
        // All but the output are inputs; the marks are one more.
        let inputs = crate::abi::BindingLayout::new(program).buffers().len();
        if !crate::join::probes_on(executor, join.on().len(), inputs + 1) {
            return None;
        }
        Some(Self {
            program: translated.program,
            parameters: translated.parameters,
            build,
            probe,
        })
    }

    /// Upload `columns` of `batch` under their program names.
    fn upload(
        &self,
        executor: &Executor,
        batch: &RecordBatch,
        columns: &[(String, usize)],
    ) -> Result<DeviceBatch> {
        let fields: Vec<_> = columns
            .iter()
            .map(|(name, i)| Arc::new(batch.schema().field(*i).clone().with_name(name)))
            .collect();
        let input = RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            columns
                .iter()
                .map(|(_, i)| batch.column(*i).clone())
                .collect(),
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(execution)?;
        let arrow =
            ArrowBatch::try_new_partial(&self.program, &input, executor.input_validity_mode())
                .map_err(execution)?;
        let host = arrow.as_batch().map_err(execution)?;
        executor.upload(&host).map_err(execution)
    }
}

/// Equi-join on device-hashed keys; see the module documentation.
#[derive(Debug)]
pub struct CubeHashJoinExec {
    /// The replaced `HashJoinExec`, including its inputs.
    source: Arc<dyn ExecutionPlan>,
    pub(crate) id: String,
    engine: Arc<Engine>,
    metrics: ExecutionPlanMetricsSet,
    observations: super::observation::ObservationCache,
    /// One build per build partition: a single one in `CollectLeft` mode.
    builds: Mutex<Vec<BuildSlot>>,
    exchange: std::sync::OnceLock<Option<late::Exchange>>,
    borrowed: super::exec::Borrowed,
    /// The placement estimate, when a cost model placed it.
    pub(crate) cost: Option<super::cost::CostEstimate>,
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
    /// The top probes with columns of the lower inner join's build side.
    /// A chain can probe those rows once before mapping hits to its pairs.
    pub(crate) fn probes_build_origin(&self) -> bool {
        if !chain::is_top(self) {
            return false;
        }
        let join = self.hash_join();
        let Some(child) = join.right().downcast_ref::<Self>() else {
            return false;
        };
        let lower = child.hash_join();
        if lower.join_type() != &JoinType::Inner {
            return false;
        }
        let origins = super::lineage::join_origins(lower);
        super::lineage::key_columns(join, false).is_some_and(|keys| {
            !keys.is_empty()
                && keys
                    .iter()
                    .all(|&k| matches!(origins[k], super::lineage::Origin::Left(_)))
        })
    }

    pub(crate) fn hash_join(&self) -> &HashJoinExec {
        self.source.downcast_ref().expect("hash join source")
    }
    pub(crate) fn try_new(plan: Arc<dyn ExecutionPlan>, engine: Arc<Engine>) -> Placement<Self> {
        let join = check_join(&plan)?;
        // Listing the matches takes the most: a cursor and the list.
        if !crate::join::probes_on(&engine.executor, join.on().len(), 2) {
            return Err(super::fragment::too_many_buffers());
        }
        // DataFusion sorts a Right join's probe side instead of its output and
        // counts on the join to keep that order. Unmatched probe rows come
        // after the matched ones of their request here.
        if *join.join_type() == JoinType::Right && plan.output_ordering().is_some() {
            return Err(reject(
                "output_order",
                "Right join has to keep its probe order",
            ));
        }
        // A cost model weighs the joins it covers itself (see
        // `exec::rewrite_at`), in place of the rules below.
        let costed = engine.cost_model.is_some() && super::cost::covers_join(join).is_some();
        if Self::partitioned(join)
            && !costed
            && !engine.partitioned_joins
            && !(engine.partitioned_semi_joins && Self::semi_or_anti(join))
        {
            return Err(reject(
                "placement_policy",
                "Partitioned hash join kept on CPU",
            ));
        }
        if !engine.scan_semi_joins
            && !costed
            && !Self::partitioned(join)
            && Self::semi_or_anti(join)
            && probes_scan(join.right())
        {
            return Err(reject(
                "placement_policy",
                "semi join probing a scan kept on CPU",
            ));
        }
        if engine.min_device_rows > 0
            && !costed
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
            builds: Mutex::new(Vec::new()),
            exchange: Default::default(),
            borrowed: Default::default(),
            cost: None,
        })
    }

    /// One stream per probe partition, each with one request of up to
    /// [`REQUEST_ROWS`] probe rows in flight, plus one stream per build. A
    /// probe side a device filter may take over is estimated both ways.
    pub(crate) fn admission(&self) -> super::exec::Admission {
        let join = self.hash_join();
        let probes = self.properties().partitioning.partition_count() as u64;
        let builds = if Self::partitioned(join) {
            join.left().properties().partitioning.partition_count() as u64
        } else {
            1
        };
        let rows = super::global::row_bound(join.right(), 0)
            .map_or(REQUEST_ROWS as u64, |r| r.min(REQUEST_ROWS as u64))
            as usize;
        let plain = super::resources::workspace(rows, join.on().len(), 2).unwrap_or(u64::MAX);
        let selected = match join.right().downcast_ref::<super::exec::CubeExec>() {
            Some(cube) => Some(cube.fragment.clone()),
            None => super::exec::CubeExec::try_new(join.right().clone(), self.engine.clone())
                .ok()
                .map(|cube| cube.fragment),
        }
        .map_or(0, |f| {
            f.selected_workspace(rows, 0, true).unwrap_or(u64::MAX)
        });
        super::exec::Admission {
            streams: probes + builds,
            host_bytes: plain.max(selected).saturating_mul(probes),
            device_bytes: self.tables_bytes(builds),
        }
    }

    /// Device bytes of the tables of all `builds`, from the estimated rows:
    /// each is held until its probe rows are done, and these come in parallel.
    fn tables_bytes(&self, builds: u64) -> u64 {
        let join = self.hash_join();
        let Some(rows) = super::estimate::rows(join.left()) else {
            return 0;
        };
        let filter = DeviceFilter::try_new(join, &self.engine.executor);
        let marks = device_marks(join, filter.is_some());
        let columns = filter.map_or(0, |f| f.build.len());
        // No table holds more rows, and the sizes of these cannot overflow.
        let rows = (rows / builds as f64).ceil().min(f64::from(u32::MAX)) as u64;
        table_bytes(join, rows, marks, columns).saturating_mul(builds)
    }

    /// Whether probe partition `i` joins build partition `i` alone.
    fn partitioned(join: &HashJoinExec) -> bool {
        *join.partition_mode() == PartitionMode::Partitioned
    }

    fn semi_or_anti(join: &HashJoinExec) -> bool {
        matches!(
            join.join_type(),
            JoinType::LeftSemi | JoinType::RightSemi | JoinType::LeftAnti | JoinType::RightAnti
        )
    }

    /// The build partition probe partition `partition` joins.
    fn build_partition(join: &HashJoinExec, partition: usize) -> usize {
        if Self::partitioned(join) {
            partition
        } else {
            0
        }
    }

    /// The shared build of build partition `partition` in the current
    /// execution for probe partition `probe`, created by the first that asks.
    /// Without `probe`, for the one stream of a join with one probe partition.
    fn shared_build(
        &self,
        partition: usize,
        probe: Option<usize>,
        context: &Arc<TaskContext>,
    ) -> SharedBuild {
        let mut builds = self.builds.lock().unwrap();
        builds.retain(|slot| {
            slot.task.strong_count() > 0 && (slot.held.is_some() || slot.state.strong_count() > 0)
        });
        let mine = builds.iter().position(|slot| {
            slot.partition == partition && slot.task.as_ptr() == Arc::as_ptr(context)
        });
        if let Some(i) = mine {
            let slot = &mut builds[i];
            let opened = probe.and_then(|p| slot.opened.get_mut(p));
            // A partition opened twice starts this task's build again.
            if !opened.as_ref().is_some_and(|opened| **opened)
                && let Some(shared) = slot.state.upgrade()
            {
                if let Some(opened) = opened {
                    *opened = true;
                }
                if slot.opened.iter().all(|opened| *opened) {
                    slot.held = None;
                }
                return shared;
            }
            builds.swap_remove(i);
        }
        let (shared, reused) = self.engine.join_build_cache.get(self, context, || {
            Arc::new(BuildState {
                table: OnceCell::new(),
                reuse: FilterReuse::context(self, context)
                    .map(|scoped| (Arc::downgrade(context), scoped)),
            })
        });
        if reused {
            super::observation::Observation::cached(
                &self.observations,
                &self.metrics,
                partition,
                self.engine.profiling_mode,
                self.engine.stage_graph_limit,
                &self.id,
            )
            .add("join_shared_builds", 1);
        }
        let join = self.hash_join();
        // In `Partitioned` mode every build partition has one probe partition.
        let mut opened = match probe {
            Some(_) if !Self::partitioned(join) => {
                vec![false; join.right().output_partitioning().partition_count()]
            }
            _ => Vec::new(),
        };
        if let Some(opened) = probe.and_then(|p| opened.get_mut(p)) {
            *opened = true;
        }
        builds.push(BuildSlot {
            partition,
            task: Arc::downgrade(context),
            state: Arc::downgrade(&shared),
            held: (!opened.iter().all(|opened| *opened)).then(|| shared.clone()),
            opened,
        });
        shared
    }

    /// The build of build partition 0 in the current execution (shared with
    /// this join's own probe streams), built on first use. D2 lookups fuse
    /// only joins with one probe partition.
    pub(crate) fn build_future(
        &self,
        context: Arc<TaskContext>,
        cancel: Arc<AtomicBool>,
    ) -> impl std::future::Future<Output = Result<Arc<Build>>> + Send + 'static {
        let shared = self.shared_build(0, None, &context);
        let source = self.source.clone();
        let engine = self.engine.clone();
        async move {
            shared
                .get(|| Self::collect_build(source, engine, context, cancel, 0, None))
                .await
        }
    }

    /// Collect the build side and build its device table.
    async fn collect_build(
        source: Arc<dyn ExecutionPlan>,
        engine: Arc<Engine>,
        context: Arc<TaskContext>,
        cancel: Arc<AtomicBool>,
        partition: usize,
        observation: Option<Arc<super::observation::Observation>>,
    ) -> Result<Arc<Build>> {
        let timed = |name: &'static str, start: cubecl::benchmark::Instant| {
            if let Some(o) = &observation {
                o.add(name, start.elapsed().as_nanos() as u64);
            }
        };
        let join: &HashJoinExec = source.downcast_ref().expect("hash join source");
        if cancel.load(Ordering::Acquire) {
            return Err(execution("cancelled before build lookup"));
        }
        let cache_key = engine
            .resident_build_cache
            .as_ref()
            .and_then(|cache| cache.key(join, &engine));
        if let (Some(cache), Some(key)) = (&engine.resident_build_cache, &cache_key) {
            if let Some(cached) = cache.get(key) {
                let mut lease = engine.resources.stream(1)?;
                lease.device(cached.device_bytes)?;
                let batch = lease.own(cached.batch)?;
                lease.finish(false);
                if let Some(o) = &observation {
                    o.add("join_build_cache_hits", 1);
                }
                return Ok(Arc::new(Build {
                    batch,
                    segments: None,
                    table: cached.table,
                    visited: None,
                    filter: None,
                    host_visited: None,
                    unfinished: AtomicUsize::new(0),
                    _lease: Mutex::new(lease),
                }));
            }
            if let Some(o) = &observation {
                o.add("join_build_cache_misses", 1);
            }
        }
        let left = join.left().clone();
        let start = cubecl::benchmark::Instant::now();
        let batches: Vec<RecordBatch> = left.execute(partition, context)?.try_collect().await?;
        timed("join_build_collect_ns", start);
        let filter = DeviceFilter::try_new(join, &engine.executor).map(Arc::new);
        let marks = device_marks(join, filter.is_some());
        let exprs: Vec<_> = join.on().iter().map(|(l, _)| l.clone()).collect();
        let start = cubecl::benchmark::Instant::now();
        let (batch, segments, exprs, filter_build) = if marks {
            let (batch, exprs, filter_build) = key_columns(
                &left.schema(),
                &batches,
                &exprs,
                filter.as_ref().map_or(&[][..], |f| &f.build[..]),
            )?;
            (batch, Some(batches), exprs, filter_build)
        } else {
            let batch =
                compact_views(concat_batches(&left.schema(), &batches).map_err(execution)?)?;
            drop(batches);
            let filter_build = filter.as_ref().map_or_else(Vec::new, |f| f.build.clone());
            (batch, None, exprs, filter_build)
        };
        timed("join_build_prepare_ns", start);
        let rows = batch.num_rows() as u64;
        let host_visited = (emits_build_rows(*join.join_type()) && !marks)
            .then(|| Mutex::new(vec![false; rows as usize]));
        // A partitioned build is probed by its own partition's stream only.
        let start = cubecl::benchmark::Instant::now();
        let probe_streams = if Self::partitioned(join) {
            1
        } else {
            join.right().output_partitioning().partition_count()
        };
        let (table, visited, filter, mut lease) = device_table(
            &engine,
            join,
            batch.clone(),
            exprs,
            filter.map(|f| (f, filter_build)),
            marks,
            cancel.clone(),
        )
        .await?;
        timed("join_build_table_ns", start);
        let cached_batch = cache_key.as_ref().map(|_| batch.clone());
        let batch = if cache_key.is_some() {
            let actual = table.retained_bytes();
            if actual > lease.device_bytes() {
                lease.device(actual - lease.device_bytes())?;
            }
            lease.own(batch)?
        } else {
            batch
        };
        let build = Arc::new(Build {
            batch,
            segments,
            table: Arc::new(table),
            visited,
            filter,
            host_visited,
            unfinished: AtomicUsize::new(probe_streams),
            _lease: Mutex::new(lease),
        });
        if !cancel.load(Ordering::Acquire)
            && let (Some(cache), Some(key)) = (&engine.resident_build_cache, cache_key)
        {
            cache.insert(
                key,
                &build,
                cached_batch.expect("cache key pins raw payload"),
            );
        }
        Ok(build)
    }

    /// `side`'s rows where `keep`, as the join's (projected) output; for
    /// semi and anti joins the output columns are one side's.
    fn select(
        join: &HashJoinExec,
        schema: &SchemaRef,
        side: &RecordBatch,
        keep: Vec<bool>,
    ) -> Result<RecordBatch> {
        let kept = filter_record_batch(side, &BooleanArray::from(keep)).map_err(execution)?;
        let rows = kept.num_rows();
        let columns = match join.projection.as_deref() {
            Some(indices) => indices.iter().map(|&i| kept.column(i).clone()).collect(),
            None => kept.columns().to_vec(),
        };
        RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution)
    }

    /// Output rows `rows` long from build rows `build_rows` and probe rows
    /// `probe_rows` (`None`: that side is all NULL, for unmatched rows of an
    /// outer join), in the join's projected order.
    fn gather(
        join: &HashJoinExec,
        schema: &SchemaRef,
        build: &RecordBatch,
        probe: &SchemaRef,
        late: Option<&late::Payload>,
        sides: (Option<&UInt32Array>, Option<(&RecordBatch, &UInt32Array)>),
        rows: usize,
    ) -> Result<RecordBatch> {
        let (build_rows, probe_rows) = sides;
        let left_columns = build.num_columns();
        let all: Vec<usize> = (0..left_columns + probe.fields().len()).collect();
        let indices = join.projection.as_deref().unwrap_or(&all);
        let columns = indices
            .iter()
            .map(|&i| {
                if i < left_columns {
                    match build_rows {
                        Some(r) => take(build.column(i), r, None).map_err(execution),
                        None => Ok(new_null_array(build.column(i).data_type(), rows)),
                    }
                } else {
                    let i = i - left_columns;
                    match probe_rows {
                        Some((batch, r)) => {
                            let array = take(batch.column(i), r, None).map_err(execution)?;
                            match late {
                                Some(payload) => payload.resolve(i, array),
                                None => Ok(array),
                            }
                        }
                        None => Ok(new_null_array(probe.field(i).data_type(), rows)),
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution)
    }
}

/// A device filter's columns of one join side: (program name, column).
type NamedColumns = Vec<(String, usize)>;

/// A batch of the columns some expressions read, with those expressions and
/// a device filter's columns rebound to it.
type Narrowed = (RecordBatch, Vec<Arc<dyn PhysicalExpr>>, NamedColumns);

/// A join's device table over its build keys, with the build marks of a
/// device-marking join and the uploaded build columns of its device filter
/// (rebound to `batch`), and the lease holding their device bytes.
type DeviceTable = (
    DeviceJoinTable,
    Option<VisitedRows>,
    Option<(Arc<DeviceFilter>, DeviceBatch)>,
    StreamLease,
);

/// Device bytes of the table of `join` over `rows` build rows, with a mark for
/// each when it `marks` them, and with `columns` of them for its filter.
fn table_bytes(join: &HashJoinExec, rows: u64, marks: bool, columns: usize) -> u64 {
    let left = join.left().schema();
    let key_bytes = |key: &Arc<dyn PhysicalExpr>| {
        let ty = key.data_type(&left).expect("checked key type");
        u64::from(key_width(&ty).expect("checked key type")) * 4 * rows
    };
    // Empty key uploads are padded to 8 bytes; next still allocates one word.
    let keys: u64 = join.on().iter().map(|(l, _)| key_bytes(l).max(8)).sum();
    let table = (rows * 2).next_power_of_two().max(2) * 4 + keys + 4 * rows.max(1);
    let marks = u64::from(marks) * rows.max(1) * 4;
    // Values (up to two words) and validity per column and row.
    table + marks + rows.max(1) * 12 * columns as u64
}

/// Build `join`'s device table from `batch`, which holds (at least) the
/// columns `exprs` (the build keys) and the device filter's build columns
/// `filter.1` read.
async fn device_table(
    engine: &Arc<Engine>,
    join: &HashJoinExec,
    batch: RecordBatch,
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    filter: Option<(Arc<DeviceFilter>, NamedColumns)>,
    marks: bool,
    cancel: Arc<AtomicBool>,
) -> Result<DeviceTable> {
    let columns = filter.as_ref().map_or(0, |(_, columns)| columns.len());
    let mut lease = engine.resources.stream(1)?;
    lease.device(table_bytes(join, batch.num_rows() as u64, marks, columns))?;
    let (table, visited, filter) = engine
        .run_observed(batch, 0, cancel, None, async move |executor, batch, _| {
            let (keys, valid) = evaluate_keys(&exprs, batch)?;
            let table = executor
                .join_table_async(&join_keys(&keys, &valid))
                .await
                .map_err(execution)?;
            let visited = if marks {
                Some(table.visited_async().await.map_err(execution)?)
            } else {
                None
            };
            let filter = match filter {
                Some((f, columns)) => {
                    let uploaded = f.upload(executor, batch, &columns)?;
                    Some((f, uploaded))
                }
                None => None,
            };
            Ok((table, visited, filter))
        })
        .await?;
    lease.finish(false);
    Ok((table, visited, filter, lease))
}

/// The build columns a device-marking join reads before its end: the
/// columns of the key expressions and of the device filter's build side,
/// concatenated in one batch. Returns that batch, the key expressions and
/// the filter's build columns rebound to it.
fn key_columns(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    exprs: &[Arc<dyn PhysicalExpr>],
    filter: &[(String, usize)],
) -> Result<Narrowed> {
    let columns: BTreeSet<usize> = exprs
        .iter()
        .flat_map(super::dictionary::columns)
        .chain(filter.iter().map(|(_, i)| *i))
        .collect();
    let positions: BTreeMap<usize, usize> = columns
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new))
        .collect();
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let fields = columns
        .iter()
        .map(|&i| schema.fields()[i].clone())
        .collect::<Vec<_>>();
    let values = columns
        .iter()
        .map(|&i| -> Result<ArrayRef> {
            match batches {
                [] => Ok(new_null_array(schema.field(i).data_type(), 0)),
                [batch] => Ok(batch.column(i).clone()),
                _ => concat(
                    &batches
                        .iter()
                        .map(|b| b.column(i).as_ref())
                        .collect::<Vec<_>>(),
                )
                .map_err(execution),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let batch = compact_views(
        RecordBatch::try_new_with_options(
            Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
            values,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution)?,
    )?;
    let exprs = exprs
        .iter()
        .map(|expr| {
            expr.clone()
                .transform_up(|node| {
                    let Some(column) = node.downcast_ref::<Column>() else {
                        return Ok(Transformed::no(node));
                    };
                    let index = positions[&column.index()];
                    Ok(Transformed::yes(
                        Arc::new(Column::new(column.name(), index)) as Arc<dyn PhysicalExpr>,
                    ))
                })
                .map(|t| t.data)
        })
        .collect::<Result<Vec<_>>>()?;
    let filter = filter
        .iter()
        .map(|(name, i)| (name.clone(), positions[i]))
        .collect();
    Ok((batch, exprs, filter))
}

/// The build rows where `keep` (in build order), taken from the collected
/// build `segments`, as a semi/anti join's projected output.
fn select_segments(
    join: &HashJoinExec,
    schema: &SchemaRef,
    segments: &[RecordBatch],
    keep: &[bool],
) -> Result<RecordBatch> {
    let mut kept = Vec::new();
    let mut at = 0;
    for segment in segments {
        let rows = segment.num_rows();
        let mask = keep
            .get(at..at + rows)
            .ok_or_else(|| execution("join build marks shorter than the build side"))?;
        at += rows;
        let count = mask.iter().filter(|&&k| k).count();
        if count == 0 {
            continue;
        }
        let projected = match join.projection.as_deref() {
            Some(indices) => segment.project(indices).map_err(execution)?,
            None => segment.clone(),
        };
        kept.push(if count == rows {
            projected
        } else {
            filter_record_batch(&projected, &BooleanArray::from(mask.to_vec()))
                .map_err(execution)?
        });
    }
    if at != keep.len() {
        return Err(execution("join build marks longer than the build side"));
    }
    let rows = kept.iter().map(RecordBatch::num_rows).sum();
    let columns = (0..schema.fields().len())
        .map(|c| -> Result<ArrayRef> {
            match kept.as_slice() {
                [] => Ok(new_null_array(schema.field(c).data_type(), 0)),
                [batch] => Ok(batch.column(c).clone()),
                _ => concat(
                    &kept
                        .iter()
                        .map(|b| b.column(c).as_ref())
                        .collect::<Vec<_>>(),
                )
                .map_err(execution),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    compact_views(
        RecordBatch::try_new_with_options(
            schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution)?,
    )
}

/// Left semi/anti joins without a filter mark matched build rows on the
/// device; every other join reads its pairs back.
/// Left semi/anti joins that mark build rows on the device: without a
/// filter, or with a [`DeviceFilter`].
fn device_marks(join: &HashJoinExec, device_filter: bool) -> bool {
    (join.filter().is_none() || device_filter)
        && matches!(join.join_type(), JoinType::LeftSemi | JoinType::LeftAnti)
}

/// Joins whose output includes build rows decided only after every probe
/// row: the last probe stream emits them.
fn emits_build_rows(join_type: JoinType) -> bool {
    matches!(
        join_type,
        JoinType::Left | JoinType::Full | JoinType::LeftSemi | JoinType::LeftAnti
    )
}

/// The pairs whose rows pass `filter`, evaluated on the host over the
/// filter's intermediate columns, in chunks.
fn filter_pairs(
    filter: &JoinFilter,
    build: &RecordBatch,
    probe: &RecordBatch,
    matches: JoinMatches,
) -> Result<JoinMatches> {
    const CHUNK: usize = 1 << 16;
    let mut kept = JoinMatches::default();
    for start in (0..matches.probe.len()).step_by(CHUNK) {
        let end = (start + CHUNK).min(matches.probe.len());
        let b = UInt32Array::from(matches.build[start..end].to_vec());
        let p = UInt32Array::from(matches.probe[start..end].to_vec());
        let columns = filter
            .column_indices()
            .iter()
            .map(|c| match c.side {
                JoinSide::Left => take(build.column(c.index), &b, None).map_err(execution),
                JoinSide::Right => take(probe.column(c.index), &p, None).map_err(execution),
                JoinSide::None => Err(execution("join filter over mark columns")),
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = end - start;
        let batch = RecordBatch::try_new_with_options(
            filter.schema().clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .map_err(execution)?;
        let mask = filter.expression().evaluate(&batch)?.into_array(rows)?;
        let mask = mask.as_boolean();
        for k in 0..rows {
            if mask.is_valid(k) && mask.value(k) {
                kept.probe.push(matches.probe[start + k]);
                kept.build.push(matches.build[start + k]);
            }
        }
    }
    Ok(kept)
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
            "CubeHashJoinExec: join_type={}, on=[{}], table=device_key_chained_hash{}, {}, fragment_id={}, device={}",
            join.join_type(),
            on.join(", "),
            if Self::partitioned(join) {
                ", builds=partitioned"
            } else {
                ""
            },
            match join.join_type() {
                _ if DeviceFilter::try_new(join, &self.engine.executor).is_some() => {
                    "filter=device_mark, output=device_visited_build_rows"
                }
                _ if join.filter().is_some() => "filter=host_pairs",
                JoinType::LeftSemi | JoinType::LeftAnti => "output=device_visited_build_rows",
                JoinType::RightSemi | JoinType::RightAnti => "output=device_first_match",
                _ => "gather=host_take",
            },
            self.id,
            self.engine.executor.client.name(),
        )?;
        match &self.cost {
            Some(cost) => write!(f, ", {cost}"),
            None => Ok(()),
        }
    }
}

pub(crate) mod selected;

struct ProbeState {
    selected: Option<selected::Input>,
    late: Option<late::Payload>,
    input: SendableRecordBatchStream,
    shared: SharedBuild,
    /// The build partition this stream joins.
    build_partition: usize,
    source: Arc<dyn ExecutionPlan>,
    engine: Arc<Engine>,
    context: Arc<TaskContext>,
    cancellation: CancelOnDrop,
    observation: Arc<super::observation::Observation>,
    lease: StreamLease,
    schema: SchemaRef,
    batch_size: usize,
    /// Rows of the last request without their pairs, see [`REQUEST_PAIRS`].
    rest: Option<RecordBatch>,
    done: bool,
    /// Left semi/anti: this stream has emitted (or left to another stream)
    /// the build rows.
    finished: bool,
}

impl ProbeState {
    /// One probe request: the next up to [`REQUEST_ROWS`] input rows.
    async fn step(&mut self) -> Result<Option<Vec<RecordBatch>>> {
        let left_side = emits_build_rows(
            *self
                .source
                .downcast_ref::<HashJoinExec>()
                .expect("hash join source")
                .join_type(),
        );
        // A stream of a join that emits build rows ends with one more step
        // that emits them (or leaves them to another stream).
        if self.done && self.rest.is_none() && (self.finished || !left_side) {
            return Ok(None);
        }
        let build = self
            .shared
            .get(|| {
                CubeHashJoinExec::collect_build(
                    self.source.clone(),
                    self.engine.clone(),
                    self.context.clone(),
                    self.cancellation.0.clone(),
                    self.build_partition,
                    Some(self.observation.clone()),
                )
            })
            .await?;
        // A duplicate build needs the original many-match implementation.
        if let Some(mut selected) = self.selected.take()
            && build.table.unique()
        {
            let result = selected.step(self, &build).await;
            self.selected = Some(selected);
            return result;
        }
        let input_start = cubecl::benchmark::Instant::now();
        let mut pending = Vec::from_iter(self.rest.take());
        let mut rows = pending.first().map_or(0, RecordBatch::num_rows);
        let again = rows > 0;
        while !again && !self.done && rows < REQUEST_ROWS {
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
        let join: &HashJoinExec = self.source.downcast_ref().expect("hash join source");
        let join_type = *join.join_type();
        if rows == 0 {
            if !self.done {
                return Ok(Some(Vec::new()));
            }
            return if emits_build_rows(join_type) {
                self.finish(&build).await
            } else {
                Ok(None)
            };
        }
        let mut probe = compact_views(match pending.len() {
            1 => pending.pop().expect("one batch"),
            _ => concat_batches(&self.input.schema(), &pending).map_err(execution)?,
        })?;
        self.observation.add(
            "join_probe_input_ns",
            input_start.elapsed().as_nanos() as u64,
        );
        let device_start = cubecl::benchmark::Instant::now();
        let exprs: Vec<_> = join.on().iter().map(|(_, r)| r.clone()).collect();
        let worker = build.clone();
        let scratch = super::resources::workspace(rows, exprs.len(), 2)?;
        let filtered = join.filter().is_some();
        match join_type {
            JoinType::LeftSemi | JoinType::LeftAnti if !filtered || build.filter.is_some() => {
                self.engine
                    .run_observed(
                        probe,
                        scratch,
                        self.cancellation.0.clone(),
                        Some(self.observation.clone()),
                        async move |executor, batch, _| {
                            let (keys, valid) = evaluate_keys(&exprs, batch)?;
                            let table = &worker.table;
                            let visited = worker.visited.as_ref().expect("left join marks");
                            let keys = join_keys(&keys, &valid);
                            match &worker.filter {
                                None => table.mark_async(&keys, visited).await,
                                Some((filter, build)) => {
                                    let probe = filter.upload(executor, batch, &filter.probe)?;
                                    let pairs = PairFilter {
                                        program: &filter.program,
                                        parameters: &filter.parameters,
                                        build,
                                        probe: &probe,
                                    };
                                    table.mark_filtered(&keys, visited, &pairs).await
                                }
                            }
                            .map_err(execution)
                        },
                    )
                    .await?;
                return Ok(Some(Vec::new()));
            }
            JoinType::RightSemi | JoinType::RightAnti if !filtered => {
                let anti = join_type == JoinType::RightAnti;
                let first = self
                    .engine
                    .run_observed(
                        probe.clone(),
                        scratch,
                        self.cancellation.0.clone(),
                        Some(self.observation.clone()),
                        async move |_, batch, _| {
                            let (keys, valid) = evaluate_keys(&exprs, batch)?;
                            let table = &worker.table;
                            table
                                .probe_first_async(&join_keys(&keys, &valid))
                                .await
                                .map_err(execution)
                        },
                    )
                    .await?;
                let keep: Vec<bool> = first.iter().map(|&b| (b != u32::MAX) != anti).collect();
                let batch = CubeHashJoinExec::select(join, &self.schema, &probe, keep)?;
                return self.emit(vec![batch]);
            }
            _ => {}
        }
        let (matches, paired) = self
            .engine
            .run_observed(
                probe.clone(),
                scratch,
                self.cancellation.0.clone(),
                Some(self.observation.clone()),
                async move |_, batch, _| {
                    let (keys, valid) = evaluate_keys(&exprs, batch)?;
                    let table = &worker.table;
                    let keys = join_keys(&keys, &valid);
                    let probed = table.probe_async(&keys, REQUEST_PAIRS).await;
                    probed.map_err(execution)
                },
            )
            .await?;
        if paired < rows {
            self.rest = Some(probe.slice(paired, rows - paired));
            probe = probe.slice(0, paired);
        }
        self.observation.add(
            "join_probe_device_ns",
            device_start.elapsed().as_nanos() as u64,
        );
        let output_start = cubecl::benchmark::Instant::now();
        let matches = match join.filter() {
            Some(filter) => filter_pairs(filter, &build.batch, &probe, matches)?,
            None => matches,
        };
        if let Some(visited) = &build.host_visited {
            let mut visited = visited
                .lock()
                .map_err(|_| execution("join marks poisoned"))?;
            for &b in &matches.build {
                visited[b as usize] = true;
            }
        }
        let probe_schema = probe.schema();
        let mut out = Vec::new();
        if matches!(
            join_type,
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full
        ) {
            self.observation
                .add("join_pairs", matches.probe.len() as u64);
            let mut start = 0;
            while start < matches.probe.len() {
                let end = (start + self.batch_size).min(matches.probe.len());
                let b = UInt32Array::from(matches.build[start..end].to_vec());
                let p = UInt32Array::from(matches.probe[start..end].to_vec());
                let batch = CubeHashJoinExec::gather(
                    join,
                    &self.schema,
                    &build.batch,
                    &probe_schema,
                    self.late.as_ref(),
                    (Some(&b), Some((&probe, &p))),
                    end - start,
                )?;
                out.push(self.lease.own(batch)?);
                start = end;
            }
        }
        let mut matched = vec![false; probe.num_rows()];
        for &p in &matches.probe {
            matched[p as usize] = true;
        }
        let rest = match join_type {
            // Probe rows without a (filter-passing) match, NULL-extended.
            JoinType::Right | JoinType::Full => {
                let unmatched: UInt32Array = (0..probe.num_rows() as u32)
                    .filter(|&p| !matched[p as usize])
                    .collect::<Vec<_>>()
                    .into();
                let rows = unmatched.len();
                Some(CubeHashJoinExec::gather(
                    join,
                    &self.schema,
                    &build.batch,
                    &probe_schema,
                    None,
                    (None, Some((&probe, &unmatched))),
                    rows,
                )?)
            }
            JoinType::RightSemi | JoinType::RightAnti => {
                let anti = join_type == JoinType::RightAnti;
                let keep = matched.iter().map(|&m| m != anti).collect();
                Some(CubeHashJoinExec::select(join, &self.schema, &probe, keep)?)
            }
            _ => None,
        };
        if let Some(Some(batches)) = rest.map(|b| self.emit(vec![b])).transpose()? {
            out.extend(batches);
        }
        self.observation
            .add("join_output_ns", output_start.elapsed().as_nanos() as u64);
        Ok(Some(out))
    }

    /// At this stream's end, for joins that emit build rows: the last stream
    /// to finish reads the marks and emits the build rows (semi: marked,
    /// anti and outer: unmarked, NULL-extended for outer joins); the others
    /// emit nothing.
    async fn finish(&mut self, build: &Arc<Build>) -> Result<Option<Vec<RecordBatch>>> {
        if self.finished {
            return Ok(None);
        }
        self.finished = true;
        if build.unfinished.fetch_sub(1, Ordering::AcqRel) != 1 {
            return Ok(None);
        }
        let join: &HashJoinExec = self.source.downcast_ref().expect("hash join source");
        let join_type = *join.join_type();
        let visited = match &build.host_visited {
            Some(visited) => visited
                .lock()
                .map_err(|_| execution("join marks poisoned"))?
                .clone(),
            None => {
                let worker = build.clone();
                self.engine
                    .run_observed(
                        RecordBatch::new_empty(build.batch.schema()),
                        0,
                        self.cancellation.0.clone(),
                        None,
                        async move |_, _, _| {
                            let table = &worker.table;
                            table
                                .read_visited_async(
                                    worker.visited.as_ref().expect("left join marks"),
                                )
                                .await
                                .map_err(execution)
                        },
                    )
                    .await?
            }
        };
        let batch = if let Some(segments) = &build.segments {
            let keep: Vec<bool> = match join_type {
                JoinType::LeftSemi => visited,
                _ => visited.into_iter().map(|v| !v).collect(),
            };
            select_segments(join, &self.schema, segments, &keep)?
        } else if join_type == JoinType::LeftSemi {
            CubeHashJoinExec::select(join, &self.schema, &build.batch, visited)?
        } else if join_type == JoinType::LeftAnti {
            let keep = visited.into_iter().map(|v| !v).collect();
            CubeHashJoinExec::select(join, &self.schema, &build.batch, keep)?
        } else {
            let unmatched: UInt32Array = (0..visited.len() as u32)
                .filter(|&b| !visited[b as usize])
                .collect::<Vec<_>>()
                .into();
            let rows = unmatched.len();
            CubeHashJoinExec::gather(
                join,
                &self.schema,
                &build.batch,
                &join.right().schema(),
                None,
                (Some(&unmatched), None),
                rows,
            )?
        };
        self.emit(vec![batch])
    }

    /// `batches` in output batches of at most `batch_size` rows.
    fn emit(&mut self, batches: Vec<RecordBatch>) -> Result<Option<Vec<RecordBatch>>> {
        let mut out = Vec::new();
        for batch in batches {
            self.observation.add("join_pairs", batch.num_rows() as u64);
            let mut start = 0;
            while start < batch.num_rows() {
                let len = self.batch_size.min(batch.num_rows() - start);
                let part = batch.slice(start, len);
                out.push(self.lease.own(part)?);
                start += len;
            }
        }
        Ok(Some(out))
    }
}

/// Data buffers a view column may carry before [`compact_views`] copies it.
const MAX_VIEW_BUFFERS: usize = 8;

/// Bound the data buffers of Utf8View / BinaryView columns. Concatenating
/// view arrays keeps every input's data buffers (the same supplier buffer once
/// per batch, say), `take` and slices keep them all again, and every output
/// batch then walks them for ownership: Q21 at SF 1 spent most of its time
/// there. A column with many buffers first drops repeated ones (one pass over
/// the views, no string copied: Q18's 6M-row build references one buffer 733
/// times), and is copied into compact buffers only when many distinct ones
/// remain.
fn compact_views(batch: RecordBatch) -> Result<RecordBatch> {
    let many = |a: &ArrayRef| match a.data_type() {
        DataType::Utf8View => a.as_string_view().data_buffers().len() > MAX_VIEW_BUFFERS,
        DataType::BinaryView => a.as_binary_view().data_buffers().len() > MAX_VIEW_BUFFERS,
        _ => false,
    };
    if !batch.columns().iter().any(many) {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .map(|a| -> ArrayRef {
            if !many(a) {
                return a.clone();
            }
            match a.data_type() {
                DataType::Utf8View => Arc::new(compact_view(a.as_string_view())),
                _ => Arc::new(compact_view(a.as_binary_view())),
            }
        })
        .collect();
    RecordBatch::try_new(batch.schema(), columns).map_err(execution)
}

fn compact_view<T: ByteViewType + ?Sized>(a: &GenericByteViewArray<T>) -> GenericByteViewArray<T> {
    let buffers = a.data_buffers();
    let mut index = HashMap::new();
    let mut kept: Vec<Buffer> = Vec::new();
    let remap: Vec<u32> = buffers
        .iter()
        .map(|b| {
            *index
                .entry((b.as_ptr() as usize, b.len()))
                .or_insert_with(|| {
                    kept.push(b.clone());
                    kept.len() as u32 - 1
                })
        })
        .collect();
    if kept.len() > MAX_VIEW_BUFFERS {
        return a.gc();
    }
    let views: ScalarBuffer<u128> = a
        .views()
        .iter()
        .map(|&v| {
            // Views of 12 bytes or fewer are inline and carry no buffer
            // index.
            if (v as u32) <= 12 {
                return v;
            }
            let view = ByteView::from(v);
            view.with_buffer_index(remap[view.buffer_index as usize])
                .as_u128()
        })
        .collect();
    // SAFETY: every view points at the same bytes as before, in a buffer
    // equal (same address and length) to the one it referenced.
    unsafe { GenericByteViewArray::new_unchecked(views, kept.into(), a.nulls().cloned()) }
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
        self.engine.borrow_sources(&self.borrowed, &self.source);
        if partition == 0 && chain::is_top(self) {
            let context = FilterReuse::context(self, &context).unwrap_or(context);
            return chain::execute(self, context);
        }
        let join = self.hash_join();
        let build_partition = Self::build_partition(join, partition);
        let shared = self.shared_build(build_partition, Some(partition), &context);
        let context = match &shared.reuse {
            Some((original, scoped)) if original.as_ptr() == Arc::as_ptr(&context) => {
                scoped.clone()
            }
            _ => context,
        };
        let observation = super::observation::Observation::cached(
            &self.observations,
            &self.metrics,
            partition,
            self.engine.profiling_mode,
            self.engine.stage_graph_limit,
            &self.id,
        );
        let exchange = self.exchange.get_or_init(|| late::Exchange::prepare(join));
        let (input, late) = if let Some(exchange) = exchange {
            exchange.input(partition, context.clone(), observation.clone())?
        } else if late::streaming(join) {
            late::input(
                join.right(),
                partition,
                context.clone(),
                observation.clone(),
            )?
        } else {
            (join.right().execute(partition, context.clone())?, None)
        };
        let selected = selected::Input::try_new(join, partition, context.clone())?;
        let state = ProbeState {
            selected,
            late,
            input,
            shared,
            build_partition,
            source: self.source.clone(),
            engine: self.engine.clone(),
            batch_size: context.session_config().batch_size().max(1),
            context,
            cancellation: CancelOnDrop(Arc::new(AtomicBool::new(false))),
            observation: observation.clone(),
            lease: self.engine.resources.stream(1)?,
            schema: self.schema(),
            rest: None,
            done: false,
            finished: false,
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

/// One build-side column as device payload words (I32/Date32/Boolean/F32: one
/// word, Int64, timestamp and Decimal128 narrowed to I64: two) and dense validity.
pub(crate) fn payload_column(array: &ArrayRef) -> Result<crate::join::PayloadColumn> {
    use ::datafusion::arrow::datatypes::{Float32Type, Float64Type};
    let valid = (array.null_count() > 0).then(|| {
        let valid = (0..array.len()).map(|i| u32::from(array.is_valid(i)));
        valid.collect()
    });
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
        DataType::Int64 | DataType::Timestamp(..) => {
            let values = crate::arrow::long_values(array).expect("64-bit integers");
            (crate::input_bytes::copy(values.inner().as_slice()), 2)
        }
        DataType::Float64 => {
            let values = array.as_primitive::<Float64Type>().values().iter();
            let keys: Vec<_> = values.map(|v| crate::arrow::order_key(*v)).collect();
            let keys = arrow_buffer::ScalarBuffer::from(keys);
            (crate::input_bytes::copy(keys.inner().as_slice()), 2)
        }
        DataType::Boolean => {
            let bits: Vec<i32> = crate::arrow::bits(array.as_boolean()).collect();
            let bits = arrow_buffer::ScalarBuffer::from(bits);
            (crate::input_bytes::copy(bits.inner().as_slice()), 1)
        }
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

#[cfg(test)]
mod tests {
    use super::{MAX_VIEW_BUFFERS, compact_views};
    use ::datafusion::arrow::{
        array::{ArrayRef, AsArray, Int32Array, RecordBatch, StringViewArray},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema},
    };
    use std::sync::Arc;

    #[test]
    fn join_keys_share_the_key_arrays_buffers() {
        use super::{JoinKeyColumn, join_keys, key_data};
        use ::datafusion::arrow::array::{Decimal128Array, Int64Array};
        // An offset slice shares too: the owner is the sliced values buffer.
        let int: ArrayRef = Arc::new(Int32Array::from_iter_values(0..10).slice(3, 5));
        let long: ArrayRef = Arc::new(Int64Array::from_iter_values(0..4));
        let decimal: ArrayRef = Arc::new(
            Decimal128Array::from_iter_values([7, 8])
                .with_precision_and_scale(12, 2)
                .unwrap(),
        );
        let keys: Vec<_> = [&int, &long, &decimal]
            .into_iter()
            .map(|a| key_data(a).unwrap())
            .collect();
        let valid = None;
        let join = join_keys(&keys, &valid);
        let source = |a: &ArrayRef| match a.data_type() {
            DataType::Int32 => a
                .as_primitive::<::datafusion::arrow::datatypes::Int32Type>()
                .values()
                .as_ptr()
                .cast::<u8>(),
            _ => a
                .as_primitive::<::datafusion::arrow::datatypes::Int64Type>()
                .values()
                .as_ptr()
                .cast::<u8>(),
        };
        for (i, column) in join.columns.iter().enumerate() {
            let (ptr, len) = match column {
                JoinKeyColumn::I32(v) => (v.as_ptr().cast::<u8>(), v.len() * 4),
                JoinKeyColumn::I64(v) => (v.as_ptr().cast::<u8>(), v.len() * 8),
            };
            let owner = join.owners[i].as_ref().expect("an owner per column");
            assert_eq!((owner.as_ptr(), owner.len()), (ptr, len), "column {i}");
        }
        // Int32 and Int64 keys are the arrays' own values, not copies.
        let JoinKeyColumn::I32(v) = join.columns[0] else {
            panic!()
        };
        assert_eq!(v.as_ptr().cast::<u8>(), source(&int));
        assert_eq!(v, &[3, 4, 5, 6, 7]);
        let JoinKeyColumn::I64(v) = join.columns[1] else {
            panic!()
        };
        assert_eq!(v.as_ptr().cast::<u8>(), source(&long));
        // Decimal keys are narrowed into a new buffer.
        let JoinKeyColumn::I64(v) = join.columns[2] else {
            panic!()
        };
        assert_eq!(v, &[7, 8]);
    }

    #[test]
    fn compact_views_bounds_data_buffers_and_keeps_values() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("s", DataType::Utf8View, true),
        ]));
        let batches: Vec<_> = (0..3 * MAX_VIEW_BUFFERS as i32)
            .map(|i| {
                let s: StringViewArray =
                    [Some(format!("a value longer than twelve bytes {i}")), None]
                        .into_iter()
                        .collect();
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![i, -i])) as ArrayRef,
                        Arc::new(s),
                    ],
                )
                .unwrap()
            })
            .collect();
        let wide = concat_batches(&schema, &batches).unwrap();
        assert!(wide.column(1).as_string_view().data_buffers().len() > MAX_VIEW_BUFFERS);
        let compact = compact_views(wide.clone()).unwrap();
        assert!(compact.column(1).as_string_view().data_buffers().len() <= MAX_VIEW_BUFFERS);
        assert_eq!(compact, wide);
        // Few buffers: returned as is.
        let small = compact_views(batches[0].clone()).unwrap();
        assert!(Arc::ptr_eq(small.column(1), batches[0].column(1)));
    }

    /// Slices of one array share its data buffer: concatenating them repeats
    /// it per slice, and compaction keeps one copy without copying strings.
    #[test]
    fn compact_views_drops_repeated_buffers() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8View, true)]));
        let values: StringViewArray = (0..400)
            .map(|i| match i % 3 {
                0 => Some(format!("a value longer than twelve bytes {i}")),
                1 => Some(format!("short{i}")),
                _ => None,
            })
            .collect();
        let source = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
        let buffer = source.column(0).as_string_view().data_buffers()[0].clone();
        let slices: Vec<_> = (0..40).map(|i| source.slice(i * 10, 10)).collect();
        let wide = concat_batches(&schema, &slices).unwrap();
        assert_eq!(wide.column(0).as_string_view().data_buffers().len(), 40);
        let compact = compact_views(wide.clone()).unwrap();
        let buffers = compact.column(0).as_string_view().data_buffers();
        assert_eq!(buffers.len(), 1);
        assert_eq!(buffers[0].as_ptr(), buffer.as_ptr());
        assert_eq!(compact, wide);
        assert_eq!(compact, source);
    }
}
