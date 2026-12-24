//! An aggregate over a join that looks its rows up in the join's table and
//! never reads the pairs back.
//!
//! The aggregate reads the probe side's rows itself. For every request, the
//! device matches the probe keys and gathers the build columns that the
//! aggregate reads. The probe rows of a table in memory can stay on the device
//! ([`InputCache`]), with their keys.
use super::{
    dictionary::Dictionary,
    exec::{Engine, execution},
    global::{GlobalPlan, Snapshot, merge},
    group::{accumulates_on, request_bytes},
    input_cache::{InputCache, StreamColumn, StreamKey, WindowCache},
    join::{Build, CubeHashJoinExec},
    narrow::widen,
    nested::{evaluate, pipeline},
    observation::Observation,
    resources::StreamLease,
};
use crate::{
    AggregateValue, DeviceBatch, Executor, Expr, ExprId, ExprNode, KernelProgram,
    abi::BindingLayout, arrow::ArrowBatch, pipeline::PipelineCache, resident::Plane,
};
use ::datafusion::{
    common::{JoinType, Result},
    execution::TaskContext,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, ReplaceChildrenOptions,
        SendableRecordBatchStream,
        filter::FilterExec,
        joins::HashJoinExec,
        projection::{ProjectionExec, ProjectionExpr},
    },
};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::Schema as ArrowSchema;
use std::{
    fmt,
    sync::{Arc, Mutex, atomic::AtomicBool},
};

/// Rows of a request over a snapshot, at most.
const MAX_ROWS: u64 = 1 << 21;

/// Name of the device-only match column of a fused lookup.
const MATCHED: &str = "__cuberel_join_matched";
/// Names of the probe keys, by position, that are uploaded with the rows.
const PROBE_KEY: &str = "__cuberel_probe_key_";

/// A fused lookup (TPC-H D2): the region's input is a device inner join whose
/// build keys are proven unique, so each probe row matches at most once, or
/// a right semi/anti join (D3), which only asks whether a match exists. The
/// aggregate then reads probe batches directly; per request the probe keys
/// are matched on the device and the build columns the aggregate reads are
/// gathered on the device into probe-aligned planes. The pairs never come
/// back to the host. The first predicate tests a match flag.
pub(crate) struct LookupPlan {
    join: Arc<dyn ExecutionPlan>,
    probe: Vec<Input>,
    build: Vec<Input>,
    keys: Vec<Arc<dyn PhysicalExpr>>,
    /// The memory snapshot whose own arrays the probe side streams, when the
    /// keys are columns of it: its uploads may enter the input cache.
    pub(crate) snapshot: Option<(Arc<Snapshot>, Arc<StreamKey>)>,
    /// Filters of the probe rows alone, which pass before their keys are looked
    /// up: a match of a row that they drop is not worth its random reads.
    before: Option<KernelProgram>,
    /// The match predicate, then the other filters of the plan.
    pub(crate) predicates: Vec<crate::KernelProgram>,
}
/// A column that the programs of an aggregate read from one side of a join.
struct Input {
    /// In the programs.
    name: String,
    /// In the schema of its side.
    column: usize,
    ty: crate::DataType,
    /// The strings, which are read as codes.
    dictionary: Option<Arc<Dictionary>>,
}
impl Input {
    fn array(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        let array = batch.column(self.column);
        match &self.dictionary {
            Some(dictionary) => dictionary.encode(array).map_err(execution),
            None => Ok(array.clone()),
        }
    }
}

impl LookupPlan {
    /// For a grouped aggregate, when the device can run it.
    pub(crate) fn grouped(plan: &GlobalPlan, executor: &Executor) -> Option<Self> {
        Self::new(plan, executor).filter(|lookup| {
            crate::join::looks_up_on(executor, lookup.keys.len())
                && accumulates_on(plan, &lookup.predicates, executor)
        })
    }

    /// For a global aggregate over the rows of a table in memory, which the
    /// input cache keeps.
    pub(crate) fn global(plan: &GlobalPlan, engine: &Engine) -> Option<Self> {
        engine.input_cache.as_ref()?;
        Self::new(plan, &engine.executor).filter(|lookup| {
            lookup.snapshot.is_some()
                && crate::join::looks_up_on(&engine.executor, lookup.keys.len())
                && pipeline(plan, &lookup.predicates).binds_on(&engine.executor)
        })
    }

    fn new(plan: &GlobalPlan, executor: &Executor) -> Option<Self> {
        let exec = plan.input.downcast_ref::<CubeHashJoinExec>()?;
        let join = exec.hash_join();
        if join.filter().is_some() {
            return None;
        }
        if join.right().output_partitioning().partition_count() != 1 {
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
            let input = |column| {
                Some(Input {
                    name: field.name().clone(),
                    column,
                    ty: super::capability::device_type(field.data_type()).ok()?,
                    dictionary: plan.dictionaries.get(&c).cloned(),
                })
            };
            match origins[c] {
                super::lineage::Origin::Right(i) => probe.push(input(i)?),
                super::lineage::Origin::Left(i) => {
                    // Build payloads are gathered in their input type; a column
                    // the plan narrows (an Int64 proven to fit Int32) is bound
                    // narrower than the payload.
                    if plan.device_schema.field(pos).data_type() != field.data_type() {
                        return None;
                    }
                    build.push(input(i)?);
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
        let matched = crate::Field::new(MATCHED, crate::DataType::I32);
        let schema = crate::Schema::from_fields(&[matched], &[]).ok()?;
        // There are no constants, and a validity plane would be one more buffer.
        let flag = crate::col(MATCHED);
        let zero = flag.clone().wrapping(crate::Arithmetic::Sub, flag.clone());
        let matched = if anti {
            flag.eq_expr(zero)
        } else {
            flag.ne_expr(zero)
        };
        let matched = crate::prepare(&matched, &schema).ok()?;
        // An anti join keeps the rows without a match: those that a filter
        // drops are to be told apart from them.
        let (first, then): (Vec<_>, Vec<_>) = plan.filter_programs.iter().cloned().partition(|f| {
            let own = |c: &crate::Field| probe.iter().any(|p| p.name == c.name());
            !anti && !f.has_integer_arithmetic() && f.schema().columns().iter().all(own)
        });
        let before = before(&first, join, executor);
        let mut predicates = vec![matched];
        predicates.extend(if before.is_some() {
            then
        } else {
            plan.filter_programs.clone()
        });
        let keys: Vec<_> = join.on().iter().map(|(_, r)| r.clone()).collect();
        let snapshot = probe_stream(plan, join.right(), &probe, &keys);
        Some(Self {
            join: plan.input.clone(),
            probe,
            build,
            snapshot,
            keys,
            before,
            predicates,
        })
    }

    fn join(&self) -> &CubeHashJoinExec {
        self.join.downcast_ref().expect("lookup join")
    }

    /// Builds the table of the join. `lease` holds its payload.
    pub(crate) async fn open(
        self: &Arc<Self>,
        lease: &mut StreamLease,
        context: Arc<TaskContext>,
        canceled: Arc<AtomicBool>,
    ) -> Result<Lookup> {
        let build = self.join().build_future(context, canceled).await?;
        if !build.table.unique() && !self.build.is_empty() {
            // The plan proved the build keys unique on the same snapshot;
            // anything else is a bug.
            return Err(execution("fused lookup found duplicate build keys"));
        }
        let rows = build.batch.num_rows() as u64;
        let words = |input: &Input| 2 + u64::from(input.ty == crate::DataType::I64);
        let payload_bytes = self.build.iter().map(|input| rows * 4 * words(input)).sum();
        lease.device(payload_bytes)?;
        Ok(Lookup {
            plan: self.clone(),
            build,
            payload: Mutex::new(None),
            payload_bytes,
        })
    }

    /// The probe rows, for an input that is no snapshot.
    pub(crate) fn probe(&self, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        self.join().hash_join().right().execute(0, context)
    }

    /// The probe rows `start..start + len` of the snapshot.
    pub(crate) fn rows(
        &self,
        snapshot: &Snapshot,
        start: usize,
        len: usize,
    ) -> Result<RecordBatch> {
        let schema = self.join().hash_join().right().schema();
        let batch = |(rows, columns): (usize, Vec<ArrayRef>)| {
            let options = RecordBatchOptions::new().with_row_count(Some(rows));
            let columns = columns.iter().zip(schema.fields());
            let columns = columns.map(|(column, field)| widen(column, field.data_type()));
            let columns = columns.collect::<Result<_>>()?;
            RecordBatch::try_new_with_options(schema.clone(), columns, &options).map_err(execution)
        };
        let parts = snapshot.parts(start, len).into_iter().map(batch);
        let parts = parts.collect::<Result<Vec<_>>>()?;
        match &parts[..] {
            [one] => Ok(one.clone()),
            _ => ::datafusion::arrow::compute::concat_batches(&schema, &parts).map_err(execution),
        }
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

/// Of the rows of the probe side, a filter that keeps fewer runs below the join.
const FEW: f64 = 1.0 / 32.0;

/// `plan` with the filters of its join's probe side above that join, when the
/// probe rows are those of a table in memory: an aggregate then reads the rows
/// that the input cache keeps, instead of filtering them, reading them back and
/// uploading what is left for every query.
pub(crate) fn pull_filters(
    plan: &GlobalPlan,
    engine: &Arc<Engine>,
) -> Option<Arc<dyn ExecutionPlan>> {
    engine.input_cache.as_ref()?;
    let exec = plan.input.downcast_ref::<CubeHashJoinExec>()?;
    let join = exec.hash_join();
    if !matches!(
        join.join_type(),
        JoinType::Inner | JoinType::RightSemi | JoinType::RightAnti
    ) || join.filter().is_some()
    {
        return None;
    }
    // Few rows are fetched sooner than the whole table is looked up.
    if super::estimate::kept_fraction(join.right()).is_some_and(|kept| kept < FEW) {
        return None;
    }
    // Down to the table: its column for each one of the probe side, and the
    // filters over its columns.
    let mut table = join.right().clone();
    let mut columns: Vec<usize> = (0..table.schema().fields().len()).collect();
    let mut filters: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
    while super::global::snapshot(&table).is_none() {
        // The input of a node, and its column for each output of the node.
        let (input, map) = if let Some(region) = table.downcast_ref::<super::CubeExec>() {
            table = region.source_plan();
            continue;
        } else if let Some(filter) = table.downcast_ref::<FilterExec>() {
            if filter.fetch().is_some() {
                return None;
            }
            let all = || (0..filter.input().schema().fields().len()).collect();
            let map = filter
                .projection()
                .as_ref()
                .map_or_else(all, |p| p.to_vec());
            (filter.input().clone(), map)
        } else {
            let projection = table.downcast_ref::<ProjectionExec>()?;
            // Not a column: past the schema.
            let column =
                |e: &ProjectionExpr| e.expr.downcast_ref().map_or(usize::MAX, Column::index);
            let map = projection.expr().iter().map(column).collect();
            (projection.input().clone(), map)
        };
        columns = columns.into_iter().map(|c| map[c]).collect();
        if columns.contains(&usize::MAX) {
            return None;
        }
        filters = moved(filters, &map, &input.schema())?;
        if let Some(filter) = table.downcast_ref::<FilterExec>() {
            filters.push(filter.predicate().clone());
        }
        table = input;
    }
    if filters.is_empty() {
        return None;
    }
    let schema = table.schema();
    let (build, probe): (Vec<_>, Vec<_>) = join.on().iter().cloned().unzip();
    let on = build.into_iter().zip(moved(probe, &columns, &schema)?);
    let joined = HashJoinExec::try_new(
        join.left().clone(),
        table,
        on.collect(),
        None,
        join.join_type(),
        None,
        *join.partition_mode(),
        join.null_equality(),
        join.null_aware,
    );
    let joined = CubeHashJoinExec::try_new(Arc::new(joined.ok()?), engine.clone()).ok()?;
    let schema = joined.schema();
    let left = schema.fields().len() - joined.hash_join().right().schema().fields().len();
    let above: Vec<usize> = (left..schema.fields().len()).collect();
    let filters = moved(filters, &above, &schema)?;
    let filter = ::datafusion::physical_expr::conjunction(filters);
    let filtered = FilterExec::try_new(filter, Arc::new(joined)).ok()?;
    let projection = join.projection.as_ref();
    let output = plan.input.schema();
    let output = output.fields().iter().enumerate().map(|(i, field)| {
        let c = projection.map_or(i, |p| p[i]);
        let c = if c < left {
            c
        } else {
            left + columns[c - left]
        };
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(c).name(), c));
        (column, field.name().clone())
    });
    let output: Vec<_> = output.collect();
    let mut root: Arc<dyn ExecutionPlan> =
        Arc::new(ProjectionExec::try_new(output, Arc::new(filtered)).ok()?);
    for node in plan.nodes.iter().rev() {
        let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        root = node.clone().replace_children(vec![root], options).ok()?;
    }
    Some(root)
}

/// `exprs` with column `c` replaced by column `map[c]` of `schema`.
fn moved(
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    map: &[usize],
    schema: &ArrowSchema,
) -> Option<Vec<Arc<dyn PhysicalExpr>>> {
    let moved = exprs.iter().map(|e| super::shared::remap(e, map, schema));
    moved.collect()
}

/// One program that is TRUE where all of `filters` are and no key is NULL, and
/// never NULL itself, when the device can run it.
fn before(
    filters: &[KernelProgram],
    join: &HashJoinExec,
    executor: &Executor,
) -> Option<KernelProgram> {
    if filters.is_empty() {
        return None;
    }
    let filters: Vec<_> = filters.iter().collect();
    let (merged, roots) = crate::expr::merge_programs(&filters).ok()?;
    let mut nodes: Vec<ExprNode> = merged
        .nodes()
        .iter()
        .map(|node| super::global::node_of(&merged, node.op()))
        .collect();
    let mut push = |node| {
        nodes.push(node);
        ExprId::new(nodes.len() - 1)
    };
    let mut terms = Vec::new();
    for root in roots {
        let null = push(ExprNode::IsNull(root));
        terms.extend([push(ExprNode::Not(null)), root]);
    }
    let mut columns = merged.schema().columns().to_vec();
    // The first key has the validity of all of them (`Lookup::upload`).
    let probe = join.right().schema();
    if join
        .on()
        .iter()
        .any(|(_, k)| k.nullable(&probe).unwrap_or(true))
    {
        let name = format!("{PROBE_KEY}0");
        let ty = super::capability::device_type(&join.on()[0].1.data_type(&probe).ok()?).ok()?;
        columns.push(crate::Field::new(&name, ty).with_nullable(true));
        let key = push(ExprNode::Column(name));
        let null = push(ExprNode::IsNull(key));
        terms.push(push(ExprNode::Not(null)));
    }
    let all = terms.into_iter().reduce(|a, b| push(ExprNode::And(a, b)))?;
    let schema = crate::Schema::from_fields(&columns, merged.schema().parameters()).ok()?;
    let program = crate::prepare(&Expr::from_nodes(nodes, all), &schema).ok()?;
    let buffers = BindingLayout::new(&program).buffers().len();
    (buffers <= executor.max_buffers()).then_some(program)
}

/// The snapshot below the probe side, and what identifies its uploads.
fn probe_stream(
    plan: &GlobalPlan,
    side: &Arc<dyn ExecutionPlan>,
    probe: &[Input],
    keys: &[Arc<dyn PhysicalExpr>],
) -> Option<(Arc<Snapshot>, Arc<StreamKey>)> {
    let snapshot = Arc::new(super::global::snapshot(side)?);
    let schema = side.schema();
    let mut columns = Vec::with_capacity(probe.len() + keys.len());
    for input in probe {
        // A stored column's payload also depends on its base.
        let base = plan.stored.get(&input.name).map_or(0, |s| s.storage.base());
        let ty = plan.device_schema.field_with_name(&input.name).ok()?;
        columns.push(StreamColumn {
            source: input.column,
            name: input.name.clone(),
            data_type: ty.data_type().clone(),
            dictionary: input.dictionary.clone(),
            base,
        });
    }
    for (i, key) in keys.iter().enumerate() {
        let source = key.downcast_ref::<Column>()?.index();
        columns.push(StreamColumn {
            source,
            name: format!("{PROBE_KEY}{i}"),
            data_type: schema.field(source).data_type().clone(),
            dictionary: None,
            base: 0,
        });
    }
    let key = StreamKey::of(&snapshot, columns, None);
    Some((snapshot, key))
}

/// The table of a join during one execution.
pub(crate) struct Lookup {
    pub(crate) plan: Arc<LookupPlan>,
    build: Arc<Build>,
    /// The build columns, once uploaded.
    payload: Mutex<Option<crate::join::BuildPayload>>,
    /// Device bytes of the build columns.
    payload_bytes: u64,
}

impl Lookup {
    /// Device bytes of a request of `rows` probe rows: those of the aggregate,
    /// the build columns, the probe keys, the first match and both planes of
    /// every build column.
    pub(crate) fn bytes(&self, plan: &GlobalPlan, rows: u64) -> u64 {
        let columns = self.plan.keys.len() + 1 + self.plan.build.len();
        request_bytes(plan, plan.filter_programs.len(), rows)
            + self.payload_bytes
            + rows * 12 * columns as u64
    }

    /// Rows of a request over a snapshot, whose uploads the input cache keeps
    /// by their ranges: the same for every execution.
    pub(crate) fn request_rows(&self, plan: &GlobalPlan, engine: &Engine) -> usize {
        let budget = engine.executor.budget().max_device_bytes;
        let budget = budget.min(engine.resources.limits().max_device_bytes / 2);
        let mut rows = 1 << engine.executor.max_pipeline_rows().min(MAX_ROWS).ilog2();
        while rows > 1 && self.bytes(plan, rows) > budget {
            rows /= 2;
        }
        rows as usize
    }

    /// The columns and keys that the lookup reads of the probe rows `batch`,
    /// on the device.
    pub(crate) fn upload(
        &self,
        plan: &GlobalPlan,
        executor: &Executor,
        batch: &RecordBatch,
        observation: &Observation,
    ) -> Result<DeviceBatch> {
        let lookup = &self.plan;
        let _prepare = observation.prepare.timer();
        let fields = lookup.probe.iter().map(|input| {
            let field = plan.input_schema.field_with_name(&input.name);
            field.cloned().map(Arc::new)
        });
        let fields = fields.collect::<std::result::Result<Vec<_>, _>>();
        let arrays = lookup.probe.iter().map(|input| input.array(batch));
        let input = RecordBatch::try_new_with_options(
            Arc::new(ArrowSchema::new(fields.map_err(execution)?)),
            arrays.collect::<Result<_>>()?,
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
        let device = executor.upload(&host).map_err(execution)?;
        let keys = executor
            .upload_probe_keys(&super::join::join_keys(&keys, &valid))
            .map_err(execution)?;
        // The first key has the validity of all of them.
        let mut valid = keys.valid;
        let columns = keys.columns.into_iter().zip(keys.widths).enumerate();
        let planes = columns.map(|(i, (values, width))| Plane {
            name: format!("{PROBE_KEY}{i}"),
            ty: if width == 2 {
                crate::DataType::I64
            } else {
                crate::DataType::I32
            },
            nullable: valid.is_some(),
            values,
            valid: valid.take(),
        });
        device.with_planes(planes.collect()).map_err(execution)
    }

    /// `probe` with the matches of its rows and the build columns.
    pub(crate) fn matches(
        &self,
        plan: &GlobalPlan,
        executor: &Executor,
        probe: &DeviceBatch,
    ) -> Result<DeviceBatch> {
        let lookup = &self.plan;
        let build = &self.build.table;
        let mut keys = crate::join::ProbeKeys {
            columns: Vec::with_capacity(lookup.keys.len()),
            widths: Vec::with_capacity(lookup.keys.len()),
            valid: None,
        };
        for i in 0..lookup.keys.len() {
            let Some((ty, values, valid)) = probe.plane(&format!("{PROBE_KEY}{i}")) else {
                break; // No rows.
            };
            keys.columns.push(values);
            keys.widths.push(1 + u32::from(ty == crate::DataType::I64));
            keys.valid = keys.valid.or(valid);
        }
        if let Some(filter) = &lookup.before {
            // Its planes hold one word a row, 1 for TRUE.
            let passed = executor
                .submit_resident_expression(filter, probe, &plan.parameters)
                .map_err(execution)?;
            keys.valid = passed.values;
        }
        let mut payload = self
            .payload
            .lock()
            .map_err(|_| execution("join payload poisoned"))?;
        let payload = match &*payload {
            Some(payload) => payload,
            None => {
                let columns = lookup
                    .build
                    .iter()
                    .map(|input| super::join::payload_column(&input.array(&self.build.batch)?));
                let columns = columns.collect::<Result<Vec<_>>>()?;
                payload.insert(build.payload(columns).map_err(execution)?)
            }
        };
        let rows = probe.row_count() as usize;
        let found = build.lookup(rows, &keys, payload).map_err(execution)?;
        let mut planes = vec![Plane {
            name: MATCHED.to_string(),
            ty: crate::DataType::I32,
            nullable: false,
            values: found.flag,
            valid: None,
        }];
        for (input, (values, valid)) in lookup.build.iter().zip(found.columns) {
            planes.push(Plane {
                name: input.name.clone(),
                ty: input.ty,
                nullable: valid.is_some(),
                values,
                valid,
            });
        }
        probe.with_planes(planes).map_err(execution)
    }
}

/// A global aggregate over the join, whose probe rows are ranges of a snapshot.
pub(crate) async fn aggregate(
    (plan, lookup): (&Arc<GlobalPlan>, &Arc<LookupPlan>),
    engine: &Arc<Engine>,
    (lease, context): (&mut StreamLease, Arc<TaskContext>),
    canceled: Arc<AtomicBool>,
    observation: Arc<Observation>,
    states: &mut [AggregateValue],
) -> Result<()> {
    let (snapshot, stream) = lookup.snapshot.clone().expect("checked when planned");
    let lookup = Arc::new(lookup.open(lease, context, canceled.clone()).await?);
    let request = lookup.request_rows(plan, engine);
    let mut cache = WindowCache::new(engine.input_cache.as_ref().expect("checked when planned"));
    let evaluated = Arc::new((
        pipeline(plan, &lookup.plan.predicates),
        PipelineCache::default(),
    ));
    for start in (0..snapshot.rows).step_by(request) {
        let rows = (snapshot.rows - start).min(request);
        observation.input(rows);
        let pin = InputCache::range(&engine.executor, &stream, start, rows);
        let resident = cache.cache().get(&pin.key);
        let (part, scratch) = match &resident {
            Some(_) => (RecordBatch::new_empty(Arc::new(ArrowSchema::empty())), 0),
            None => {
                let columns = lookup.plan.probe.len() + lookup.plan.keys.len();
                let scratch = super::resources::aggregate_workspace(rows, columns, 0)?;
                (lookup.plan.rows(&snapshot, start, rows)?, scratch)
            }
        };
        let hit = resident.is_some();
        observation.add(
            if hit {
                "input_cache_hits"
            } else {
                "input_cache_misses"
            },
            1,
        );
        let (worker, lookup) = (plan.clone(), lookup.clone());
        let (evaluated, observed) = (evaluated.clone(), observation.clone());
        let least = lookup.bytes(&worker, rows as u64);
        let (values, device) = engine
            .run_observed(
                part,
                scratch,
                canceled.clone(),
                Some(observation.clone()),
                async move |executor, batch, lease| {
                    lease.device(least)?;
                    let probe = match resident {
                        Some(probe) => probe,
                        None => lookup.upload(&worker, executor, batch, &observed)?,
                    };
                    let joined = lookup.matches(&worker, executor, &probe)?;
                    let run = evaluate(
                        &worker,
                        &evaluated,
                        executor,
                        joined,
                        (lease, least),
                        &observed,
                    );
                    Ok((run.await?, probe))
                },
            )
            .await?;
        observation.add("join_lookups", 1);
        if hit {
            cache.hit(pin.key);
        } else {
            cache.miss(pin, device);
        }
        merge(&plan.kinds, states, values)?;
    }
    cache.commit();
    Ok(())
}
