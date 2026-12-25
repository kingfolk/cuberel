//! Late materialization across chains of device joins (LingoDB's deferred
//! gathers, `docs/experiments/tpch-g9-join-chains.md`).
//!
//! A [`CubeHashJoinExec`] whose input is another one normally receives that
//! join's output fully materialized: every projected column of every pair
//! is gathered on the host with `take`, then this join concatenates its build
//! side again and evaluates its keys. When most of those rows are dropped
//! higher up (Q18's 6M-row inner join below a semi join keeping 399 rows),
//! that work is wasted.
//!
//! The topmost join of a chain instead evaluates the chain itself, bottom
//! up, as relations of row IDs ([`Rel`]): the leaves (inputs that are not
//! chained joins) are collected as they are; an inner join keeps its
//! (build row, probe row) pairs, a semi or anti join the rows it keeps.
//! Each join materializes only the columns its keys (and device filter)
//! read, through the IDs; the top materializes its output columns for its
//! output rows alone. Probing and marking are the same device operations as
//! in the streaming path.
use super::super::{
    dictionary,
    exec::{CancelOnDrop, Engine, execution},
    observation::Observation,
};
use super::{
    CubeHashJoinExec, DeviceFilter, MAX_VIEW_BUFFERS, NamedColumns, Narrowed, REQUEST_PAIRS,
    REQUEST_ROWS, compact_views, device_marks, device_table, evaluate_keys, join_keys,
};
use crate::join::PairFilter;
use ::datafusion::{
    arrow::{
        array::{ArrayRef, AsArray, UInt32Array, new_empty_array},
        compute::{concat, interleave, take},
    },
    common::{
        DataFusionError, JoinType, Result,
        tree_node::{Transformed, TreeNode},
    },
    execution::TaskContext,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties, SendableRecordBatchStream,
        joins::{HashJoinExec, PartitionMode},
        stream::RecordBatchStreamAdapter,
    },
};
use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Schema, SchemaRef};
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

/// A join the chain evaluates as row IDs: one partition on each side and as
/// output, and a join type whose device operation yields the rows without
/// reading payload columns: inner without a filter, right semi/anti without
/// a filter, left semi/anti marked on the device.
pub(super) fn chainable(exec: &CubeHashJoinExec) -> bool {
    let join = exec.hash_join();
    let single = |p: &Arc<dyn ExecutionPlan>| p.output_partitioning().partition_count() == 1;
    if !single(join.left()) || !single(join.right()) {
        return false;
    }
    if !matches!(
        join.partition_mode(),
        PartitionMode::CollectLeft | PartitionMode::Partitioned
    ) {
        return false;
    }
    match join.join_type() {
        JoinType::Inner | JoinType::RightSemi | JoinType::RightAnti => join.filter().is_none(),
        JoinType::LeftSemi | JoinType::LeftAnti => device_marks(
            join,
            DeviceFilter::try_new(join, &exec.engine.executor).is_some(),
        ),
        _ => false,
    }
}

fn chained(plan: &Arc<dyn ExecutionPlan>) -> Option<&CubeHashJoinExec> {
    plan.downcast_ref::<CubeHashJoinExec>()
        .filter(|exec| chainable(exec))
}

/// Whether `exec` evaluates a chain: it is chainable and so is an input.
pub(super) fn is_top(exec: &CubeHashJoinExec) -> bool {
    exec.engine.join_chains
        && chainable(exec)
        && exec
            .hash_join()
            .children()
            .into_iter()
            .any(|c| chained(c).is_some())
}

/// The rows of one chain input, collected as they came.
struct Source {
    late: Option<super::late::Payload>,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    /// Row index after each batch.
    ends: Vec<usize>,
    rows: usize,
    /// Columns concatenated once for large gathers.
    whole: Mutex<HashMap<usize, ArrayRef>>,
}

impl Source {
    fn new(
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        late: Option<super::late::Payload>,
    ) -> Result<Self> {
        let batches: Vec<_> = batches.into_iter().filter(|b| b.num_rows() > 0).collect();
        let mut ends = Vec::with_capacity(batches.len());
        let mut rows = 0usize;
        for batch in &batches {
            rows += batch.num_rows();
            ends.push(rows);
        }
        if rows > u32::MAX as usize {
            return Err(execution("join chain input exceeds the U32 row limit"));
        }
        Ok(Self {
            late,
            schema,
            batches,
            ends,
            rows,
            whole: Mutex::new(HashMap::new()),
        })
    }
    fn whole(&self, c: usize) -> Result<ArrayRef> {
        if let Some(a) = self.whole.lock().unwrap().get(&c) {
            return Ok(a.clone());
        }
        let array = match self.batches.as_slice() {
            [] => new_empty_array(self.schema.field(c).data_type()),
            [batch] => batch.column(c).clone(),
            batches => concat(
                &batches
                    .iter()
                    .map(|b| b.column(c).as_ref())
                    .collect::<Vec<_>>(),
            )
            .map_err(execution)?,
        };
        let array = compact_column(&self.schema, c, array)?;
        self.whole.lock().unwrap().insert(c, array.clone());
        Ok(array)
    }
    /// Column `c` at rows `ids`: a few rows are picked out of their batches,
    /// many are taken from the concatenated column.
    ///
    /// Picked strings and binaries keep the data buffers of every batch they
    /// come from. When those are more than [`compact_views`] keeps, it would
    /// copy the strings again for every output batch, so they are taken from
    /// the concatenated column instead, which is compacted once. Probe-side
    /// IDs ascend and touch a batch or two; build-side IDs touch any batch.
    fn column(&self, c: usize, ids: Option<&[u32]>) -> Result<ArrayRef> {
        let Some(ids) = ids else {
            return self.whole(c);
        };
        let taken = |source: ArrayRef| {
            take(source.as_ref(), &UInt32Array::from(ids.to_vec()), None).map_err(execution)
        };
        if ids.len().saturating_mul(8) >= self.rows || self.batches.len() == 1 {
            return taken(self.whole(c)?);
        }
        let mut used = vec![usize::MAX; self.batches.len()];
        let mut arrays = Vec::new();
        let locations = ids
            .iter()
            .map(|&id| {
                let id = id as usize;
                let batch = self.ends.partition_point(|&end| end <= id);
                let start = if batch == 0 { 0 } else { self.ends[batch - 1] };
                if used[batch] == usize::MAX {
                    used[batch] = arrays.len();
                    arrays.push(self.batches[batch].column(c).as_ref());
                }
                (used[batch], id - start)
            })
            .collect::<Vec<_>>();
        if arrays.is_empty() {
            return Ok(new_empty_array(self.schema.field(c).data_type()));
        }
        let buffers: usize = arrays
            .iter()
            .map(|a| match a.data_type() {
                DataType::Utf8View => a.as_string_view().data_buffers().len(),
                DataType::BinaryView => a.as_binary_view().data_buffers().len(),
                _ => 0,
            })
            .sum();
        if buffers > MAX_VIEW_BUFFERS {
            return taken(self.whole(c)?);
        }
        let picked = interleave(&arrays, &locations).map_err(execution)?;
        compact_column(&self.schema, c, picked)
    }
}

/// `array` (column `c` of `schema`) with its view buffers bounded.
fn compact_column(schema: &SchemaRef, c: usize, array: ArrayRef) -> Result<ArrayRef> {
    let rows = array.len();
    let batch = RecordBatch::try_new_with_options(
        Arc::new(Schema::new(vec![schema.field(c).clone()])),
        vec![array],
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .map_err(execution)?;
    Ok(compact_views(batch)?.column(0).clone())
}

/// Rows of a chain stage as row IDs into its inputs.
enum Rel {
    Leaf(Source),
    /// An inner join's pairs, then its projection of left ++ right columns.
    Pairs {
        left: Arc<Rel>,
        right: Arc<Rel>,
        build: Vec<u32>,
        probe: Vec<u32>,
        columns: Vec<usize>,
    },
    /// A semi or anti join's kept rows of one input, then its projection.
    Select {
        input: Arc<Rel>,
        rows: Vec<u32>,
        columns: Vec<usize>,
    },
}

/// `ids[i]` for each `i` in `at` (`at = None`: every ID).
fn compose(ids: &[u32], at: Option<&[u32]>) -> Vec<u32> {
    match at {
        None => ids.to_vec(),
        Some(at) => at.iter().map(|&i| ids[i as usize]).collect(),
    }
}

impl Rel {
    fn rows(&self) -> usize {
        match self {
            Self::Leaf(source) => source.rows,
            Self::Pairs { probe, .. } => probe.len(),
            Self::Select { rows, .. } => rows.len(),
        }
    }
    fn width(&self) -> usize {
        match self {
            Self::Leaf(source) => source.schema.fields().len(),
            Self::Pairs { columns, .. } | Self::Select { columns, .. } => columns.len(),
        }
    }
    /// Column `c` at rows `at` (all rows when `None`).
    fn column(&self, c: usize, at: Option<&[u32]>) -> Result<ArrayRef> {
        match self {
            Self::Leaf(source) => {
                let array = source.column(c, at)?;
                match &source.late {
                    Some(late) => late.resolve(c, array),
                    None => Ok(array),
                }
            }
            Self::Pairs {
                left,
                right,
                build,
                probe,
                columns,
            } => {
                let k = columns[c];
                let width = left.width();
                if k < width {
                    left.column(k, Some(&compose(build, at)))
                } else {
                    right.column(k - width, Some(&compose(probe, at)))
                }
            }
            Self::Select {
                input,
                rows,
                columns,
            } => input.column(columns[c], Some(&compose(rows, at))),
        }
    }
    /// Every row of `columns` (of `schema`) in one batch, with `exprs` and
    /// `named` (program name, column) rebound to it.
    fn narrow(
        &self,
        schema: &SchemaRef,
        exprs: &[Arc<dyn PhysicalExpr>],
        named: &[(String, usize)],
    ) -> Result<Narrowed> {
        narrow_with(self.rows(), |i| self.column(i, None), schema, exprs, named)
    }
    /// The row of `self` and the columns `columns` read, reduced to the
    /// relation below with the fewest rows that still holds all of them:
    /// `(relation, its column for each of columns, self row -> its row)`.
    /// `None` when that is `self` itself. Joins on Q18's 6M lineitem pairs
    /// keyed by an orders column then work on the 1.5M orders rows.
    fn origin(self: &Arc<Self>, columns: &BTreeSet<usize>) -> Option<Origin> {
        // Walk down while every column comes from one input.
        let mut path: Vec<(Arc<Rel>, BTreeMap<usize, usize>)> =
            vec![(self.clone(), columns.iter().map(|&c| (c, c)).collect())];
        loop {
            let (rel, map) = path.last().expect("path");
            let next = match &**rel {
                Self::Leaf(_) => None,
                Self::Pairs {
                    left,
                    right,
                    columns,
                    ..
                } => {
                    let width = left.width();
                    let inner: Vec<usize> = map.values().map(|&c| columns[c]).collect();
                    if inner.iter().all(|&k| k < width) {
                        Some((left.clone(), 0))
                    } else if inner.iter().all(|&k| k >= width) {
                        Some((right.clone(), width))
                    } else {
                        None
                    }
                    .map(|(below, base)| {
                        let map = map.iter().map(|(&o, &c)| (o, columns[c] - base)).collect();
                        (below, map)
                    })
                }
                Self::Select { input, columns, .. } => Some((
                    input.clone(),
                    map.iter().map(|(&o, &c)| (o, columns[c])).collect(),
                )),
            };
            match next {
                Some(level) => path.push(level),
                None => break,
            }
        }
        // The fewest rows; the deepest of equals (a leaf reads its columns
        // without gathering them).
        let depth = (0..path.len()).rev().min_by_key(|&d| path[d].0.rows())?;
        // Equal rows pay off only where the columns need no gather.
        let below = &path[depth].0;
        if depth == 0 || below.rows() == self.rows() && !matches!(**below, Self::Leaf(_)) {
            return None;
        }
        let mut ids: Option<Vec<u32>> = None;
        for (rel, map) in &path[..depth] {
            let step: &[u32] = match &**rel {
                Self::Pairs {
                    left,
                    build,
                    probe,
                    columns,
                    ..
                } => {
                    let c = *map.values().next().expect("a column");
                    if columns[c] < left.width() {
                        build
                    } else {
                        probe
                    }
                }
                Self::Select { rows, .. } => rows,
                Self::Leaf(_) => unreachable!("a leaf has nothing below"),
            };
            ids = Some(match ids {
                None => step.to_vec(),
                Some(ids) => ids.iter().map(|&i| step[i as usize]).collect(),
            });
        }
        let (rel, map) = path.swap_remove(depth);
        Some(Origin {
            rel,
            map,
            ids: ids.expect("a level below"),
        })
    }
}

/// See [`Rel::origin`].
struct Origin {
    rel: Arc<Rel>,
    /// Column of the original relation -> column of `rel`.
    map: BTreeMap<usize, usize>,
    /// Row of the original relation -> row of `rel`.
    ids: Vec<u32>,
}

impl Origin {
    fn narrow(
        &self,
        schema: &SchemaRef,
        exprs: &[Arc<dyn PhysicalExpr>],
        named: &[(String, usize)],
    ) -> Result<Narrowed> {
        narrow_with(
            self.rel.rows(),
            |i| self.rel.column(self.map[&i], None),
            schema,
            exprs,
            named,
        )
    }
}

/// The columns `exprs` and `named` (program name, column) read.
fn read_columns(exprs: &[Arc<dyn PhysicalExpr>], named: &[(String, usize)]) -> BTreeSet<usize> {
    exprs
        .iter()
        .flat_map(dictionary::columns)
        .chain(named.iter().map(|(_, i)| *i))
        .collect()
}

/// `rows` rows of the columns `exprs` and `named` read (of `schema`, each
/// from `column`) in one batch, with `exprs` and `named` rebound to it.
fn narrow_with(
    rows: usize,
    column: impl Fn(usize) -> Result<ArrayRef>,
    schema: &SchemaRef,
    exprs: &[Arc<dyn PhysicalExpr>],
    named: &[(String, usize)],
) -> Result<Narrowed> {
    let columns = read_columns(exprs, named);
    let positions: BTreeMap<usize, usize> = columns
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new))
        .collect();
    let fields = columns
        .iter()
        .map(|&i| schema.fields()[i].clone())
        .collect::<Vec<_>>();
    let values = columns
        .iter()
        .map(|&i| column(i))
        .collect::<Result<Vec<_>>>()?;
    let batch = RecordBatch::try_new_with_options(
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        values,
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .map_err(execution)?;
    let exprs = exprs
        .iter()
        .map(|expr| {
            expr.clone()
                .transform_up(|node| {
                    let Some(column) = node.downcast_ref::<Column>() else {
                        return Ok(Transformed::no(node));
                    };
                    Ok(Transformed::yes(Arc::new(Column::new(
                        column.name(),
                        positions[&column.index()],
                    ))
                        as Arc<dyn PhysicalExpr>))
                })
                .map(|t| t.data)
        })
        .collect::<Result<Vec<_>>>()?;
    let named = named
        .iter()
        .map(|(name, i)| (name.clone(), positions[i]))
        .collect();
    Ok((batch, exprs, named))
}

/// Probe requests of one chain stage in flight at once (the default number
/// of device request slots; the engine's gate is the actual bound).
const CONCURRENT_REQUESTS: usize = 4;

/// The pairs of a chain stage, which it keeps to its end: 8 bytes each. In the
/// 4 GB of a browser they may need no more than the adapter's memory: there, a
/// failed allocation ends the program, and the query never returns.
struct Held {
    pairs: AtomicU64,
    limit: u64,
}
impl Held {
    fn new(engine: &Engine) -> Self {
        Self {
            pairs: AtomicU64::new(0),
            limit: match cfg!(target_pointer_width = "32") {
                true => engine.resources.limits().max_host_bytes,
                false => u64::MAX,
            },
        }
    }
    fn add(&self, pairs: usize) -> Result<()> {
        let before = self.pairs.fetch_add(pairs as u64, Ordering::Relaxed);
        let bytes = (before + pairs as u64).saturating_mul(8);
        super::super::resources::check("host_bytes", bytes, self.limit)
    }
}

/// What a chain stage's device operation found for its probe rows.
enum Found {
    Pairs(Vec<u32>, Vec<u32>),
    Kept(Vec<u32>),
    Marked,
    /// Each probe row's first match (`u32::MAX` for none).
    First(Vec<u32>),
}

/// Evaluate `plan`: a chained join as row IDs, anything else collected.
fn evaluate(
    plan: Arc<dyn ExecutionPlan>,
    parent: Arc<Observation>,
    context: Arc<TaskContext>,
    cancel: Arc<AtomicBool>,
) -> BoxFuture<'static, Result<Arc<Rel>>> {
    async move {
        let Some(exec) = chained(&plan) else {
            let (stream, late) = super::late::input(&plan, 0, context, parent)?;
            let stream_schema = stream.schema();
            let batches: Vec<RecordBatch> = stream.try_collect().await?;
            return Ok(Arc::new(Rel::Leaf(Source::new(
                stream_schema,
                batches,
                late,
            )?)));
        };
        let observation = observation(exec);
        stage(
            exec.source.clone(),
            exec.engine.clone(),
            observation,
            context,
            cancel,
        )
        .await
    }
    .boxed()
}

/// One chained join: evaluate both inputs, build the device table from the
/// left side's key columns, run the right side's key columns through it.
async fn stage(
    source: Arc<dyn ExecutionPlan>,
    engine: Arc<Engine>,
    observation: Arc<Observation>,
    context: Arc<TaskContext>,
    cancel: Arc<AtomicBool>,
) -> Result<Arc<Rel>> {
    let join: &HashJoinExec = source.downcast_ref().expect("hash join source");
    let start = cubecl::benchmark::Instant::now();
    let (left, right) = futures::try_join!(
        evaluate(
            join.left().clone(),
            observation.clone(),
            context.clone(),
            cancel.clone()
        ),
        evaluate(
            join.right().clone(),
            observation.clone(),
            context,
            cancel.clone()
        ),
    )?;
    observation.add("join_build_collect_ns", start.elapsed().as_nanos() as u64);
    observation.input(right.rows());
    let join_type = *join.join_type();
    let filter = match join_type {
        JoinType::LeftSemi | JoinType::LeftAnti => {
            DeviceFilter::try_new(join, &engine.executor).map(Arc::new)
        }
        _ => None,
    };
    let marks = matches!(join_type, JoinType::LeftSemi | JoinType::LeftAnti);
    let start = cubecl::benchmark::Instant::now();
    let build_exprs: Vec<_> = join.on().iter().map(|(l, _)| l.clone()).collect();
    let build_named = filter.as_ref().map_or(&[][..], |f| &f.build[..]);
    // A marking join reads its build rows through their marks alone, so it
    // can mark the rows of the relation its build columns come from.
    let build_origin = marks
        .then(|| left.origin(&read_columns(&build_exprs, build_named)))
        .flatten();
    let (build_batch, build_exprs, filter_build) = match &build_origin {
        Some(origin) => origin.narrow(&join.left().schema(), &build_exprs, build_named)?,
        None => left.narrow(&join.left().schema(), &build_exprs, build_named)?,
    };
    let probe_exprs: Vec<_> = join.on().iter().map(|(_, r)| r.clone()).collect();
    let probe_named: NamedColumns = filter.as_ref().map_or_else(Vec::new, |f| f.probe.clone());
    let probe_origin = (!marks)
        .then(|| right.origin(&read_columns(&probe_exprs, &probe_named)))
        .flatten();
    observation.add("join_build_prepare_ns", start.elapsed().as_nanos() as u64);
    let start = cubecl::benchmark::Instant::now();
    let (table, visited, filter, _lease) = device_table(
        &engine,
        join,
        build_batch,
        build_exprs,
        filter.map(|f| (f, filter_build)),
        marks,
        cancel.clone(),
    )
    .await?;
    observation.add("join_build_table_ns", start.elapsed().as_nanos() as u64);
    let start = cubecl::benchmark::Instant::now();
    // A probe whose key columns come from a smaller relation probes that
    // relation's rows for their first match instead, when a first match is
    // all this join reads: semi and anti joins, and inner joins on unique
    // build keys. Its rows then take their row's match through the IDs.
    let probe_origin = probe_origin.filter(|_| join_type != JoinType::Inner || table.unique());
    let (probe_batch, probe_exprs, filter_probe) = match &probe_origin {
        Some(origin) => origin.narrow(&join.right().schema(), &probe_exprs, &probe_named)?,
        None => right.narrow(&join.right().schema(), &probe_exprs, &probe_named)?,
    };
    let first_only = probe_origin.is_some();
    if build_origin.is_some() || first_only {
        observation.add("join_chain_origins", 1);
    }
    observation.add("join_build_prepare_ns", start.elapsed().as_nanos() as u64);
    let start = cubecl::benchmark::Instant::now();
    let table = Arc::new((table, visited, filter));
    let filter_probe = Arc::new(filter_probe);
    let probe_rows = probe_batch.num_rows();
    let mut found = match join_type {
        _ if first_only => Found::First(Vec::new()),
        JoinType::Inner => Found::Pairs(Vec::new(), Vec::new()),
        JoinType::RightSemi | JoinType::RightAnti => Found::Kept(Vec::new()),
        _ => Found::Marked,
    };
    // Requests run concurrently, as the streaming path's do on their lanes;
    // the engine's gate bounds how many are on the device at once.
    let held = Arc::new(Held::new(&engine));
    let requests = (0..probe_rows).step_by(REQUEST_ROWS).map(|offset| {
        let rows = REQUEST_ROWS.min(probe_rows - offset);
        let request = probe_batch.slice(offset, rows);
        let scratch = super::super::resources::workspace(rows, probe_exprs.len(), 2);
        let exprs = probe_exprs.clone();
        let worker = table.clone();
        let filter_probe = filter_probe.clone();
        let held = held.clone();
        let engine = engine.clone();
        let cancel = cancel.clone();
        let observation = observation.clone();
        async move {
            let scratch = scratch?;
            let result = engine
                .run_observed(
                    request,
                    scratch,
                    cancel.clone(),
                    Some(observation.clone()),
                    async move |executor, batch, _| {
                        let (keys, valid) = evaluate_keys(&exprs, batch)?;
                        let keys = join_keys(&keys, &valid);
                        let (table, visited, filter) = &*worker;
                        match join_type {
                            _ if first_only => {
                                let first = table.probe_first_async(&keys).await;
                                Ok(Found::First(first.map_err(execution)?))
                            }
                            JoinType::Inner => {
                                let part = table.probe_async(&keys, REQUEST_PAIRS).await;
                                let (mut all, mut at) = part.map_err(execution)?;
                                held.add(all.probe.len())?;
                                while at < batch.num_rows() {
                                    let rest = batch.slice(at, batch.num_rows() - at);
                                    let (keys, valid) = evaluate_keys(&exprs, &rest)?;
                                    let keys = join_keys(&keys, &valid);
                                    let part = table.probe_async(&keys, REQUEST_PAIRS).await;
                                    let (part, rows) = part.map_err(execution)?;
                                    held.add(part.probe.len())?;
                                    all.build.extend(part.build);
                                    all.probe.extend(part.probe.iter().map(|p| p + at as u32));
                                    at += rows;
                                }
                                Ok(Found::Pairs(all.build, all.probe))
                            }
                            JoinType::RightSemi | JoinType::RightAnti => {
                                let first = table.probe_first_async(&keys).await;
                                let first = first.map_err(execution)?;
                                let anti = join_type == JoinType::RightAnti;
                                Ok(Found::Kept(
                                    (0..first.len() as u32)
                                        .filter(|&i| (first[i as usize] != u32::MAX) != anti)
                                        .collect(),
                                ))
                            }
                            _ => {
                                let visited = visited.as_ref().expect("left join marks");
                                match filter {
                                    None => table.mark_async(&keys, visited).await,
                                    Some((filter, build)) => {
                                        let probe =
                                            filter.upload(executor, batch, &filter_probe)?;
                                        let pairs = PairFilter {
                                            program: &filter.program,
                                            parameters: &filter.parameters,
                                            build,
                                            probe: &probe,
                                        };
                                        table.mark_filtered(&keys, visited, &pairs).await
                                    }
                                }
                                .map_err(execution)?;
                                Ok(Found::Marked)
                            }
                        }
                    },
                )
                .await?;
            Ok::<_, DataFusionError>((offset, result))
        }
    });
    let results: Vec<(usize, Found)> = futures::stream::iter(requests)
        .buffered(CONCURRENT_REQUESTS)
        .try_collect()
        .await?;
    for (offset, result) in results {
        let base = offset as u32;
        match (&mut found, result) {
            (Found::Pairs(build, probe), Found::Pairs(b, p)) => {
                build.extend(b);
                probe.extend(p.into_iter().map(|p| p + base));
            }
            (Found::Kept(kept), Found::Kept(k)) => kept.extend(k.into_iter().map(|k| k + base)),
            (Found::Marked, Found::Marked) => {}
            (Found::First(first), Found::First(f)) => first.extend(f),
            _ => return Err(execution("join chain request result differs")),
        }
    }
    if let (Found::First(first), Some(origin)) = (&found, &probe_origin) {
        let matched = |i: usize| first[origin.ids[i] as usize] != u32::MAX;
        let rows = 0..origin.ids.len();
        found = match join_type {
            JoinType::Inner => {
                let probe: Vec<u32> = rows.filter(|&i| matched(i)).map(|i| i as u32).collect();
                let build = probe
                    .iter()
                    .map(|&i| first[origin.ids[i as usize] as usize])
                    .collect();
                Found::Pairs(build, probe)
            }
            _ => {
                let anti = join_type == JoinType::RightAnti;
                Found::Kept(
                    rows.filter(|&i| matched(i) != anti)
                        .map(|i| i as u32)
                        .collect(),
                )
            }
        };
    }
    let rel = match found {
        Found::First(_) => unreachable!("first matches become pairs or kept rows"),
        Found::Pairs(build, probe) => {
            observation.add("join_pairs", probe.len() as u64);
            let all = left.width() + right.width();
            Rel::Pairs {
                columns: join
                    .projection
                    .as_deref()
                    .map_or_else(|| (0..all).collect(), <[usize]>::to_vec),
                left,
                right,
                build,
                probe,
            }
        }
        Found::Kept(rows) => {
            observation.add("join_pairs", rows.len() as u64);
            Rel::Select {
                columns: join
                    .projection
                    .as_deref()
                    .map_or_else(|| (0..right.width()).collect(), <[usize]>::to_vec),
                input: right,
                rows,
            }
        }
        Found::Marked => {
            let worker = table.clone();
            let marked = engine
                .run_observed(
                    RecordBatch::new_empty(join.left().schema()),
                    0,
                    cancel,
                    None,
                    async move |_, _, _| {
                        let (table, visited, _) = &*worker;
                        table
                            .read_visited_async(visited.as_ref().expect("left join marks"))
                            .await
                            .map_err(execution)
                    },
                )
                .await?;
            let anti = join_type == JoinType::LeftAnti;
            let rows: Vec<u32> = match &build_origin {
                Some(origin) => (0..origin.ids.len() as u32)
                    .filter(|&i| marked[origin.ids[i as usize] as usize] != anti)
                    .collect(),
                None => (0..marked.len() as u32)
                    .filter(|&i| marked[i as usize] != anti)
                    .collect(),
            };
            observation.add("join_pairs", rows.len() as u64);
            Rel::Select {
                columns: join
                    .projection
                    .as_deref()
                    .map_or_else(|| (0..left.width()).collect(), <[usize]>::to_vec),
                input: left,
                rows,
            }
        }
    };
    observation.add("join_probe_device_ns", start.elapsed().as_nanos() as u64);
    Ok(Arc::new(rel))
}

/// The metrics of `exec`'s (only) partition.
fn observation(exec: &CubeHashJoinExec) -> Arc<Observation> {
    Observation::cached(
        &exec.observations,
        &exec.metrics,
        0,
        exec.engine.profiling_mode,
        exec.engine.stage_graph_limit,
        &exec.id,
    )
}

/// The top of a chain: evaluate it, then gather its output columns for its
/// output rows, in batches of at most `batch_size` rows.
pub(super) fn execute(
    exec: &CubeHashJoinExec,
    context: Arc<TaskContext>,
) -> Result<SendableRecordBatchStream> {
    let source = exec.source.clone();
    let engine = exec.engine.clone();
    let schema = exec.schema();
    let batch_size = context.session_config().batch_size().max(1);
    let observation = observation(exec);
    let joins = chain_size(exec.hash_join()) as u64;
    let cancellation = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let mut lease = engine.resources.stream(1)?;
    let out_schema = schema.clone();
    let output = observation.clone();
    let stream = futures::stream::once(async move {
        let result = async {
            let rel = stage(
                source,
                engine,
                output.clone(),
                context,
                cancellation.0.clone(),
            )
            .await?;
            let start = cubecl::benchmark::Instant::now();
            let rows = rel.rows();
            let mut out = Vec::new();
            for begin in (0..rows).step_by(batch_size) {
                let end = (begin + batch_size).min(rows);
                let at: Vec<u32> = (begin as u32..end as u32).collect();
                let columns = (0..out_schema.fields().len())
                    .map(|c| rel.column(c, Some(&at)))
                    .collect::<Result<Vec<_>>>()?;
                let batch = compact_views(
                    RecordBatch::try_new_with_options(
                        out_schema.clone(),
                        columns,
                        &RecordBatchOptions::new().with_row_count(Some(end - begin)),
                    )
                    .map_err(execution)?,
                )?;
                out.push(lease.own(batch)?);
            }
            output.add("join_chain_joins", joins);
            output.add("join_output_ns", start.elapsed().as_nanos() as u64);
            Ok::<_, DataFusionError>(out)
        }
        .await;
        lease.finish(result.is_err());
        drop(cancellation);
        result
    })
    .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
    .try_flatten();
    Ok(observation.stream(Box::pin(RecordBatchStreamAdapter::new(schema, stream))))
}

/// Joins evaluated by the chain rooted at `join`.
fn chain_size(join: &HashJoinExec) -> usize {
    1 + join
        .children()
        .into_iter()
        .filter_map(|c| chained(c))
        .map(|exec| chain_size(exec.hash_join()))
        .sum::<usize>()
}
