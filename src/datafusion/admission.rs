//! Queries under a [`QueryPool`]: they wait for their turn, stop at the
//! timeout, and run again with another plan when memory runs out.
//!
//! [`Planner`] wraps the session's query planner and puts every plan under an
//! [`AdmissionExec`]. That runs it as it is. If the plan exhausts the memory
//! limit, or the limits of device requests, before any row was handed on, the
//! query waits until it is alone, is planned again without the adapter's own
//! operators and with sort-merge joins, whose sorts can spill, and runs again.
//! Its sorts get batches that count only the text they have ([`CompactRule`]).
//! If even that runs out, the last attempt uses fewer partitions and smaller
//! batches. `NOT IN` and joins without an equality stay as they are: DataFusion
//! has no plan for them that spills.
//!
//! Estimating how much a query needs and admitting it only then would avoid
//! some of these runs, but an estimate too low still fails the query and one too
//! high lets it wait for nothing. Running out of memory is the exact signal.
use super::{QueryPool, SharedResourceError, pool::Admitted, yields::CompactRule};
use ::datafusion::{
    common::{
        DataFusionError, Result,
        config::{ConfigNonZeroUsize, ConfigOptions},
        internal_err,
        tree_node::TreeNodeRecursion,
    },
    execution::{
        SendableRecordBatchStream, SessionState, SessionStateBuilder, TaskContext,
        context::QueryPlanner,
    },
    logical_expr::LogicalPlan,
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
        PlanProperties, execute_stream,
        metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        stream::RecordBatchStreamAdapter,
    },
    physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner},
};
use arrow_array::RecordBatch;
use futures::{StreamExt, TryStreamExt, stream};
use std::{
    collections::VecDeque,
    error::Error,
    fmt,
    sync::{Arc, Mutex},
};
use tokio::time::Instant;

/// Rows are handed on only after this many bytes of them, or the last: until
/// then the query can still start over.
const HELD_BACK: usize = 16 << 20;
/// Most partitions and rows of a batch when a query runs again: fewer operators
/// share the memory, and each needs less to do anything at all.
const ATTEMPTS: [(usize, usize); 2] = [(4, 8192), (2, 1024)];

/// Run every query of the session under `pool`.
pub(super) fn install(mut builder: SessionStateBuilder, pool: QueryPool) -> SessionStateBuilder {
    let inner = builder.query_planner().take();
    let mut config = builder.config().take().unwrap_or_default();
    let execution = &mut config.options_mut().execution;
    // Every partition of every sort holds this much to merge its runs. The
    // default of 10 MB, more than a small limit has, would fail any sort.
    execution.sort_spill_reservation_bytes = execution
        .sort_spill_reservation_bytes
        .min(pool.limit() as usize / 64);
    // A file of its own for each batch that a repartition spills. Its tasks open
    // several files when they write at once, and whoever reads one waits for its
    // end, even if the batch it was told of is in another. If the tasks then wait
    // for the reader to take batches, the query stands still for good: with four
    // inputs and two outputs it did in 18 of 20 runs (DataFusion 55.2).
    execution.max_spill_file_size_bytes = ConfigNonZeroUsize::try_new(1).expect("not zero");
    let builder = builder.with_config(config);
    builder.with_query_planner(Arc::new(Planner { inner, pool }))
}

#[derive(Debug)]
struct Planner {
    inner: Option<Arc<dyn QueryPlanner + Send + Sync>>,
    pool: QueryPool,
}

impl Planner {
    async fn plan(
        &self,
        logical: &LogicalPlan,
        session: &dyn ::datafusion::catalog::Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match &self.inner {
            Some(planner) => planner.create_physical_plan(logical, session).await,
            None => {
                DefaultPhysicalPlanner::default()
                    .create_physical_plan(logical, session)
                    .await
            }
        }
    }
}

#[async_trait::async_trait]
impl QueryPlanner for Planner {
    async fn create_physical_plan(
        &self,
        logical: &LogicalPlan,
        session: &dyn ::datafusion::catalog::Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan = self.plan(logical, session).await?;
        if matches!(logical, LogicalPlan::Explain(_)) {
            return Ok(plan);
        }
        // A statement that writes may have written before it failed.
        let writes = matches!(logical, LogicalPlan::Dml(_) | LogicalPlan::Copy(_));
        let retry = session
            .as_any()
            .downcast_ref::<SessionState>()
            .filter(|_| !writes)
            .map(|state| Retry {
                logical: logical.clone(),
                state: state.clone(),
                planner: Planner {
                    inner: self.inner.clone(),
                    pool: self.pool.clone(),
                },
            });
        Ok(Arc::new(AdmissionExec::new(plan, self.pool.clone(), retry)))
    }
}

/// How to run a query that ran out of memory.
struct Retry {
    logical: LogicalPlan,
    state: SessionState,
    planner: Planner,
}

impl Retry {
    async fn plan(
        &self,
        partitions: usize,
        rows: usize,
    ) -> Result<(Arc<dyn ExecutionPlan>, Arc<TaskContext>)> {
        let mut builder = SessionStateBuilder::new_from_existing(self.state.clone());
        let rules = self.state.physical_optimizers().iter();
        let rules = rules.filter(|rule| rule.name() != "cuberel").cloned();
        let rules = rules.chain([Arc::new(CompactRule) as _]);
        let mut config = builder.config().take().unwrap_or_default();
        let defaults = ConfigOptions::default();
        let batch = config.batch_size().min(rows);
        let options = config.options_mut();
        options.optimizer.prefer_hash_join = false;
        options.optimizer.repartition_joins = true;
        options.execution.perfect_hash_join_min_key_density =
            defaults.execution.perfect_hash_join_min_key_density;
        options.execution.perfect_hash_join_small_build_threshold =
            defaults.execution.perfect_hash_join_small_build_threshold;
        // Sort every batch on its own. A sort would copy small ones into one
        // first and cut it again, and count the text of all for each piece.
        options.execution.sort_in_place_threshold_bytes = 0;
        // A sort-merge join needs two partitions to be chosen at all.
        let target = options.execution.target_partitions;
        options.execution.target_partitions = target.clamp(2, partitions);
        let state = builder
            .with_config(config.with_batch_size(batch))
            .with_physical_optimizer_rules(rules.collect())
            .build();
        let plan = self.planner.plan(&self.logical, &state).await?;
        Ok((plan, state.task_ctx()))
    }
}

/// Runs one query under a [`QueryPool`], as one output partition.
///
/// A leaf to whoever walks the plan: [`Self::plan`] gives the one that runs.
/// `EXPLAIN` shows it without this node.
pub struct AdmissionExec {
    run: Arc<Run>,
    properties: Arc<PlanProperties>,
}

struct Run {
    pool: QueryPool,
    /// What runs, or ran last. A failed attempt is dropped from here: its
    /// finished join builds hold memory as long as their plan lives.
    plan: Mutex<Arc<dyn ExecutionPlan>>,
    retry: Option<Retry>,
    metrics: ExecutionPlanMetricsSet,
}

impl AdmissionExec {
    fn new(plan: Arc<dyn ExecutionPlan>, pool: QueryPool, retry: Option<Retry>) -> Self {
        let inner = plan.properties();
        let eq = match plan.output_partitioning().partition_count() {
            1 => inner.eq_properties.clone(),
            // Partitions are merged in no order.
            _ => EquivalenceProperties::new(plan.schema()),
        };
        let properties = PlanProperties::new(
            eq,
            Partitioning::UnknownPartitioning(1),
            inner.emission_type,
            inner.boundedness,
        );
        Self {
            run: Arc::new(Run {
                pool,
                plan: Mutex::new(plan),
                retry,
                metrics: ExecutionPlanMetricsSet::new(),
            }),
            properties: Arc::new(properties),
        }
    }

    /// The plan that runs: after a second run, the one that did.
    pub fn plan(&self) -> Arc<dyn ExecutionPlan> {
        self.run.plan.lock().unwrap().clone()
    }
}

/// A query's rows with its place among the running ones.
struct Output {
    /// Rows held back, to be handed on first.
    ready: VecDeque<RecordBatch>,
    rest: Option<SendableRecordBatchStream>,
    admitted: Option<Admitted>,
    deadline: Option<Instant>,
}

impl Output {
    async fn next(&mut self) -> Option<Result<RecordBatch>> {
        let batch = match self.ready.pop_front() {
            Some(batch) => Some(Ok(batch)),
            None => {
                if let Some(admitted) = &self.admitted {
                    admitted.idle(false);
                }
                let rest = self.rest.as_mut()?;
                match until(self.deadline, rest.next()).await {
                    Ok(batch) => batch,
                    Err(e) => Some(Err(e)),
                }
            }
        };
        if matches!(batch, Some(Ok(_))) && self.rest.is_some() {
            if let Some(admitted) = &self.admitted {
                admitted.idle(true);
            }
        } else if !matches!(batch, Some(Ok(_))) {
            // Free its memory before the next query starts.
            self.rest = None;
            self.admitted = None;
        }
        batch
    }
}

/// The error of a query stopped by [`QueryPool::with_timeout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeLimit;

impl std::fmt::Display for TimeLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the query reached its time limit")
    }
}

impl Error for TimeLimit {}

/// `future`, unless `deadline` comes first.
async fn until<T>(deadline: Option<Instant>, future: impl Future<Output = T>) -> Result<T> {
    let Some(deadline) = deadline else {
        return Ok(future.await);
    };
    match tokio::time::timeout_at(deadline, future).await {
        Ok(value) => Ok(value),
        Err(_) => Err(DataFusionError::External(Box::new(TimeLimit))),
    }
}

/// Whether the query failed for want of memory.
fn exhausted(error: &DataFusionError) -> bool {
    let mut next: Option<&(dyn Error + 'static)> = Some(error);
    while let Some(error) = next {
        if let Some(DataFusionError::ResourcesExhausted(_)) = error.downcast_ref() {
            return true;
        }
        if let Some(SharedResourceError::Exhausted { .. }) = error.downcast_ref() {
            return true;
        }
        next = error.source();
    }
    false
}

impl Run {
    async fn start(self: Arc<Self>, context: Arc<TaskContext>) -> Result<Output> {
        let deadline = self.pool.timeout().map(|t| Instant::now() + t);
        let admitted = until(deadline, self.pool.admit(false)).await?;
        let plan = self.plan.lock().unwrap().clone();
        let mut result = attempt(plan, context, admitted, deadline).await;
        let Some(retry) = &self.retry else {
            return result;
        };
        for (i, (partitions, rows)) in ATTEMPTS.into_iter().enumerate() {
            if !result.as_ref().is_err_and(exhausted) {
                break;
            }
            if i == 0 {
                self.pool.retried();
            }
            MetricBuilder::new(&self.metrics)
                .global_counter("retries")
                .add(1);
            let admitted = until(deadline, self.pool.admit(true)).await?;
            let (plan, context) = until(deadline, retry.plan(partitions, rows)).await??;
            // This frees what the last plan still holds.
            *self.plan.lock().unwrap() = plan.clone();
            self.pool.settle().await;
            result = attempt(plan, context, admitted, deadline).await;
        }
        result
    }
}

/// Run `plan` until it has enough rows, or all, to hand them on.
async fn attempt(
    plan: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    admitted: Admitted,
    deadline: Option<Instant>,
) -> Result<Output> {
    let mut rest = execute_stream(plan, context)?;
    let mut ready = VecDeque::new();
    let mut held = 0;
    while held < HELD_BACK {
        match until(deadline, rest.next()).await? {
            None => {
                return Ok(Output {
                    ready,
                    rest: None,
                    admitted: None,
                    deadline,
                });
            }
            Some(batch) => {
                let batch = batch?;
                held += batch.get_array_memory_size();
                ready.push_back(batch);
            }
        }
    }
    Ok(Output {
        ready,
        rest: Some(rest),
        admitted: Some(admitted),
        deadline,
    })
}

impl fmt::Debug for AdmissionExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmissionExec")
            .field("plan", &self.plan())
            .finish()
    }
}

impl DisplayAs for AdmissionExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AdmissionExec: limit={}", self.run.pool.limit())
    }
}

impl ExecutionPlan for AdmissionExec {
    fn name(&self) -> &'static str {
        "AdmissionExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            internal_err!("AdmissionExec has no children")
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("AdmissionExec has one partition, not {partition}");
        }
        let start = self.run.clone().start(context);
        let rows = stream::once(start)
            .map_ok(|output| {
                stream::unfold(output, |mut output| async move {
                    let batch = output.next().await?;
                    Some((batch, output))
                })
            })
            .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(self.schema(), rows)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.run.metrics.clone_inner())
    }
}
