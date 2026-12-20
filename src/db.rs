//! An embedded SQL database: open a connection, query files and tables.
//!
//! ```no_run
//! let db = cuberel::connect()?;
//! println!("{}", db.sql("SELECT count(*) FROM 'hits.parquet'")?.table()?);
//! # Ok::<(), cuberel::db::Error>(())
//! ```
//!
//! A connection picks its settings itself: all processors, 60% of the memory
//! and, where there is one, the Metal device ([`Connection::device`] says which
//! and why). [`Config`] changes them.
mod error;
mod machine;
mod statements;

pub use ::datafusion::common::{ParamValues, ScalarValue};
pub use error::{Error, ErrorKind, Result};
pub use machine::parse_size;
pub use statements::split_statements;

use crate::datafusion::{
    AdapterOptions, AdmissionExec, ColumnCache, ProfiledQuery, QueryPool, QueryPoolStats,
    QueryProfile, enable_parquet, register,
};
use ::datafusion::{
    arrow::util::pretty::pretty_format_batches_with_schema,
    common::{DataFusionError, stats::Precision},
    datasource::MemTable,
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    logical_expr::{LogicalPlan, Statement},
    physical_plan::{
        ExecutionPlan, displayable, execute_stream,
        statistics::{StatisticsArgs, StatisticsContext},
    },
    prelude::{SessionConfig, SessionContext},
};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use futures::{
    FutureExt, SinkExt, StreamExt, TryStreamExt,
    channel::{mpsc, oneshot},
};
use std::{
    fmt,
    panic::AssertUnwindSafe,
    path::PathBuf,
    sync::{Arc, Weak},
    time::Duration,
};
use tokio::{runtime::Runtime, sync::watch, task::AbortHandle};

/// Batches of one result waiting to be read.
const AHEAD: usize = 4;
/// Rows per batch of a registered table.
const TABLE_BATCH_ROWS: usize = 8192;

/// Open an in-memory database with the default [`Config`].
pub fn connect() -> Result<Connection> {
    Config::new().connect()
}

/// Where a connection runs the operators that can use a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Metal where this machine has it, otherwise the CPU.
    #[default]
    Auto,
    Cpu,
    /// Fail to connect without a Metal device.
    Metal,
}

/// The device of a connection and why it was chosen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// `"metal"` or `"cpu"`.
    pub name: &'static str,
    pub reason: String,
}

/// Settings of a [`Connection`]. Each has a default that suits the machine.
#[derive(Clone, Debug, Default)]
pub struct Config {
    memory_limit: Option<u64>,
    threads: Option<usize>,
    device: DeviceChoice,
    timeout: Option<Duration>,
    spill_directory: Option<PathBuf>,
}

impl Config {
    pub fn new() -> Self {
        Self::default()
    }

    /// At most `bytes` for queries and caches together. By default 60% of the
    /// memory of the machine, or of the container.
    pub fn memory_limit(mut self, bytes: u64) -> Self {
        self.memory_limit = Some(bytes);
        self
    }

    /// Threads that run queries. By default one per processor.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    pub fn device(mut self, device: DeviceChoice) -> Self {
        self.device = device;
        self
    }

    /// Stop each query that takes longer.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Where queries that exceed the memory limit write temporary files. By
    /// default the system's temporary directory.
    pub fn spill_directory(mut self, path: impl Into<PathBuf>) -> Self {
        self.spill_directory = Some(path.into());
        self
    }

    /// Open an in-memory database.
    pub fn connect(self) -> Result<Connection> {
        let threads = match self.threads {
            Some(0) => return Err(Error::user("a connection needs at least one thread")),
            Some(threads) => threads,
            None => std::thread::available_parallelism().map_or(1, |n| n.get()),
        };
        let limit = self
            .memory_limit
            .unwrap_or_else(|| machine::memory() / 10 * 6);
        if limit == 0 {
            return Err(Error::user("the memory limit must not be zero"));
        }
        let (options, device) = machine::open(self.device, limit)?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(threads)
            .thread_name("cuberel")
            .enable_all()
            .build()
            .map_err(|e| Error::from(DataFusionError::IoError(e)))?;
        let mut pool = QueryPool::new(limit);
        if let Some(timeout) = self.timeout {
            pool = pool.with_timeout(timeout);
        }
        let mut env = RuntimeEnvBuilder::new().with_memory_pool(Arc::new(pool.clone()));
        if let Some(path) = self.spill_directory {
            env = env.with_temp_file_path(path);
        }
        // Queries take memory back from the cache, so it may grow far.
        let columns = ColumnCache::new(limit / 4 * 3);
        let context = context(threads, env, options, &columns)?;
        Ok(Connection {
            inner: Arc::new(Inner {
                runtime: Some(runtime),
                context,
                pool,
                device,
                threads,
                interrupt: watch::channel(()).0,
            }),
        })
    }
}

fn context(
    threads: usize,
    env: RuntimeEnvBuilder,
    options: AdapterOptions,
    columns: &ColumnCache,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new()
        .with_target_partitions(threads)
        .with_information_schema(true);
    // Without one, TIMESTAMPTZ is a timestamp that forgot its zone.
    config.options_mut().execution.time_zone = Some("UTC".into());
    let builder = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_runtime_env(env.build_arc()?);
    let state = register(builder, options).build();
    Ok(enable_parquet(
        SessionContext::new_with_state(state),
        columns,
    ))
}

/// An open database. Clones share its tables, caches and memory limit, and may
/// run queries at the same time.
#[derive(Clone)]
pub struct Connection {
    inner: Arc<Inner>,
}

struct Inner {
    /// Taken when the last clone goes.
    runtime: Option<Runtime>,
    context: SessionContext,
    pool: QueryPool,
    device: Device,
    threads: usize,
    interrupt: watch::Sender<()>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // A connection may be dropped inside another runtime, which must not
        // wait for this one.
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl fmt::Debug for Connection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Connection")
            .field("device", &self.inner.device)
            .field("threads", &self.inner.threads)
            .field("memory", &self.inner.pool.stats())
            .finish_non_exhaustive()
    }
}

impl Connection {
    /// Run one SQL statement. A query's rows are computed as they are read;
    /// any other statement has taken effect when this returns.
    ///
    /// Blocks the thread. Use [`Self::sql_async`] in asynchronous code.
    pub fn sql(&self, sql: &str) -> Result<Rows> {
        futures::executor::block_on(self.sql_async(sql))
    }

    /// [`Self::sql`] without blocking the thread. Read the rows with
    /// [`Rows::next_batch`]. Works on any executor.
    pub async fn sql_async(&self, sql: &str) -> Result<Rows> {
        self.start(sql, None).await
    }

    /// [`Self::sql`] with values for `$1` and `$2`, or for `$name` and
    /// `$other`. They are never read as SQL.
    ///
    /// ```
    /// # let db = cuberel::connect()?;
    /// let values = vec![cuberel::db::ScalarValue::from(2_i64)];
    /// let rows = db.sql_with("SELECT $1 + 1 AS n", values)?;
    /// # assert!(rows.table()?.contains("3"));
    /// # Ok::<(), cuberel::db::Error>(())
    /// ```
    pub fn sql_with(&self, sql: &str, values: impl Into<ParamValues>) -> Result<Rows> {
        futures::executor::block_on(self.sql_with_async(sql, values))
    }

    /// [`Self::sql_with`] without blocking the thread.
    pub async fn sql_with_async(&self, sql: &str, values: impl Into<ParamValues>) -> Result<Rows> {
        self.start(sql, Some(values.into())).await
    }

    async fn start(&self, sql: &str, values: Option<ParamValues>) -> Result<Rows> {
        let (head, started) = oneshot::channel();
        let (batches, rows) = mpsc::channel(AHEAD);
        let task = Task {
            context: self.inner.context.clone(),
            sql: sql.to_owned(),
            values,
            settings: self.settings(),
        };
        let mut last = batches.clone();
        let interrupted = self.inner.interrupt.subscribe();
        let work = async move {
            let mut head = Some(head);
            let ended = run(&task, &mut head, batches, interrupted).await;
            match (ended, head.take()) {
                (Err(error), Some(head)) => drop(head.send(Err(error))),
                (ended, _) => drop(last.send(ended.map(|()| None)).await),
            }
        };
        let abort = self.runtime().spawn(work).abort_handle();
        // Until the rows take it over, a caller that goes away stops the query.
        let abort = AbortOnDrop(abort);
        let head = started
            .await
            .map_err(|_| Error::internal("the query ended without an answer"))??;
        Ok(Rows {
            schema: head.schema,
            plan: head.plan,
            batches: rows,
            done: false,
            _abort: abort,
            _connection: self.clone(),
        })
    }

    /// Run every statement of `script`, and drop their rows.
    pub fn execute(&self, script: &str) -> Result<()> {
        let (mut statements, last) = split_statements(script);
        // The last one may come without a semicolon.
        statements.extend(Some(last).filter(|last| !last.is_empty()));
        for statement in statements {
            for batch in self.sql(&statement)? {
                batch?;
            }
        }
        Ok(())
    }

    /// Make `batches` a table named `name`, in place of a table of that name.
    pub fn register(&self, name: &str, schema: SchemaRef, batches: Vec<RecordBatch>) -> Result<()> {
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let share = rows.div_ceil(self.inner.threads).max(TABLE_BATCH_ROWS);
        let mut partitions = vec![Vec::new()];
        let mut held = 0;
        for batch in batches {
            let mut at = 0;
            while at < batch.num_rows() {
                if held >= share {
                    partitions.push(Vec::new());
                    held = 0;
                }
                let take = TABLE_BATCH_ROWS.min(batch.num_rows() - at);
                partitions.last_mut().unwrap().push(batch.slice(at, take));
                at += take;
                held += take;
            }
        }
        let table = MemTable::try_new(schema, partitions)?;
        self.inner.context.deregister_table(name)?;
        self.inner.context.register_table(name, Arc::new(table))?;
        Ok(())
    }

    /// Stop every query of this connection that runs now. They end with
    /// [`ErrorKind::Interrupted`].
    pub fn interrupt(&self) {
        self.inner.interrupt.send_replace(());
    }

    /// Which device queries use, and why.
    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// Memory held now, and the limit.
    pub fn memory(&self) -> QueryPoolStats {
        self.inner.pool.stats()
    }

    /// Plan a query and tell where each operator would run, without running it.
    pub fn explain(&self, sql: &str) -> Result<QueryProfile> {
        let query = self.profiled(sql)?;
        Ok(query.explain_gpu())
    }

    /// Run a query once; returns its rows and how the time was spent.
    pub fn profile(&self, sql: &str) -> Result<(Vec<RecordBatch>, QueryProfile)> {
        let query = self.profiled(sql)?;
        let analysis = self.wait(sql, async move { query.analyze().await })?;
        Ok((analysis.batches, analysis.profile))
    }

    fn profiled(&self, sql: &str) -> Result<ProfiledQuery> {
        let (context, text) = (self.inner.context.clone(), sql.to_owned());
        self.wait(
            sql,
            async move { ProfiledQuery::plan(&context, &text).await },
        )
    }

    /// The DataFusion session, for everything this type has no method for.
    /// Its queries run on the caller's Tokio runtime.
    pub fn context(&self) -> &SessionContext {
        &self.inner.context
    }

    fn runtime(&self) -> &Runtime {
        (self.inner.runtime.as_ref()).expect("the runtime lives as long as its connection")
    }

    fn settings(&self) -> String {
        format!(
            "cuberel {} on {}-{}, device {}, {} threads, memory limit {} MiB",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            self.inner.device.name,
            self.inner.threads,
            self.inner.pool.stats().limit_bytes >> 20,
        )
    }

    fn wait<T: Send + 'static>(
        &self,
        sql: &str,
        work: impl Future<Output = ::datafusion::error::Result<T>> + Send + 'static,
    ) -> Result<T> {
        let (send, receive) = oneshot::channel();
        let mut interrupted = self.inner.interrupt.subscribe();
        self.runtime().spawn(async move {
            let result = tokio::select! {
                result = caught(work) => result,
                _ = interrupted.changed() => Err(Error::interrupted()),
            };
            drop(send.send(result));
        });
        futures::executor::block_on(receive)
            .unwrap_or_else(|_| Err(Error::internal("the query ended without an answer")))
            .map_err(|e| e.reported(&self.settings(), sql, None))
    }
}

struct AbortOnDrop(AbortHandle);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// What a result says before its first rows.
struct Head {
    schema: SchemaRef,
    plan: Option<Weak<dyn ExecutionPlan>>,
}

struct Task {
    context: SessionContext,
    sql: String,
    values: Option<ParamValues>,
    settings: String,
}

/// `work`, with a panic as an internal error.
async fn caught<T>(work: impl Future<Output = ::datafusion::error::Result<T>>) -> Result<T> {
    match AssertUnwindSafe(work).catch_unwind().await {
        Ok(result) => result.map_err(Error::from),
        Err(panic) => {
            let text = (panic.downcast_ref::<String>().map(String::as_str))
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("no message");
            Err(Error::internal(format!("panic: {text}")))
        }
    }
}

async fn run(
    task: &Task,
    head: &mut Option<oneshot::Sender<Result<Head>>>,
    batches: mpsc::Sender<Result<Option<RecordBatch>>>,
    mut interrupted: watch::Receiver<()>,
) -> Result<()> {
    // For the report of an internal error.
    let mut shown = None;
    let work = caught(answer(task, head, batches, &mut shown));
    let result = tokio::select! {
        result = work => result,
        _ = interrupted.changed() => Err(Error::interrupted()),
    };
    result.map_err(|e| {
        let plan = shown.as_ref().map(|plan: &Arc<dyn ExecutionPlan>| {
            let plan = admitted(plan);
            displayable(plan.as_ref()).indent(false).to_string()
        });
        e.reported(&task.settings, &task.sql, plan)
    })
}

async fn answer(
    task: &Task,
    head: &mut Option<oneshot::Sender<Result<Head>>>,
    mut batches: mpsc::Sender<Result<Option<RecordBatch>>>,
    shown: &mut Option<Arc<dyn ExecutionPlan>>,
) -> ::datafusion::error::Result<()> {
    let context = &task.context;
    let logical = context.state().create_logical_plan(&task.sql).await;
    let mut logical = logical.map_err(no_such_file)?;
    if let Some(values) = &task.values {
        logical = logical.with_param_values(values.clone())?;
    }
    refuse(&logical)?;
    // Their effect must not depend on anyone reading the count they return.
    let now = matches!(
        logical,
        LogicalPlan::Dml(_) | LogicalPlan::Copy(_) | LogicalPlan::Analyze(_)
    );
    let frame = context.execute_logical_plan(logical).await?;
    let session = Arc::new(frame.task_ctx());
    let plan = frame.create_physical_plan().await?;
    *shown = Some(plan.clone());
    let schema = plan.schema();
    let weak = Arc::downgrade(&plan);
    let mut stream = execute_stream(plan, session)?;
    let mut ready = Vec::new();
    if now {
        ready = stream.by_ref().try_collect().await?;
    }
    if let Some(head) = head.take() {
        drop(head.send(Ok(Head {
            schema,
            plan: Some(weak),
        })));
    }
    for batch in ready {
        if batches.send(Ok(Some(batch))).await.is_err() {
            return Ok(());
        }
    }
    while let Some(batch) = stream.try_next().await? {
        if batches.send(Ok(Some(batch))).await.is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// Say "file" where a missing table was meant as one.
fn no_such_file(error: DataFusionError) -> DataFusionError {
    let text = error.strip_backtrace();
    let name = text
        .split_once("table 'datafusion.public.")
        .and_then(|(_, rest)| Some(rest.split_once("' not found")?.0));
    match name.filter(|name| name.contains(['.', '/'])) {
        Some(name) => DataFusionError::Plan(format!(
            "there is no file or table '{name}', or it is in a format that cannot be read; \
             Parquet, CSV and JSON files can"
        )),
        None => error,
    }
}

/// Settings that a running connection cannot change.
fn refuse(plan: &LogicalPlan) -> ::datafusion::error::Result<()> {
    let variable = match plan {
        LogicalPlan::Statement(Statement::SetVariable(set)) => &set.variable,
        LogicalPlan::Statement(Statement::ResetVariable(reset)) => &reset.variable,
        _ => return Ok(()),
    };
    if variable.eq_ignore_ascii_case("datafusion.runtime.memory_limit") {
        return Err(DataFusionError::Configuration(
            "the memory limit is set when the connection is opened".into(),
        ));
    }
    Ok(())
}

/// The plan that runs under the memory limit.
fn admitted(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    match plan.downcast_ref::<AdmissionExec>() {
        Some(admission) => admission.plan(),
        None => plan.clone(),
    }
}

/// The rows of a statement, computed while they are read. The [`Iterator`]
/// blocks the thread, [`Self::next_batch`] does not. Dropping it stops the query.
pub struct Rows {
    schema: SchemaRef,
    plan: Option<Weak<dyn ExecutionPlan>>,
    /// None after the last batch.
    batches: mpsc::Receiver<Result<Option<RecordBatch>>>,
    done: bool,
    _abort: AbortOnDrop,
    /// Its runtime computes the rows.
    _connection: Connection,
}

impl Rows {
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The next rows, without blocking the thread. Works on any executor.
    pub async fn next_batch(&mut self) -> Option<Result<RecordBatch>> {
        if self.done {
            return None;
        }
        let item = match self.batches.next().await {
            Some(item) => item.transpose(),
            None => Some(Err(Error::internal("the query ended without an answer"))),
        };
        self.done = !matches!(item, Some(Ok(_)));
        item
    }

    /// All rows as a text table.
    pub fn table(self) -> Result<String> {
        let schema = self.schema.clone();
        let batches = self.collect::<Result<Vec<_>>>()?;
        let table = pretty_format_batches_with_schema(schema, &batches)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
        Ok(table.to_string())
    }

    /// What tells how far the query is, also while another thread reads it.
    pub fn progress(&self) -> Progress {
        Progress(self.plan.clone())
    }
}

/// How far a query is. Made by [`Rows::progress`].
#[derive(Clone)]
pub struct Progress(Option<Weak<dyn ExecutionPlan>>);

impl Progress {
    /// The share of the input rows read so far, from 0 to 1. None when the
    /// query is over, or when an input does not tell its size or how much of it
    /// was read: tables in memory and cached columns do not.
    pub fn share(&self) -> Option<f64> {
        let plan = admitted(&self.0.as_ref()?.upgrade()?);
        let (mut read, mut total) = (0, 0);
        let mut pending = vec![plan];
        while let Some(plan) = pending.pop() {
            let children = plan.children();
            if children.is_empty() {
                let rows = StatisticsContext::new()
                    .compute(plan.as_ref(), &StatisticsArgs::new())
                    .ok()?;
                let rows = match rows.num_rows {
                    Precision::Exact(rows) | Precision::Inexact(rows) => rows,
                    Precision::Absent => return None,
                };
                let done = plan.metrics().and_then(|m| m.output_rows())?;
                read += done.min(rows);
                total += rows;
            }
            pending.extend(children.into_iter().cloned());
        }
        (total > 0).then(|| read as f64 / total as f64)
    }
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rows")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl Iterator for Rows {
    type Item = Result<RecordBatch>;
    fn next(&mut self) -> Option<Self::Item> {
        futures::executor::block_on(self.next_batch())
    }
}
