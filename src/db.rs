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
//!
//! [`connect`] keeps tables in memory. [`open`] keeps them in a directory, as
//! Parquet files:
//!
//! ```
//! # let directory = std::env::temp_dir().join(format!("cuberel-doc-{}", std::process::id()));
//! let db = cuberel::open(&directory)?;
//! db.execute("CREATE TABLE IF NOT EXISTS t (a INT); INSERT INTO t VALUES (1)")?;
//! drop(db);
//! let db = cuberel::open(&directory)?;
//! assert!(db.sql("SELECT * FROM t")?.table()?.contains("1"));
//! # drop(db);
//! # std::fs::remove_dir_all(directory).unwrap();
//! # Ok::<(), cuberel::db::Error>(())
//! ```
mod change;
mod error;
mod machine;
mod memory;
mod statements;
mod store;
mod warm;

pub use ::datafusion::common::{ParamValues, ScalarValue};
pub use error::{Error, ErrorKind, Result};
pub use machine::parse_size;
pub use statements::split_statements;

use crate::datafusion::{
    AdapterOptions, AdmissionExec, ColumnCache, ProfiledQuery, QueryPool, QueryPoolStats,
    QueryProfile, enable_parquet, register, unmarked,
};
use ::datafusion::{
    arrow::util::pretty::pretty_format_batches_with_schema,
    common::{DFSchema, DataFusionError, TableReference, stats::Precision},
    dataframe::DataFrame,
    datasource::{MemTable, source_as_provider},
    execution::{runtime_env::RuntimeEnvBuilder, session_state::SessionStateBuilder},
    logical_expr::{DdlStatement, EmptyRelation, LogicalPlan, Statement},
    physical_plan::{
        ExecutionPlan, displayable, execute_stream,
        statistics::{StatisticsArgs, StatisticsContext},
    },
    prelude::{SessionConfig, SessionContext},
};
use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};
use change::{changes, has_changes};
use futures::{
    FutureExt, SinkExt, StreamExt, TryStreamExt,
    channel::{mpsc, oneshot},
};
use memory::Memory;
use statements::{alters, defaults, refuse_ignored};
use std::{
    fmt,
    panic::AssertUnwindSafe,
    path::{Path, PathBuf},
    sync::{Arc, Weak},
    time::Duration,
};
pub(crate) use store::reads_parquet;
use store::{Step, Store};
use tokio::{runtime::Runtime, sync::watch, task::AbortHandle};
use warm::Warm;

/// Batches of one result waiting to be read.
const AHEAD: usize = 4;
/// Rows per batch of a registered table.
const TABLE_BATCH_ROWS: usize = 8192;

/// Open an in-memory database with the default [`Config`].
pub fn connect() -> Result<Connection> {
    Config::new().connect()
}

/// Open the database in the directory `path` with the default [`Config`], or
/// make one there.
pub fn open(path: impl AsRef<Path>) -> Result<Connection> {
    Config::new().open(path)
}

/// Where a connection runs the operators that can use a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Metal where this machine has it, otherwise the CPU. The first run of a
    /// query is on the CPU, while a later one may use Metal: the device gets
    /// ready for it in the background, with low priority.
    #[default]
    Auto,
    Cpu,
    /// Metal from the first run, which may take seconds longer. Fails to
    /// connect without a Metal device.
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
    shared_subplan_limit: Option<u64>,
    threads: Option<usize>,
    device: DeviceChoice,
    timeout: Option<Duration>,
    spill_directory: Option<PathBuf>,
    read_only: bool,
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

    /// Buffer repeated join and aggregate results within one query, on CPU
    /// or Metal. The default per-subplan budget is the smaller of 64 MiB
    /// and 1/16 of the connection memory limit. The buffers are charged to
    /// the query pool. Pass zero to disable sharing.
    ///
    /// See [`AdapterOptions::with_shared_subplans`] for eligibility and fallback.
    pub fn shared_subplan_limit(mut self, bytes: u64) -> Self {
        self.shared_subplan_limit = Some(bytes);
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

    /// Refuse statements that change a database on disk. Any number of
    /// read-only connections may have it open, but then no other.
    pub fn read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Open an in-memory database.
    pub fn connect(self) -> Result<Connection> {
        if self.read_only {
            return Err(Error::user("an in-memory database cannot be read-only"));
        }
        self.start(None)
    }

    /// Open the database in the directory `path`, or make one there.
    ///
    /// Tables and views are kept; what [`Connection::register`] and `CREATE
    /// EXTERNAL TABLE` add is there for this connection only. One statement is
    /// one transaction: after a crash its effect is there as a whole or not at
    /// all, and queries never see a part of it.
    pub fn open(self, path: impl AsRef<Path>) -> Result<Connection> {
        self.start(Some(path.as_ref()))
    }

    fn start(self, path: Option<&Path>) -> Result<Connection> {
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
        let shared = self
            .shared_subplan_limit
            .unwrap_or_else(|| (64 << 20).min(limit / 16));
        let options = options.with_shared_subplans(shared.min(limit));
        let warms = self.device == DeviceChoice::Auto && device.name != "cpu";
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
        let changing = Arc::new(tokio::sync::Mutex::new(()));
        let store = path
            .map(|path| Store::open(path, self.read_only, columns.clone(), changing.clone()))
            .transpose()?;
        let warm = warms.then(|| Warm::new(options.clone(), pool.clone()));
        let context = context(threads, env, options, &columns, store.as_ref())?;
        Ok(Connection {
            inner: Arc::new(Inner {
                runtime: Some(runtime),
                context,
                store,
                changing,
                warm,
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
    store: Option<&Arc<Store>>,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new()
        .with_target_partitions(threads)
        .with_information_schema(true);
    // Without one, TIMESTAMPTZ is a timestamp that forgot its zone.
    config.options_mut().execution.time_zone = Some("UTC".into());
    let builder = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_query_planner(Arc::new(change::Planner))
        .with_runtime_env(env.build_arc()?);
    let state = register(builder, options).build();
    let context = SessionContext::new_with_state(state);
    if let Some(store) = store {
        store.install(&context)?;
    }
    let context = enable_parquet(context, columns);
    if let Some(store) = store {
        store.attach(&context);
    }
    Ok(context)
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
    /// None for an in-memory database.
    store: Option<Arc<Store>>,
    /// Held by a statement that changes rows, until it is done.
    changing: Arc<tokio::sync::Mutex<()>>,
    /// None if every query runs as it is planned.
    warm: Option<Arc<Warm>>,
    pool: QueryPool,
    device: Device,
    threads: usize,
    interrupt: watch::Sender<()>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let Some(runtime) = self.runtime.take() else {
            return;
        };
        let background = self.warm.as_ref().and_then(|warm| warm.close());
        if self.store.is_none() {
            // A connection may be dropped inside another runtime, which must
            // not wait for this one.
            background
                .into_iter()
                .for_each(Runtime::shutdown_background);
            return runtime.shutdown_background();
        }
        // Whoever closes a database expects that it can be opened again, so
        // its last statements have to end first. They have been stopped. A
        // thread of its own may wait, also if this one belongs to a runtime.
        let wait = move || {
            for runtime in background.into_iter().chain([runtime]) {
                runtime.shutdown_timeout(Duration::from_secs(10));
            }
        };
        if let Ok(thread) = std::thread::Builder::new().spawn(wait) {
            let _ = thread.join();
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
            store: self.inner.store.clone(),
            changing: self.inner.changing.clone(),
            warm: self.inner.warm.clone(),
            interrupted: self.inner.interrupt.subscribe(),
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
    /// It is gone with the connection, also when the database is on disk.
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
        if let Some(store) = &self.inner.store {
            return Ok(store.register(name, Arc::new(table))?);
        }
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
    /// Its queries run on the caller's Tokio runtime, and it cannot create or
    /// drop tables of a database on disk.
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
    store: Option<Arc<Store>>,
    changing: Arc<tokio::sync::Mutex<()>>,
    warm: Option<Arc<Warm>>,
    interrupted: watch::Receiver<()>,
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
    let _busy = task.warm.as_ref().map(Warm::busy);
    // All tables of the statement are looked up in one version.
    let pinned = match &task.store {
        Some(store) => Some(store.pinned().await),
        None => None,
    };
    let state = context.state();
    let dialect = state.config_options().sql_parser.dialect;
    let statement = state.sql_to_statement(&task.sql, &dialect)?;
    refuse_ignored(&statement)?;
    let done = || {
        LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::empty()),
        })
    };
    let mut creates = false;
    let logical = match (&task.store, alters(&statement)) {
        (Some(store), Some(alter)) => {
            drop(pinned);
            store.alter(&state, alter).await?;
            done()
        }
        _ => {
            let defaults = defaults(&statement);
            let logical = state.statement_to_plan(statement).await;
            let mut logical = logical.map_err(no_such_file)?;
            if let Some(values) = &task.values {
                logical = logical.with_param_values(values.clone())?;
            }
            refuse(&logical)?;
            let logical = changes(logical, |name, provider| {
                let stored = task.store.as_ref().and_then(|store| store.target(provider));
                stored.or_else(|| Some(Arc::new(Memory::new(name, provider)?)))
            })?;
            drop(pinned);
            match &task.store {
                None => logical,
                Some(store) => match store.statement(&state, logical, defaults).await? {
                    Step::Run(plan) => plan,
                    Step::Write(plan) => {
                        creates = true;
                        plan
                    }
                    Step::Done => done(),
                },
            }
        }
    };
    let filled = match &logical {
        LogicalPlan::Ddl(DdlStatement::CreateMemoryTable(create))
            if !matches!(create.input.as_ref(), LogicalPlan::EmptyRelation(_)) =>
        {
            Some(create.name.clone())
        }
        _ => None,
    };
    let prepared = matches!(logical, LogicalPlan::Statement(Statement::Execute(_)));
    let mut frame = context.execute_logical_plan(logical).await?;
    if let Some(name) = filled {
        accept_nulls(context, name).await?;
    }
    // Until the changes are committed.
    let changes = has_changes(frame.logical_plan())?;
    let _changing = match changes {
        true => Some(task.changing.lock().await),
        false => None,
    };
    if let Some(store) = task.store.as_ref().filter(|_| changes || prepared) {
        let (state, plan) = frame.into_parts();
        let _pinned = store.pinned().await;
        frame = DataFrame::new(state, store.refreshed(plan)?);
    }
    // Run on the CPU what the device is not ready for.
    let mut run = None;
    if let Some(warm) = &task.warm
        && let Some(key) = warm::key(&task.sql, frame.logical_plan(), identity)
    {
        let (chosen, told) = warm.choose(key, frame);
        (frame, run) = (chosen, Some(told));
    }
    // Their effect must not depend on anyone reading the count they return.
    let now = matches!(
        frame.logical_plan(),
        LogicalPlan::Dml(_) | LogicalPlan::Copy(_) | LogicalPlan::Analyze(_)
    );
    let session = Arc::new(frame.task_ctx());
    let plan = frame.create_physical_plan().await?;
    *shown = Some(plan.clone());
    let mut schema = plan.schema();
    let weak = Arc::downgrade(&plan);
    let mut stream = execute_stream(plan, session)?;
    let mut ready = Vec::new();
    if now {
        ready = stream.by_ref().try_collect().await?;
    }
    if creates {
        // CREATE TABLE has no rows to show, also in memory.
        schema = SchemaRef::new(Schema::empty());
        ready.clear();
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
    drop(stream);
    if let Some(run) = run {
        run.succeeded(task.interrupted.clone());
    }
    Ok(())
}

/// What tells the table that `node` scans from others, whatever its rows are.
fn identity(node: &LogicalPlan) -> Option<u64> {
    let LogicalPlan::TableScan(scan) = node else {
        return None;
    };
    let provider = unmarked(source_as_provider(&scan.source).ok()?);
    // Files are looked up anew each time. Their names are in the statement.
    let memory = || match provider.is::<MemTable>() {
        true => Arc::as_ptr(&provider).cast::<()>() as u64,
        false => 0,
    };
    Some(Store::identity(&provider).unwrap_or_else(memory))
}

/// That a query had no NULL in a column is no promise about later rows.
async fn accept_nulls(
    context: &SessionContext,
    name: TableReference,
) -> ::datafusion::error::Result<()> {
    let table = context.table_provider(name.clone()).await?;
    let schema = table.schema();
    let Some(table) = table.downcast_ref::<MemTable>() else {
        return Ok(());
    };
    if schema.fields().iter().all(|f| f.is_nullable()) {
        return Ok(());
    }
    let fields = schema.fields().iter();
    let fields: Vec<_> = fields
        .map(|f| f.as_ref().clone().with_nullable(true))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let mut partitions = Vec::new();
    for partition in &table.batches {
        let batches = partition.read().await;
        let batches = batches
            .iter()
            .map(|batch| batch.clone().with_schema(schema.clone()));
        partitions.push(batches.collect::<std::result::Result<_, _>>()?);
    }
    context.deregister_table(name.clone())?;
    context.register_table(name, Arc::new(MemTable::try_new(schema, partitions)?))?;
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
