//! Gets the device ready for a query while the connection is idle.
//!
//! The first run of a query on the device takes seconds longer than the
//! later ones: kernels are compiled, columns are read for their value ranges,
//! encoded and uploaded. So a connection that chose the device itself runs a
//! query it has not seen on the CPU. Once the connection is idle, the same
//! query runs for the device, and for nobody. That leaves behind everything
//! the next one needs, which then uses the device.
//!
//! A statement that comes meanwhile stops this work, which goes on when the
//! connection is idle again: what was compiled and uploaded stays. A query
//! that keeps the connection busy never gets there, so after [`ENOUGH`] on the
//! CPU it uses the device anyway, and pays for its first run.
//!
//! The device can also turn out slower, for one if the columns of the query do
//! not stay in memory and each run uploads them again. A query that takes
//! clearly longer there than on the CPU goes back for good.
//!
//! Queries are the same if they differ only in constants, over the same
//! tables. Work in the background
//!
//! - counts against the memory limit, and stops as soon as queries need the
//!   memory ([`QueryPool::background`]);
//! - ends with the connection, and with [`Connection::interrupt`];
//! - changes no result: its rows are dropped, and so are its errors. A query
//!   that fails there stays on the CPU.
//!
//! [`Connection::interrupt`]: super::Connection::interrupt
use super::admitted;
use crate::datafusion::{AdapterOptions, QueryPool, on_host, uses_device};
use ::datafusion::{
    dataframe::DataFrame,
    execution::SessionState,
    logical_expr::LogicalPlan,
    physical_plan::execute_stream,
    sql::sqlparser::{
        dialect::GenericDialect,
        tokenizer::{Token, Tokenizer},
    },
};
use futures::TryStreamExt;
use std::{
    collections::{HashMap, VecDeque},
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{runtime::Runtime, sync::watch};

/// Threads for work in the background.
const THREADS: usize = 4;
/// The connection is idle when it had nothing to do for this long.
const IDLE: Duration = Duration::from_millis(50);
/// Time on the CPU after which a query uses the device, ready or not. About
/// what the first run costs there: then the sum is at most twice the least.
const ENOUGH: Duration = Duration::from_secs(2);
/// So many slower runs in a row on the device are no accident.
const SLOWER: u32 = 2;
/// Queries that wait for their turn. The oldest are forgotten.
const WAITING: usize = 16;
/// Queries to remember.
const KNOWN: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Known {
    /// Ran on the CPU for so long, and at best in so long.
    Cold { spent: Duration, best: Duration },
    /// May use the device.
    Ready {
        /// Its best run on the CPU.
        best: Duration,
        /// Runs in a row that took clearly longer. None before the first one
        /// if that has to get the device ready itself.
        slower: Option<u32>,
    },
    /// Stays on the CPU: the device could not run it, or was slower.
    Host,
}

/// How work in the background ended.
enum End {
    Ready,
    Failed,
    /// A statement came. It goes on later.
    Busy,
    /// Queries need the memory, or it was interrupted. The next run of the
    /// query on the CPU may bring it back.
    Stopped,
}

/// A query to get the device ready for.
struct Work {
    key: u64,
    state: SessionState,
    plan: LogicalPlan,
}

#[derive(Default)]
struct State {
    known: HashMap<u64, Known>,
    waiting: VecDeque<Work>,
    /// Made when it is first needed, taken when the connection closes.
    runtime: Option<Runtime>,
    closed: bool,
}

pub(super) struct Warm {
    options: AdapterOptions,
    pool: QueryPool,
    state: Mutex<State>,
    /// How many statements run.
    busy: watch::Sender<usize>,
}

/// A statement that runs.
pub(super) struct Busy(Arc<Warm>);

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.busy.send_modify(|busy| *busy -= 1);
    }
}

/// A query that runs.
pub(super) struct Run {
    warm: Arc<Warm>,
    key: u64,
    start: Instant,
    /// To get the device ready for it, if it runs on the CPU.
    work: Option<Work>,
}

impl Run {
    /// It succeeded, and its rows were read.
    pub(super) fn succeeded(self, interrupted: watch::Receiver<()>) {
        let took = self.start.elapsed();
        let mut state = self.warm.state.lock().unwrap();
        let State { known, waiting, .. } = &mut *state;
        let Some(known) = known.get_mut(&self.key) else {
            return;
        };
        match (&mut *known, self.work) {
            (Known::Cold { spent, best }, Some(work)) => {
                *spent += took;
                *best = took.min(*best);
                if waiting.iter().all(|other| other.key != work.key) {
                    waiting.push_back(work);
                    if waiting.len() > WAITING {
                        waiting.pop_front();
                    }
                }
            }
            (Known::Ready { best, slower }, None) => {
                let count = match *slower {
                    Some(count) if took > *best + *best / 4 => count + 1,
                    _ => 0,
                };
                *slower = Some(count);
                if count >= SLOWER {
                    *known = Known::Host;
                }
            }
            _ => {}
        }
        drop(state);
        self.warm.start(interrupted);
    }
}

impl Warm {
    pub(super) fn new(options: AdapterOptions, pool: QueryPool) -> Arc<Self> {
        Arc::new(Self {
            options,
            pool,
            state: Mutex::default(),
            busy: watch::channel(0).0,
        })
    }

    /// Hold off work in the background.
    pub(super) fn busy(self: &Arc<Self>) -> Busy {
        self.busy.send_modify(|busy| *busy += 1);
        Busy(self.clone())
    }

    /// `frame` as it should run, and what to tell when it has.
    pub(super) fn choose(self: &Arc<Self>, key: u64, frame: DataFrame) -> (DataFrame, Run) {
        let mut state = self.state.lock().unwrap();
        if state.known.len() >= KNOWN {
            state.known.clear();
        }
        let known = state.known.entry(key).or_insert(Known::Cold {
            spent: Duration::ZERO,
            best: Duration::MAX,
        });
        let mut run = Run {
            warm: self.clone(),
            key,
            start: Instant::now(),
            work: None,
        };
        match *known {
            Known::Ready { .. } => return (frame, run),
            Known::Cold { spent, best } if spent >= ENOUGH => {
                *known = Known::Ready { best, slower: None };
                state.waiting.retain(|work| work.key != key);
                return (frame, run);
            }
            Known::Cold { .. } | Known::Host => {}
        }
        drop(state);
        let (state, plan) = frame.into_parts();
        let host = DataFrame::new(on_host(state.clone(), &self.options), plan.clone());
        run.work = Some(Work { key, state, plan });
        (host, run)
    }

    /// Have someone look after what waits.
    fn start(self: &Arc<Self>, interrupted: watch::Receiver<()>) {
        let mut state = self.state.lock().unwrap();
        if state.closed || state.runtime.is_some() || state.waiting.is_empty() {
            return;
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(THREADS)
            .thread_name("cuberel-background")
            .enable_all()
            .build();
        // Without threads, queries stay on the CPU until it was enough.
        if let Ok(runtime) = runtime {
            runtime.spawn(watch_over(Arc::downgrade(self), interrupted));
            state.runtime = Some(runtime);
        }
    }

    /// Get the device ready for `work`.
    async fn prepare(&self, work: &Work, mut interrupted: watch::Receiver<()>) -> End {
        interrupted.mark_unchanged();
        let background = self.pool.background();
        let mut busy = self.busy.subscribe();
        let mut state = work.state.clone();
        // A query of its own: what it reads for the second time is kept.
        state.mark_start_execution();
        let frame = DataFrame::new(state, work.plan.clone());
        // A task of its own, as planning does not wait for anything.
        let ready = async move {
            let context = Arc::new(frame.task_ctx());
            let plan = admitted(&frame.create_physical_plan().await?);
            if uses_device(&plan) {
                let mut rows = execute_stream(plan, context)?;
                while rows.try_next().await?.is_some() {}
            }
            Ok::<_, ::datafusion::error::DataFusionError>(())
        };
        let mut ready = ::datafusion::common::runtime::SpawnedTask::spawn(ready);
        tokio::select! {
            result = &mut ready => match result {
                Ok(Ok(())) => End::Ready,
                _ => End::Failed,
            },
            _ = busy.wait_for(|busy| *busy > 0) => End::Busy,
            () = background.stopped() => End::Stopped,
            _ = interrupted.changed() => End::Stopped,
        }
    }

    /// Stop. The runtime has to be shut down where waiting is allowed.
    pub(super) fn close(&self) -> Option<Runtime> {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        state.waiting.clear();
        state.runtime.take()
    }
}

/// Work through what waits, whenever the connection is idle.
async fn watch_over(warm: std::sync::Weak<Warm>, interrupted: watch::Receiver<()>) {
    let Some(mut busy) = warm.upgrade().map(|warm| warm.busy.subscribe()) else {
        return;
    };
    loop {
        // An error means that the connection is gone.
        if busy.wait_for(|busy| *busy == 0).await.is_err() {
            return;
        }
        let begins = tokio::time::timeout(IDLE, busy.wait_for(|busy| *busy > 0)).await;
        match begins.map(|begins| begins.is_ok()) {
            Ok(true) => continue,
            Ok(false) => return,
            Err(_) => {}
        }
        let Some(warm) = warm.upgrade() else {
            return;
        };
        let work = warm.state.lock().unwrap().waiting.pop_front();
        let Some(work) = work else {
            drop(warm);
            // Until a statement leaves something to do.
            if busy.changed().await.is_err() {
                return;
            }
            continue;
        };
        let end = warm.prepare(&work, interrupted.clone()).await;
        let mut state = warm.state.lock().unwrap();
        if state.closed {
            return;
        }
        match end {
            End::Ready => {
                if let Some(known) = state.known.get_mut(&work.key)
                    && let Known::Cold { best, .. } = *known
                {
                    let slower = Some(0);
                    *known = Known::Ready { best, slower };
                }
            }
            End::Failed => drop(state.known.insert(work.key, Known::Host)),
            End::Busy => state.waiting.push_front(work),
            End::Stopped => {}
        }
    }
}

/// What tells queries apart, constants aside. `plan` tells which tables they
/// read. None for a statement that is not a query.
pub(super) fn key(
    sql: &str,
    plan: &LogicalPlan,
    identity: impl Fn(&LogicalPlan) -> Option<u64>,
) -> Option<u64> {
    if matches!(
        plan,
        LogicalPlan::Dml(_)
            | LogicalPlan::Ddl(_)
            | LogicalPlan::Copy(_)
            | LogicalPlan::Statement(_)
            | LogicalPlan::Explain(_)
            | LogicalPlan::Analyze(_)
            | LogicalPlan::DescribeTable(_)
            | LogicalPlan::EmptyRelation(_)
    ) {
        return None;
    }
    let mut hash = DefaultHasher::new();
    let tokens = Tokenizer::new(&GenericDialect {}, sql).tokenize().ok()?;
    for token in tokens {
        match token {
            Token::Whitespace(_) => {}
            Token::Number(..) | Token::SingleQuotedString(_) => 0_u8.hash(&mut hash),
            token => token.hash(&mut hash),
        }
    }
    let mut tables = 0;
    plan.apply_with_subqueries(|node| {
        if let Some(id) = identity(node) {
            tables += 1;
            id.hash(&mut hash);
        }
        Ok(::datafusion::common::tree_node::TreeNodeRecursion::Continue)
    })
    .ok()?;
    // Nothing to read is nothing to upload.
    (tables > 0).then(|| hash.finish())
}

#[cfg(all(test, feature = "metal", target_vendor = "apple"))]
mod tests {
    use super::*;
    use crate::{Config, Connection, db::DeviceChoice};

    /// A query that the cost model gives to the device.
    const QUERY: &str = "SELECT k, sum(a) AS a, sum(a * b) AS b, avg(b) AS c, count(*) AS n \
                         FROM t WHERE a < 990 GROUP BY k ORDER BY k";

    fn table(db: &Connection) {
        db.execute(
            "CREATE TABLE t AS SELECT (v % 7)::INT AS k, (v % 1000)::INT AS a, \
             (v % 97)::INT AS b FROM generate_series(1, 6000000) g(v)",
        )
        .unwrap();
    }

    fn requests(db: &Connection) -> u64 {
        let profile = db.explain("SELECT 1 FROM t LIMIT 1").unwrap();
        profile.json()["shared_before"]["resources"]["completed_requests"]
            .as_u64()
            .unwrap()
    }

    fn known(db: &Connection) -> Vec<Known> {
        let state = db.inner.warm.as_ref().unwrap().state.lock().unwrap();
        state.known.values().copied().collect()
    }

    fn ready(db: &Connection) -> bool {
        matches!(known(db)[..], [Known::Ready { .. }])
    }

    fn eventually(what: &str, done: impl Fn() -> bool) {
        for _ in 0..600 {
            if done() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("{what} does not happen");
    }

    #[test]
    fn the_device_gets_ready_while_idle() {
        let plain = Config::new().device(DeviceChoice::Cpu).connect().unwrap();
        table(&plain);
        let expected = plain.sql(QUERY).unwrap().table().unwrap();
        let db = crate::connect().unwrap();
        if db.device().name != "metal" {
            return;
        }
        table(&db);
        assert_eq!(db.sql(QUERY).unwrap().table().unwrap(), expected);
        assert_eq!(requests(&db), 0, "the first run is on the CPU");
        eventually("a ready device", || ready(&db));
        let before = requests(&db);
        assert!(before > 0, "the test needs a query for the device");
        assert_eq!(db.sql(QUERY).unwrap().table().unwrap(), expected);
        assert!(requests(&db) > before);
        // Other constants make no other query.
        db.sql(&QUERY.replace("990", "10"))
            .unwrap()
            .table()
            .unwrap();
        assert_eq!(known(&db).len(), 1);
        assert_eq!(db.memory().query_bytes, 0);
    }

    #[test]
    fn a_busy_connection_uses_the_device_in_the_end() {
        let db = crate::connect().unwrap();
        if db.device().name != "metal" {
            return;
        }
        table(&db);
        let warm = db.inner.warm.clone().unwrap();
        // Never idle.
        let _busy = warm.busy();
        let mut spent = Duration::ZERO;
        while !ready(&db) {
            let start = Instant::now();
            db.sql(QUERY).unwrap().table().unwrap();
            spent += start.elapsed();
            assert!(spent < ENOUGH * 20);
        }
        assert!(spent >= ENOUGH);
        assert!(requests(&db) > 0);
    }

    #[test]
    fn a_slower_device_is_left_again() {
        let db = crate::connect().unwrap();
        if db.device().name != "metal" {
            return;
        }
        db.execute(
            "CREATE TABLE t AS SELECT v AS k, v AS a, v AS b FROM generate_series(1, 9) g(v)",
        )
        .unwrap();
        let run = || db.sql(QUERY).unwrap().table().unwrap();
        run();
        eventually("a ready device", || ready(&db));
        let warm = db.inner.warm.clone().unwrap();
        // As if the CPU had been faster than anything can be.
        for known in warm.state.lock().unwrap().known.values_mut() {
            let (best, slower) = (Duration::ZERO, None);
            *known = Known::Ready { best, slower };
        }
        // The first one, which gets the device ready, does not count.
        for _ in 0..SLOWER {
            run();
            assert!(ready(&db));
        }
        run();
        assert_eq!(known(&db), [Known::Host]);
        run();
        assert_eq!(known(&db), [Known::Host]);
    }

    #[test]
    fn closing_and_interrupting_stop_it() {
        let place = std::env::temp_dir().join(format!("cuberel-warm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&place);
        for round in 0..6 {
            // Opens only if nothing of the last connection is left.
            let db = crate::open(&place).unwrap();
            if db.device().name != "metal" {
                return;
            }
            if round == 0 {
                table(&db);
            }
            db.sql(QUERY).unwrap().table().unwrap();
            std::thread::sleep(IDLE * (1 + round));
            if round == 5 {
                db.interrupt();
                eventually("an end", || db.memory().adapter_bytes == 0);
                assert!(!known(&db).contains(&Known::Host));
            }
        }
        std::fs::remove_dir_all(&place).unwrap();
    }

    #[test]
    fn queries_that_need_the_memory_stop_it() {
        let pool = QueryPool::new(1000);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            use ::datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
            use futures::FutureExt;
            let shared: Arc<dyn MemoryPool> = Arc::new(pool.clone());
            let query = MemoryConsumer::new("query").register(&shared);
            let background = pool.background();
            let mut stopped = Box::pin(background.stopped());
            assert!((&mut stopped).now_or_never().is_none());
            query.try_grow(400).unwrap();
            assert!((&mut stopped).now_or_never().is_none());
            query.try_grow(200).unwrap();
            stopped.now_or_never().unwrap();
            // It does not take the place of a query, but one that has to be
            // alone waits for its end.
            let first = pool.admit(false).now_or_never().unwrap();
            drop(first);
            let mut stopped = Box::pin(background.stopped());
            assert!((&mut stopped).now_or_never().is_none());
            let mut alone = Box::pin(pool.admit(true));
            assert!((&mut alone).now_or_never().is_none());
            stopped.now_or_never().unwrap();
            drop(background);
            alone.await;
        });
    }

    #[test]
    fn constants_do_not_tell_queries_apart() {
        let plan = |rows| {
            LogicalPlan::EmptyRelation(::datafusion::logical_expr::EmptyRelation {
                produce_one_row: rows,
                schema: Arc::new(::datafusion::common::DFSchema::empty()),
            })
        };
        assert_eq!(key("SELECT 1", &plan(true), |_| Some(1)), None);
        let scan = ::datafusion::logical_expr::LogicalPlanBuilder::from(plan(true));
        let scan = scan.alias("t").unwrap().build().unwrap();
        let of = |sql: &str, table: u64| key(sql, &scan, |_| Some(table)).unwrap();
        let one = of("SELECT a FROM t WHERE b = 'x' AND c < 5", 1);
        assert_eq!(one, of("SELECT a  FROM t\n WHERE b = 'y' AND c < 6.5", 1));
        assert_ne!(one, of("SELECT a FROM t WHERE b = 'x' AND d < 5", 1));
        assert_ne!(one, of("SELECT a FROM t WHERE b = 'x' AND c < 5", 2));
    }
}
