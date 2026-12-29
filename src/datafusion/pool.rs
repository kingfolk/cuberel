//! One memory limit for queries and caches, and admission of queries.
//!
//! [`QueryPool`] is a DataFusion [`MemoryPool`]. Install it in the session's
//! runtime environment: [`register`](super::register) and
//! `enable_parquet` find it there.
//!
//! # What counts against the limit
//!
//! - Reservations of DataFusion's operators and of this adapter's CPU
//!   operators. As in DataFusion's `FairSpillPool`, operators that can spill
//!   get equal shares of what the others leave. So do the merges of spilled
//!   sorts, of half the limit: each reads as many runs at once as it can get
//!   memory for, and would leave none for the other sorts. They may have more
//!   while a quarter of the limit is free.
//! - Host and device bytes of device requests ([`SharedResources`]). These are
//!   charged without a refusal, as they have limits of their own: at most three
//!   eighths of this one together ([`SharedResources::limits`]).
//! - Every cache. A reservation that does not fit evicts cached entries first,
//!   the cheapest to rebuild before the others.
//!
//! Memory DataFusion does not account for is not in here: batches on their way
//! between operators, file pages, and what the allocator keeps.
//!
//! # Running out
//!
//! A query never waits for memory while it holds some: two such queries could
//! wait for each other. It fails, its memory is freed, and it runs again
//! alone, with a plan that can spill ([`admission`](super::admission)).
//!
//! # Locks
//!
//! A cache or [`SharedResources`] may call the pool while holding its own lock.
//! The pool calls caches only while holding none.
use ::datafusion::{
    common::{Result, resources_datafusion_err},
    execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation},
};
use cubecl::benchmark::Instant;
use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, Weak},
    time::Duration,
};
use tokio::sync::Notify;

/// Queries that run at once unless [`QueryPool::with_max_queries`] says
/// otherwise.
const MAX_QUERIES: usize = 4;
/// A query whose consumer has not asked for its next batch for this long does
/// not keep others waiting: the consumer may itself wait for one of them.
const IDLE: Duration = Duration::from_secs(1);

/// An operator with a share may use this part of the limit, if it is free,
/// however many others there are.
const LEAST_SHARE: u64 = 16;

/// A memory limit shared by queries and caches. Clones share one pool. See the
/// `pool` module for what it counts.
#[derive(Clone)]
pub struct QueryPool {
    inner: Arc<Inner>,
}

struct Inner {
    limit: u64,
    max_queries: usize,
    timeout: Option<Duration>,
    state: Mutex<State>,
    caches: Mutex<Vec<(Rank, Weak<dyn Evict>)>>,
    /// Whoever waits for admission holds this: first come, first served.
    turn: tokio::sync::Mutex<()>,
    running: Mutex<Running>,
    left: Notify,
    /// Wakes whoever works in the background, to stop.
    stop: Notify,
}

/// DataFusion's name for the merge of a spilled sort, which cannot spill but
/// makes do with less.
fn merges(consumer: &MemoryConsumer) -> bool {
    consumer.name().starts_with("ExternalSorterMerge")
}

#[derive(Default)]
struct State {
    spillers: u64,
    mergers: u64,
    spillable: u64,
    unspillable: u64,
    adapter: u64,
    cached: u64,
    peak: u64,
    evicted: u64,
    retried: u64,
}

impl State {
    fn used(&self) -> u64 {
        self.spillable + self.unspillable + self.adapter + self.cached
    }
    fn update(&mut self) {
        self.peak = self.peak.max(self.used());
    }
}

#[derive(Default)]
struct Running {
    next: u64,
    queries: HashMap<u64, Query>,
}

struct Query {
    /// Admitted alone.
    alone: bool,
    /// Keeps nobody waiting but those who have to be alone.
    background: bool,
    /// When its consumer last got a batch and has not come back since.
    idle: Option<Instant>,
}

/// Caches in the order they are evicted: cheapest to rebuild first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Rank {
    Upload,
    Join,
    /// Keeps columns, which are of no use to a query that runs out of memory
    /// before their dictionaries are gone.
    Dictionary,
    Column,
}

/// A cache whose entries are charged to a [`QueryPool`].
pub(crate) trait Evict: Send + Sync {
    /// Drop entries nothing else uses until they held `bytes`, or none is left.
    fn evict(&self, bytes: u64);
}

/// What a [`QueryPool`] holds now, and counters since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryPoolStats {
    pub limit_bytes: u64,
    /// Reserved by CPU operators.
    pub query_bytes: u64,
    /// Host and device bytes of device requests.
    pub adapter_bytes: u64,
    /// Held by caches, and by plans that still use evicted entries.
    pub cached_bytes: u64,
    /// The most that was held at once.
    pub peak_bytes: u64,
    /// Bytes caches gave up for queries.
    pub evicted_bytes: u64,
    /// Queries that ran out of memory and ran again alone.
    pub retried_queries: u64,
}

impl QueryPool {
    /// At most `limit_bytes` for all queries and caches of the sessions that
    /// share this pool.
    pub fn new(limit_bytes: u64) -> Self {
        Self::create(limit_bytes, MAX_QUERIES, None)
    }

    fn create(limit: u64, max_queries: usize, timeout: Option<Duration>) -> Self {
        Self {
            inner: Arc::new(Inner {
                limit,
                max_queries,
                timeout,
                state: Mutex::default(),
                caches: Mutex::default(),
                turn: tokio::sync::Mutex::new(()),
                running: Mutex::default(),
                left: Notify::new(),
                stop: Notify::new(),
            }),
        }
    }

    /// An empty pool that runs at most `queries` (at least 1, default 4) at
    /// once; the others wait in the order they came.
    pub fn with_max_queries(self, queries: usize) -> Self {
        Self::create(self.inner.limit, queries.max(1), self.inner.timeout)
    }

    /// An empty pool that stops a query `timeout` after its first batch was
    /// asked for, time spent waiting included. Device kernels already submitted
    /// run to their end.
    pub fn with_timeout(self, timeout: Duration) -> Self {
        Self::create(self.inner.limit, self.inner.max_queries, Some(timeout))
    }

    pub fn stats(&self) -> QueryPoolStats {
        let state = self.inner.state.lock().unwrap();
        QueryPoolStats {
            limit_bytes: self.inner.limit,
            query_bytes: state.spillable + state.unspillable,
            adapter_bytes: state.adapter,
            cached_bytes: state.cached,
            peak_bytes: state.peak,
            evicted_bytes: state.evicted,
            retried_queries: state.retried,
        }
    }

    /// The pool of a runtime environment, if it is one of these.
    pub(crate) fn of(pool: &Arc<dyn MemoryPool>) -> Option<Self> {
        pool.downcast_ref::<Self>().cloned()
    }

    pub(crate) fn limit(&self) -> u64 {
        self.inner.limit
    }

    pub(crate) fn timeout(&self) -> Option<Duration> {
        self.inner.timeout
    }

    /// Evict from `cache` when queries need memory.
    pub(crate) fn watch(&self, rank: Rank, cache: Weak<dyn Evict>) {
        let mut caches = self.inner.caches.lock().unwrap();
        caches.retain(|(_, cache)| cache.strong_count() > 0);
        caches.push((rank, cache));
        caches.sort_by_key(|(rank, _)| *rank);
    }

    /// Charge `bytes` of a cache, unless they do not fit. Evicts nothing, so a
    /// cache may call it while locked.
    pub(crate) fn cache(&self, bytes: u64) -> Option<Charge> {
        let mut state = self.inner.state.lock().unwrap();
        if state.used() + bytes > self.inner.limit {
            return None;
        }
        state.cached += bytes;
        state.update();
        Some(Charge {
            pool: self.clone(),
            bytes,
        })
    }

    /// [`Self::cache`], evicting others first. Not to be called while locked.
    pub(crate) fn cache_evicting(&self, bytes: u64) -> Option<Charge> {
        loop {
            if let Some(charge) = self.cache(bytes) {
                return Some(charge);
            }
            let used = self.inner.state.lock().unwrap().used();
            if !self.evict((used + bytes).saturating_sub(self.inner.limit)) {
                return None;
            }
        }
    }

    /// Device requests hold `after` bytes instead of `before`.
    pub(crate) fn adapter(&self, before: u64, after: u64) {
        let mut state = self.inner.state.lock().unwrap();
        state.adapter = state.adapter + after - before;
        state.update();
    }

    /// Whether caches gave anything up to free `bytes`.
    fn evict(&self, bytes: u64) -> bool {
        self.evict_through(Rank::Column, bytes)
    }

    /// Whether a cache that keeps decoded columns with its entries gave up its
    /// oldest one.
    pub(crate) fn evict_users(&self) -> bool {
        self.evict_through(Rank::Dictionary, 1)
    }

    fn evict_through(&self, last: Rank, bytes: u64) -> bool {
        let cached = || self.inner.state.lock().unwrap().cached;
        let mut caches: Vec<_> = self.inner.caches.lock().unwrap().clone();
        caches.retain(|(rank, _)| *rank <= last);
        let start = cached();
        for cache in caches.iter().filter_map(|(_, cache)| cache.upgrade()) {
            let freed = start.saturating_sub(cached());
            if freed >= bytes {
                break;
            }
            cache.evict(bytes - freed);
        }
        let freed = start.saturating_sub(cached());
        self.inner.state.lock().unwrap().evicted += freed;
        freed > 0
    }

    /// Wait until this query may run: with fewer than the maximum, or `alone`.
    pub(crate) async fn admit(&self, alone: bool) -> Admitted {
        let _turn = self.inner.turn.lock().await;
        if alone {
            self.stop_background();
        }
        loop {
            let left = self.inner.left.notified();
            {
                let mut running = self.inner.running.lock().unwrap();
                let active = || {
                    let queries = running.queries.values();
                    queries.filter(|q| q.idle.is_none_or(|since| since.elapsed() < IDLE))
                };
                let free = match alone {
                    true => active().count() == 0,
                    false => {
                        let others = active().filter(|q| !q.background);
                        others.count() < self.inner.max_queries && active().all(|q| !q.alone)
                    }
                };
                if free {
                    let id = running.next;
                    running.next += 1;
                    let query = Query {
                        alone,
                        background: false,
                        idle: None,
                    };
                    running.queries.insert(id, query);
                    return Admitted {
                        pool: self.clone(),
                        id,
                    };
                }
            }
            // Nothing announces that a consumer has been away for long enough.
            tokio::select! {
                () = left => {}
                () = tokio::time::sleep(IDLE / 4) => {}
            }
        }
    }

    /// A place for work that nobody waits for. It has to stop when
    /// [`Background::stopped`] says so: when reservations take more than half
    /// of the limit, or a query has to run alone.
    #[cfg(feature = "database")]
    pub(crate) fn background(&self) -> Background {
        let mut running = self.inner.running.lock().unwrap();
        let id = running.next;
        running.next += 1;
        let query = Query {
            alone: false,
            background: true,
            idle: None,
        };
        running.queries.insert(id, query);
        Background(Admitted {
            pool: self.clone(),
            id,
        })
    }

    pub(crate) fn stop_background(&self) {
        self.inner.stop.notify_waiters();
    }

    pub(crate) fn retried(&self) {
        self.inner.state.lock().unwrap().retried += 1;
    }

    /// Wait until the tasks of a failed attempt have given their memory back
    /// and are gone, as they count for the shares even with none: nothing is
    /// left, or no more comes. Tables made from device results keep theirs.
    pub(crate) async fn settle(&self) {
        let held = || {
            let state = self.inner.state.lock().unwrap();
            let bytes = state.spillable + state.unspillable + state.adapter;
            (bytes, state.spillers + state.mergers)
        };
        let (mut last, mut same) = (held(), 0);
        for _ in 0..400 {
            if last == (0, 0) || same == 20 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            let now = held();
            same = if now == last { same + 1 } else { 0 };
            last = now;
        }
    }

    /// Reserve `additional` bytes, or say how many are missing.
    fn admit_bytes(&self, reservation: &MemoryReservation, additional: u64) -> Result<(), Missing> {
        let mut state = self.inner.state.lock().unwrap();
        let spills = reservation.consumer().can_spill();
        if spills {
            let left = (self.inner.limit)
                .saturating_sub(state.unspillable)
                .saturating_sub(state.adapter);
            // With many of them a share may be too little to even start.
            let share = (left / state.spillers.max(1)).max(self.inner.limit / LEAST_SHARE);
            if reservation.size() as u64 + additional > share {
                return Err(Missing::Share(share));
            }
        }
        if merges(reservation.consumer()) {
            let share = self.inner.limit / 2 / state.mergers.max(1);
            let share = share.max(self.inner.limit / LEAST_SHARE);
            // A merge of spilled runs reads fewer of them when refused. One of
            // sorted batches in memory needs them all, so it may have more than
            // its share while enough is left for the others.
            let free = self.inner.limit.saturating_sub(state.used() + additional);
            if reservation.size() as u64 + additional > share && free < self.inner.limit / 4 {
                return Err(Missing::Share(share));
            }
        }
        let used = state.used() + additional;
        if used > self.inner.limit {
            return Err(Missing::Bytes(used - self.inner.limit));
        }
        if spills {
            state.spillable += additional;
        } else {
            state.unspillable += additional;
        }
        state.update();
        let tight = state.used() - state.cached > self.inner.limit / 2;
        drop(state);
        if tight {
            self.stop_background();
        }
        Ok(())
    }
}

enum Missing {
    /// Of an operator with a share of this many bytes.
    Share(u64),
    Bytes(u64),
}

impl MemoryPool for QueryPool {
    fn name(&self) -> &str {
        "cuberel"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        let mut state = self.inner.state.lock().unwrap();
        state.spillers += u64::from(consumer.can_spill());
        state.mergers += u64::from(merges(consumer));
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        let mut state = self.inner.state.lock().unwrap();
        state.spillers -= u64::from(consumer.can_spill());
        state.mergers -= u64::from(merges(consumer));
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        let mut state = self.inner.state.lock().unwrap();
        if reservation.consumer().can_spill() {
            state.spillable += additional as u64;
        } else {
            state.unspillable += additional as u64;
        }
        state.update();
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        let mut state = self.inner.state.lock().unwrap();
        if reservation.consumer().can_spill() {
            state.spillable -= shrink as u64;
        } else {
            state.unspillable -= shrink as u64;
        }
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        loop {
            let missing = match self.admit_bytes(reservation, additional as u64) {
                Ok(()) => return Ok(()),
                Err(missing) => missing,
            };
            if let Missing::Bytes(bytes) = missing
                && self.evict(bytes)
            {
                continue;
            }
            let why = match missing {
                Missing::Share(share) => format!("its share is {share} bytes"),
                Missing::Bytes(bytes) => format!("{bytes} bytes are missing"),
            };
            return Err(resources_datafusion_err!(
                "{} holds {} bytes and needs {additional} more, but {why} under the memory limit of {} bytes",
                reservation.consumer().name(),
                reservation.size(),
                self.inner.limit
            ));
        }
    }

    fn reserved(&self) -> usize {
        self.inner.state.lock().unwrap().used() as usize
    }

    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Finite(self.inner.limit as usize)
    }
}

impl fmt::Debug for QueryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stats().fmt(f)
    }
}

impl fmt::Display for QueryPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        write!(
            f,
            "cuberel(used: {}, limit: {})",
            stats.query_bytes + stats.adapter_bytes + stats.cached_bytes,
            stats.limit_bytes
        )
    }
}

/// Bytes of one cache entry, given back when dropped.
#[derive(Debug)]
pub(crate) struct Charge {
    pool: QueryPool,
    bytes: u64,
}

impl Charge {
    /// Give `bytes` of this charge to a charge of their own, even if there are
    /// more of them than it has.
    pub(crate) fn split(&mut self, bytes: u64) -> Charge {
        if bytes > self.bytes {
            let mut state = self.pool.inner.state.lock().unwrap();
            state.cached += bytes - self.bytes;
            state.update();
            self.bytes = bytes;
        }
        self.bytes -= bytes;
        Charge {
            pool: self.pool.clone(),
            bytes,
        }
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.pool.inner.state.lock().unwrap().cached -= self.bytes;
    }
}

/// A running query's place; free again when dropped.
pub(crate) struct Admitted {
    pool: QueryPool,
    id: u64,
}

impl Admitted {
    /// Whether the query now waits for its consumer.
    pub(crate) fn idle(&self, idle: bool) {
        let mut running = self.pool.inner.running.lock().unwrap();
        if let Some(query) = running.queries.get_mut(&self.id) {
            query.idle = idle.then(Instant::now);
        }
    }
}

/// The place of [`QueryPool::background`].
#[cfg(feature = "database")]
pub(crate) struct Background(Admitted);

#[cfg(feature = "database")]
impl Background {
    /// Wait until it has to stop.
    pub(crate) async fn stopped(&self) {
        self.0.pool.inner.stop.notified().await;
    }
}

impl Drop for Admitted {
    fn drop(&mut self) {
        let mut running = self.pool.inner.running.lock().unwrap();
        running.queries.remove(&self.id);
        drop(running);
        self.pool.inner.left.notify_waiters();
    }
}

/// Charge the device requests and caches of `options` to `pool`.
pub(super) fn attach(pool: &QueryPool, options: &super::AdapterOptions) {
    if let Some(engine) = &options.engine {
        engine.resources.attach(pool);
        engine.dictionaries.attach(pool);
        if let Some(cache) = &engine.input_cache {
            cache.attach(pool);
        }
        if let Some(cache) = &engine.resident_build_cache {
            cache.attach(pool);
        }
    }
    if let Some(cache) = &options.rewrites.result_cache {
        cache.attach(pool);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Cache(Mutex<Vec<Charge>>, AtomicU64);
    impl Evict for Cache {
        fn evict(&self, bytes: u64) {
            let mut freed = 0;
            while freed < bytes {
                let Some(charge) = self.0.lock().unwrap().pop() else {
                    break;
                };
                freed += charge.bytes;
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn reservations_evict_caches_and_then_fail() {
        let pool = QueryPool::new(100);
        let cache = Arc::new(Cache(Mutex::default(), AtomicU64::new(0)));
        let weak: Weak<dyn Evict> = Arc::downgrade(&cache) as _;
        pool.watch(Rank::Upload, weak);
        for _ in 0..4 {
            let charge = pool.cache(25).unwrap();
            cache.0.lock().unwrap().push(charge);
        }
        assert!(pool.cache(1).is_none());
        let shared: Arc<dyn MemoryPool> = Arc::new(pool.clone());
        let query = MemoryConsumer::new("build").register(&shared);
        query.try_grow(30).unwrap();
        assert_eq!(cache.1.load(Ordering::Relaxed), 2);
        assert_eq!(pool.stats().cached_bytes, 50);
        pool.adapter(0, 40);
        let error = query.try_grow(31).unwrap_err().to_string();
        assert!(error.contains("1 bytes are missing"), "{error}");
        assert_eq!(pool.stats().query_bytes, 30);
        query.try_grow(30).unwrap();
        drop(query);
        pool.adapter(40, 0);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(pool.stats().peak_bytes, 120);
    }

    #[test]
    fn operators_that_spill_share_what_others_leave() {
        let pool: Arc<dyn MemoryPool> = Arc::new(QueryPool::new(100));
        let spiller = || {
            MemoryConsumer::new("sort")
                .with_can_spill(true)
                .register(&pool)
        };
        let build = MemoryConsumer::new("build").register(&pool);
        build.try_grow(40).unwrap();
        let (a, b) = (spiller(), spiller());
        a.try_grow(30).unwrap();
        assert!(a.try_grow(1).is_err());
        drop(b);
        a.try_grow(30).unwrap();
    }

    #[test]
    fn merges_may_exceed_their_share_while_memory_is_free() {
        let pool: Arc<dyn MemoryPool> = Arc::new(QueryPool::new(160));
        let merge = || MemoryConsumer::new("ExternalSorterMerge[0]").register(&pool);
        let (a, b) = (merge(), merge());
        a.try_grow(120).unwrap();
        assert!(a.try_grow(1).is_err());
        b.try_grow(40).unwrap();
    }

    #[tokio::test]
    async fn settled_means_no_one_shares() {
        let pool = QueryPool::new(160);
        let shared: Arc<dyn MemoryPool> = Arc::new(pool.clone());
        let late = MemoryConsumer::new("ExternalSorterMerge[0]").register(&shared);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            drop(late);
        });
        pool.settle().await;
        let merge = MemoryConsumer::new("ExternalSorterMerge[0]").register(&shared);
        merge.try_grow(80).unwrap();
    }

    #[tokio::test]
    async fn queries_wait_for_their_turn() {
        let pool = QueryPool::new(100).with_max_queries(2);
        let first = pool.admit(false).await;
        let second = pool.admit(false).await;
        let mut third = Box::pin(pool.admit(false));
        assert!((&mut third).now_or_never().is_none());
        drop(first);
        let third = third.await;
        let mut alone = Box::pin(pool.admit(true));
        assert!((&mut alone).now_or_never().is_none());
        drop(second);
        assert!((&mut alone).now_or_never().is_none());
        // A consumer that does not come back keeps nobody waiting.
        third.idle(true);
        let alone = alone.await;
        assert!(pool.admit(false).now_or_never().is_none());
        drop(alone);
        pool.admit(false).await;
    }
}
