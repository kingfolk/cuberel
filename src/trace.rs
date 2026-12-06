//! Opt-in query-local host timeline. No device operations or GPU timestamps.
//!
//! Explicit contexts cross async/task boundaries. Thread-local attachment is only
//! for synchronous worker scopes: never hold an `Entered` guard across `.await`.
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

static NEXT_QUERY: AtomicU64 = AtomicU64::new(1);
const MAX_SPANS: usize = 100_000;
const MAX_SAFE: u64 = (1_u64 << 53) - 1;

#[derive(Debug)]
struct Record {
    parent: Option<usize>,
    name: String,
    start: u64,
    end: Option<u64>,
    thread: String,
    request: Option<usize>,
    partition: Option<usize>,
    fragment: Option<String>,
}
#[derive(Debug, Default)]
struct Journal {
    records: Vec<Record>,
    dropped: u64,
    sealed: bool,
}
#[derive(Debug)]
struct State {
    id: u64,
    origin: Instant,
    limit: usize,
    journal: Mutex<Journal>,
}
impl State {
    fn now(&self) -> u64 {
        self.origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
}
/// One bounded capture, owned by the caller. Create a fresh one for each query.
#[derive(Clone, Debug)]
pub struct QueryTrace {
    state: Arc<State>,
}
impl QueryTrace {
    /// Retain at most `min(limit, 100_000)` scopes. Zero retains none. Storage is
    /// allocated only as scopes start; truncation drops whole descendant subtrees.
    pub fn new(limit: usize) -> Self {
        Self {
            state: Arc::new(State {
                id: NEXT_QUERY.fetch_add(1, Ordering::Relaxed),
                origin: Instant::now(),
                limit: limit.min(MAX_SPANS),
                journal: Mutex::default(),
            }),
        }
    }
    pub fn context(&self) -> TraceContext {
        TraceContext {
            state: self.state.clone(),
            parent: None,
            request: None,
            partition: None,
            fragment: None,
            enabled: true,
        }
    }
    /// Read-only, possibly partial view. Open scopes have null ends, never invented
    /// timestamps. Call after completion/drain for a completed-query view.
    pub fn snapshot(&self) -> Value {
        let journal = self.state.journal.lock().unwrap_or_else(|e| e.into_inner());
        let violations = journal
            .records
            .iter()
            .filter(|r| {
                r.parent.is_some_and(|p| {
                    let parent = &journal.records[p];
                    r.start < parent.start
                        || parent
                            .end
                            .is_some_and(|end| r.end.is_none_or(|child_end| child_end > end))
                })
            })
            .count();
        json!({"query_id": self.state.id, "clock": "monotonic_host_ns", "sealed": journal.sealed,
            "dropped": journal.dropped, "open_spans": journal.records.iter().filter(|r| r.end.is_none()).count(),
            "containment_violations": violations,
            "spans": journal.records.iter().enumerate().map(|(id,r)| json!({"id":id,"parent_id":r.parent,"name":r.name,"start_ns":r.start,"end_ns":r.end,"thread":r.thread,"request_id":r.request,"partition":r.partition,"fragment":r.fragment})).collect::<Vec<_>>()})
    }
    /// Stop new scopes. Existing scopes still record their actual ends. This does
    /// not wait for workers, cancel work or synchronize a device.
    pub fn seal(&self) {
        self.state
            .journal
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sealed = true;
    }
}
/// Explicit lineage for one query. Clones share only that query's bounded journal.
#[derive(Clone, Debug)]
pub struct TraceContext {
    state: Arc<State>,
    parent: Option<usize>,
    request: Option<usize>,
    partition: Option<usize>,
    fragment: Option<String>,
    enabled: bool,
}
impl TraceContext {
    /// A logical interval which may cross awaits/threads. Does not attach TLS.
    pub fn span(&self, name: &str) -> TraceSpan {
        self.start(name, "async".into(), false)
    }
    pub(crate) fn thread_span(&self, name: &str) -> TraceSpan {
        self.start(name, format!("{:?}", std::thread::current().id()), false)
    }
    fn start(&self, name: &str, thread: String, request: bool) -> TraceSpan {
        let mut child = self.clone();
        let mut journal = self.state.journal.lock().unwrap_or_else(|e| e.into_inner());
        if !self.enabled
            || journal.sealed
            || journal.records.len() >= self.state.limit
            || self
                .parent
                .is_some_and(|p| journal.records[p].end.is_some())
        {
            if self.enabled {
                journal.dropped = journal.dropped.saturating_add(1).min(MAX_SAFE);
            }
            child.enabled = false;
            return TraceSpan {
                context: child,
                id: None,
            };
        }
        let id = journal.records.len();
        if request {
            child.request = Some(id);
        }
        journal.records.push(Record {
            parent: self.parent,
            name: name.chars().take(256).collect(),
            start: self.state.now(),
            end: None,
            thread,
            request: child.request,
            partition: child.partition,
            fragment: child.fragment.clone(),
        });
        child.parent = Some(id);
        TraceSpan {
            context: child,
            id: Some(id),
        }
    }
    pub(crate) fn request(&self, partition: Option<usize>, fragment: Option<&str>) -> TraceSpan {
        let mut context = self.clone();
        context.partition = partition;
        context.fragment = fragment.map(|s| s.chars().take(256).collect());
        context.start("请求（含排队）", "async".into(), true)
    }
    /// Attach only while executing synchronous code on this thread. Nested scopes
    /// restore their predecessor on error/unwind. The guard is deliberately !Send.
    pub fn enter(&self) -> Entered {
        Entered {
            previous: CURRENT.with(|c| c.replace(Some(self.clone()))),
            _thread: PhantomData,
        }
    }
}
/// RAII logical span. Drop records the actual endpoint, including error/unwind.
/// Keeping a context does not extend its parent's lifetime. For cancellation,
/// retain the query root until workers drain, or inspect the partial diagnostics.
#[derive(Debug)]
pub struct TraceSpan {
    context: TraceContext,
    id: Option<usize>,
}
impl TraceSpan {
    pub fn context(&self) -> TraceContext {
        self.context.clone()
    }
}
impl Drop for TraceSpan {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let end = self.context.state.now();
            self.context
                .state
                .journal
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .records[id]
                .end = Some(end);
        }
    }
}
thread_local! { static CURRENT: RefCell<Option<TraceContext>> = const { RefCell::new(None) }; }
pub struct Entered {
    previous: Option<TraceContext>,
    _thread: PhantomData<Rc<()>>,
}
impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.with(|c| {
            c.replace(self.previous.take());
        });
    }
}
pub(crate) struct LocalSpan {
    _entered: Entered,
    _span: TraceSpan,
}
/// Low-level hooks inherit an explicitly attached synchronous worker context.
pub(crate) fn scoped(name: &str) -> Option<LocalSpan> {
    let context = CURRENT.with(|c| c.borrow().clone())?;
    let span = context.start(name, format!("{:?}", std::thread::current().id()), false);
    let entered = span.context.enter();
    Some(LocalSpan {
        _entered: entered,
        _span: span,
    })
}

#[cfg(test)]
mod tests {
    use super::{QueryTrace, scoped};
    #[test]
    fn bounded_unwind_and_thread_isolation() {
        assert!(scoped("off").is_none());
        let trace = QueryTrace::new(3);
        let root = trace.context().span("root");
        {
            let _entered = root.context().enter();
            let _a = scoped("a");
            let _ = std::panic::catch_unwind(|| {
                let _b = scoped("b");
                panic!("unwind");
            });
            let _dropped = scoped("omitted");
            std::thread::spawn(|| assert!(scoped("no implicit inheritance").is_none()))
                .join()
                .unwrap();
        }
        drop(root);
        trace.seal();
        let data = trace.snapshot();
        assert_eq!(data["spans"].as_array().unwrap().len(), 3);
        assert_eq!(data["dropped"], 1);
        assert_eq!(data["open_spans"], 0);
        assert_eq!(data["containment_violations"], 0);
        assert!(scoped("restored").is_none());
        let other = QueryTrace::new(0);
        drop(other.context().span("zero"));
        assert_eq!(other.snapshot()["dropped"], 1);
    }
    #[test]
    fn overlapping_threads_queries_and_early_parent_close_are_explicit() {
        let a = QueryTrace::new(10);
        let b = QueryTrace::new(10);
        let root = a.context().span("root");
        let context = root.context();
        let (tx, rx) = std::sync::mpsc::channel();
        let (go, wait) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _attach = context.enter();
            let _child = scoped("worker");
            tx.send(()).unwrap();
            wait.recv().unwrap();
        });
        rx.recv().unwrap();
        assert_eq!(a.snapshot()["open_spans"], 2);
        drop(root); // simulate a cancelled caller while an admitted worker continues
        assert_eq!(a.snapshot()["containment_violations"], 1);
        go.send(()).unwrap();
        worker.join().unwrap();
        a.seal();
        assert_eq!(a.snapshot()["open_spans"], 0);
        assert_eq!(a.snapshot()["containment_violations"], 1);
        drop(b.context().span("independent"));
        assert_eq!(b.snapshot()["spans"].as_array().unwrap().len(), 1);
        let late = a.context().span("sealed");
        drop(late);
        assert_eq!(a.snapshot()["dropped"], 1);
    }
}
