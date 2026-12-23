//! Opt-in query-local host timeline. No device operations or GPU timestamps.
//!
//! Explicit contexts cross async/task boundaries. Thread-local attachment is only
//! for synchronous worker scopes: never hold an `Entered` guard across `.await`.
use cubecl::benchmark::Instant;
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread::ThreadId,
};

static NEXT_QUERY: AtomicU64 = AtomicU64::new(1);
const MAX_SPANS: usize = 100_000;
const MAX_SAFE: u64 = (1_u64 << 53) - 1;

/// CPU time consumed by the calling thread, in ns (`CLOCK_THREAD_CPUTIME_ID`).
/// Unlike wall time it does not advance while the thread waits, sleeps or is
/// descheduled. `None` where the platform clock is unavailable.
#[cfg(any(target_vendor = "apple", target_os = "linux"))]
fn thread_cpu_ns() -> Option<u64> {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: u32, ts: *mut Timespec) -> i32;
    }
    #[cfg(target_vendor = "apple")]
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    #[cfg(target_os = "linux")]
    const CLOCK_THREAD_CPUTIME_ID: u32 = 3;
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: POSIX clock_gettime writes one properly aligned timespec.
    if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) } != 0 {
        return None;
    }
    let ns = u64::try_from(ts.sec).ok()?.checked_mul(1_000_000_000)?;
    ns.checked_add(u64::try_from(ts.nsec).ok()?)
}
#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
fn thread_cpu_ns() -> Option<u64> {
    None
}

/// Static source identity of a timing site; this is not a sampled call stack.
#[derive(Clone, Copy, Debug)]
pub struct SourceLocation {
    function: &'static str,
    file: &'static str,
    line: u32,
    operation: Option<&'static str>,
}
impl SourceLocation {
    #[doc(hidden)]
    pub const fn new(function: &'static str, file: &'static str, line: u32) -> Self {
        Self {
            function,
            file,
            line,
            operation: None,
        }
    }
    /// Name a main call covered by the scope, not a separately timed function.
    pub const fn with_operation(mut self, operation: &'static str) -> Self {
        self.operation = Some(operation);
        self
    }
    fn json(self) -> Value {
        let bounded = |text: &str| text.chars().take(1024).collect::<String>();
        json!({"function": bounded(self.function.strip_suffix("::__cuberel_trace_site").unwrap_or(self.function)),
            "file": bounded(self.file), "line": self.line, "operation": self.operation.map(bounded)})
    }
}
/// Capture the enclosing Rust function and the exact instrumentation file/line.
/// Compiler type identity supplies the function name, including closure scopes.
#[macro_export]
macro_rules! trace_source {
    () => {{
        fn __cuberel_trace_site() {}
        $crate::trace::SourceLocation::new(
            ::std::any::type_name_of_val(&__cuberel_trace_site),
            file!(),
            line!(),
        )
    }};
}
macro_rules! scope {
    ($name:expr) => {
        $crate::trace::scoped_at($name, Some($crate::trace_source!()))
    };
    ($name:expr, $operation:expr) => {
        $crate::trace::scoped_at(
            $name,
            Some($crate::trace_source!().with_operation($operation)),
        )
    };
}
pub(crate) use scope;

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
    source: Option<SourceLocation>,
    cpu_ns: Option<u64>,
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
    thread_cpu: bool,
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
        Self::build(limit, false)
    }
    /// Like [`QueryTrace::new`], and every thread-bound span also records
    /// `cpu_ns`: CPU time the thread consumed between the span's start and end.
    /// `cpu_ns` well below wall time means waiting/blocked/descheduled; close to
    /// it means the thread was computing. Async spans (which may cross threads)
    /// and spans ended on another thread record `null`. Costs two extra clock
    /// reads (~0.2 µs each on Apple Silicon) per thread-bound span.
    pub fn with_thread_cpu_time(limit: usize) -> Self {
        Self::build(limit, true)
    }
    fn build(limit: usize, thread_cpu: bool) -> Self {
        Self {
            state: Arc::new(State {
                id: NEXT_QUERY.fetch_add(1, Ordering::Relaxed),
                origin: Instant::now(),
                limit: limit.min(MAX_SPANS),
                thread_cpu,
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
            "spans": journal.records.iter().enumerate().map(|(id,r)| {
                let mut span = json!({"id":id,"parent_id":r.parent,"name":r.name,"start_ns":r.start,"end_ns":r.end,"thread":r.thread,"request_id":r.request,"partition":r.partition,"fragment":r.fragment,"source":r.source.map(SourceLocation::json)});
                // Only CPU-time captures carry the field, keeping older readers valid.
                if self.state.thread_cpu {
                    span["cpu_ns"] = json!(r.cpu_ns.map(|n| n.min(MAX_SAFE)));
                }
                span
            }).collect::<Vec<_>>()})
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
        self.start(name, "async".into(), false, None)
    }
    /// Start a logical interval with a source identity from `trace_source!()`.
    pub fn span_with_source(&self, name: &str, source: SourceLocation) -> TraceSpan {
        self.start(name, "async".into(), false, Some(source))
    }
    pub(crate) fn thread_span(&self, name: &str, source: SourceLocation) -> TraceSpan {
        self.start(name, thread_label(), false, Some(source))
    }
    fn start(
        &self,
        name: &str,
        thread: String,
        request: bool,
        source: Option<SourceLocation>,
    ) -> TraceSpan {
        let mut child = self.clone();
        let wants_cpu = self.state.thread_cpu && thread != "async";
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
                cpu: None,
            };
        }
        let id = journal.records.len();
        let start = self.state.now();
        // CPU start right after wall start (and CPU end right before wall end)
        // keeps the CPU interval inside the wall interval.
        let cpu = wants_cpu
            .then(|| thread_cpu_ns().map(|ns| (ns, std::thread::current().id())))
            .flatten();
        if request {
            child.request = Some(id);
        }
        journal.records.push(Record {
            parent: self.parent,
            name: name.chars().take(256).collect(),
            start,
            end: None,
            thread,
            request: child.request,
            partition: child.partition,
            fragment: child.fragment.clone(),
            source,
            cpu_ns: None,
        });
        child.parent = Some(id);
        TraceSpan {
            context: child,
            id: Some(id),
            cpu,
        }
    }
    pub(crate) fn request(
        &self,
        partition: Option<usize>,
        fragment: Option<&str>,
        source: SourceLocation,
    ) -> TraceSpan {
        let mut context = self.clone();
        context.partition = partition;
        context.fragment = fragment.map(|s| s.chars().take(256).collect());
        context.start("请求（含排队）", "async".into(), true, Some(source))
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
    /// Thread CPU clock and thread at start, for thread-bound CPU-time captures.
    cpu: Option<(u64, ThreadId)>,
}
impl TraceSpan {
    pub fn context(&self) -> TraceContext {
        self.context.clone()
    }
}
impl Drop for TraceSpan {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            // A span ended on another thread has no meaningful single-thread CPU time.
            let cpu_ns = self.cpu.and_then(|(start, thread)| {
                (std::thread::current().id() == thread)
                    .then(thread_cpu_ns)
                    .flatten()
                    .map(|now| now.saturating_sub(start))
            });
            let end = self.context.state.now();
            let mut journal = self
                .context
                .state
                .journal
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let record = &mut journal.records[id];
            record.end = Some(end);
            record.cpu_ns = cpu_ns;
        }
    }
}
fn thread_label() -> String {
    format!("{:?}", std::thread::current().id())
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
#[cfg(test)]
pub(crate) fn scoped(name: &str) -> Option<LocalSpan> {
    scoped_at(name, None)
}
pub(crate) fn scoped_at(name: &str, source: Option<SourceLocation>) -> Option<LocalSpan> {
    let context = CURRENT.with(|c| c.borrow().clone())?;
    let span = context.start(name, thread_label(), false, source);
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
    fn source_identity_records_function_and_exact_callsite() {
        let trace = QueryTrace::new(8);
        let site = crate::trace_source!();
        let expected_line = line!() - 1;
        let root = trace.context().span_with_source("same label", site);
        {
            let _entered = root.context().enter();
            let _child = super::scope!("same label", "cuberel::DevicePipeline::materialize");
        }
        drop(root);
        let data = trace.snapshot();
        let source = &data["spans"][0]["source"];
        assert_eq!(
            source["function"],
            "cuberel::trace::tests::source_identity_records_function_and_exact_callsite"
        );
        assert_eq!(source["file"], "src/trace.rs");
        assert_eq!(source["line"], expected_line);
        assert_eq!(
            data["spans"][1]["source"]["operation"],
            "cuberel::DevicePipeline::materialize"
        );
        assert!(source["operation"].is_null());
        // Existing callers have no fabricated source identity.
        let legacy = QueryTrace::new(1);
        drop(legacy.context().span("no source"));
        assert!(legacy.snapshot()["spans"][0]["source"].is_null());
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn thread_cpu_time_separates_computing_from_waiting() {
        use std::time::{Duration, Instant};
        let trace = QueryTrace::with_thread_cpu_time(8);
        let root = trace.context().span("async root");
        {
            let _entered = root.context().enter();
            {
                let _busy = scoped("busy");
                let start = Instant::now();
                let mut x = 0_u64;
                while start.elapsed() < Duration::from_millis(20) {
                    x = std::hint::black_box(x.wrapping_add(1));
                }
            }
            {
                let _sleep = scoped("sleep");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        drop(root);
        let data = trace.snapshot();
        let span = |i: usize| &data["spans"][i];
        let wall =
            |i: usize| span(i)["end_ns"].as_u64().unwrap() - span(i)["start_ns"].as_u64().unwrap();
        assert!(span(0)["cpu_ns"].is_null(), "async spans may cross threads");
        let busy = span(1)["cpu_ns"].as_u64().unwrap();
        let sleep = span(2)["cpu_ns"].as_u64().unwrap();
        // Other tests may take the CPU from a busy thread, never give it time.
        assert!(busy <= wall(1) * 11 / 10, "busy {busy} of wall {}", wall(1));
        assert!(busy > 5 * sleep, "busy {busy}, sleep {sleep}");
        assert!(sleep * 10 < wall(2), "sleep {sleep} of wall {}", wall(2));
        // Default captures keep their previous shape.
        let plain = QueryTrace::new(4);
        {
            let root = plain.context().span("root");
            let _entered = root.context().enter();
            drop(scoped("worker"));
        }
        assert!(plain.snapshot()["spans"][1].get("cpu_ns").is_none());
    }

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
