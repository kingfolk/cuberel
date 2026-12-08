//! A bounded, process-local diagnostic journal for correlated query observations.
//! This file is intentionally standalone and uses only the Rust standard library.

use std::{eprintln, format, thread_local};
use std::string::{String, ToString};
use std::vec::Vec;
use std::cell::RefCell;
use std::fs::OpenOptions;
use std::io::Write;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const EVENT_LIMIT: usize = 100_000;
const COMMAND_LIMIT: usize = 16_384;
#[cfg(not(test))]
const FINISH_DRAIN_LIMIT: Duration = Duration::from_secs(10);
#[cfg(test)]
const FINISH_DRAIN_LIMIT: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Context {
    pub query_id: u64,
    pub request_id: Option<usize>,
    pub host_span_id: Option<usize>,
    pub partition: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub context: Context,
    pub event_id: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct TlsState {
    context: Option<Context>,
    related_event_id: Option<usize>,
    generation: Option<u64>,
}

thread_local! {
    static TLS_STATE: RefCell<TlsState> = const { RefCell::new(TlsState { context: None, related_event_id: None, generation: None }) };
    static TLS_STACK: RefCell<Vec<(u64, usize)>> = const { RefCell::new(Vec::new()) };
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static ACTIVE_QUERY_ID: AtomicU64 = AtomicU64::new(0);
static ACTIVE_GENERATION: AtomicU64 = AtomicU64::new(0);
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
static LAST_QUERY_ID: OnceLock<Mutex<Option<u64>>> = OnceLock::new();
static JOURNAL: OnceLock<(Mutex<Option<Journal>>, Condvar)> = OnceLock::new();

fn global() -> &'static (Mutex<Option<Journal>>, Condvar) {
    JOURNAL.get_or_init(|| (Mutex::new(None), Condvar::new()))
}

fn last_query_id() -> &'static Mutex<Option<u64>> {
    LAST_QUERY_ID.get_or_init(|| Mutex::new(None))
}

struct Event {
    id: usize,
    parent_id: Option<usize>,
    related_event_id: Option<usize>,
    name: &'static str,
    detail: Option<String>,
    kind: &'static str,
    start_ns: u64,
    end_ns: Option<u64>,
    thread: String,
    end_thread: Option<String>,
    bytes: u64,
    context: Context,
}

struct Command {
    id: usize,
    ops: usize,
    cause: Option<Link>,
    dispatches: Vec<Link>,
    registered_ns: u64,
    callback_ns: Option<u64>,
    completed: bool,
    gpu_start_ns: Option<u64>,
    gpu_end_ns: Option<u64>,
    cpu_schedule_start_ns: Option<u64>,
    cpu_schedule_end_ns: Option<u64>,
}

struct Journal {
    query_id: u64,
    generation: u64,
    origin: Instant,
    host_clock: Option<HostClock>,
    path: PathBuf,
    closing: bool,
    dropped: u64,
    events: Vec<Event>,
    commands: Vec<Command>,
}

fn elapsed_ns(origin: Instant) -> u64 {
    origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

/// The query origin expressed on the host clock Metal uses for
/// `GPUStartTime`/`GPUEndTime` (mach absolute time, i.e. `CLOCK_UPTIME_RAW`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostClock {
    origin_ns: u64,
    /// Width of the tightest (uptime, Instant, uptime) sampling bracket plus
    /// one native timer tick (both reads can land on the same tick).
    uncertainty_ns: u64,
}

#[cfg(target_vendor = "apple")]
fn uptime_raw_ns() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock_id: u32) -> u64;
    }
    const CLOCK_UPTIME_RAW: u32 = 8;
    // SAFETY: libSystem function without pointer arguments; returns 0 on error.
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
}

/// Duration of one mach timer tick in ns, rounded up (≈42 ns on Apple Silicon).
#[cfg(target_vendor = "apple")]
fn native_tick_ns() -> Option<u64> {
    #[repr(C)]
    struct TimebaseInfo {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_timebase_info(info: *mut TimebaseInfo) -> i32;
    }
    let mut info = TimebaseInfo { numer: 0, denom: 0 };
    // SAFETY: writes the two fields of a valid, properly aligned struct.
    if unsafe { mach_timebase_info(&mut info) } != 0 || info.denom == 0 {
        return None;
    }
    Some(u64::from(info.numer).div_ceil(u64::from(info.denom)))
}

/// Sample the query origin on the native clock without assuming how `Instant`
/// is implemented: keep the narrowest of several bracketed samples.
#[cfg(target_vendor = "apple")]
fn host_clock(origin: Instant) -> Option<HostClock> {
    let tick = native_tick_ns()?;
    let mut best: Option<HostClock> = None;
    for _ in 0..16 {
        let before = uptime_raw_ns();
        let now = Instant::now();
        let after = uptime_raw_ns();
        if before == 0 || after < before {
            return None;
        }
        let width = after - before;
        let elapsed = u64::try_from(now.saturating_duration_since(origin).as_nanos()).ok()?;
        let origin_ns = (before + width / 2).checked_sub(elapsed)?;
        if best.is_none_or(|b| width < b.uncertainty_ns) {
            best = Some(HostClock { origin_ns, uncertainty_ns: width });
        }
    }
    best.map(|b| HostClock { uncertainty_ns: b.uncertainty_ns + tick, ..b })
}

#[cfg(not(target_vendor = "apple"))]
fn host_clock(_origin: Instant) -> Option<HostClock> {
    None
}

fn native_ns(value: f64) -> Option<u64> {
    let scaled = value * 1_000_000_000.0;
    let rounded = scaled.round();
    if !value.is_finite() || value <= 0.0 || !scaled.is_finite() || rounded >= u64::MAX as f64 {
        None
    } else {
        Some(rounded as u64)
    }
}

fn current_thread() -> String {
    format!("{:?}", thread::current().id())
}

/// Start a query journal only when `CUBEREL_DEEP_TRACE_FILE` is present.
/// Query ids must increase monotonically and never be reused during this process.
pub fn begin(query_id: u64, origin: Instant) {
    let path = match std::env::var_os("CUBEREL_DEEP_TRACE_FILE") {
        Some(path) => PathBuf::from(path),
        None => return,
    };
    let (lock, _) = global();
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    if ENABLED.load(Ordering::Acquire) || slot.as_ref().is_some_and(|j| !j.closing) {
        panic!("correlated observation journal already active; diagnostics invalid");
    }
    let mut last_id = last_query_id().lock().unwrap_or_else(|e| e.into_inner());
    if last_id.is_some_and(|last| query_id <= last) {
        panic!(
            "correlated observation query_id must increase monotonically and never be reused; diagnostics invalid"
        );
    }
    *last_id = Some(query_id);
    let generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
    *slot = Some(Journal {
        query_id,
        generation,
        origin,
        host_clock: host_clock(origin),
        path,
        closing: false,
        dropped: 0,
        events: Vec::new(),
        commands: Vec::new(),
    });
    ACTIVE_GENERATION.store(generation, Ordering::Release);
    ACTIVE_QUERY_ID.store(query_id, Ordering::Release);
    ENABLED.store(true, Ordering::Release);
}

/// Capture the current owned context and the innermost local scope, if any.
pub fn capture() -> Option<Link> {
    if !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let context = TLS_STATE.with(|state| state.borrow().context)?;
    let generation = TLS_STATE.with(|state| state.borrow().generation)?;
    if context.query_id != ACTIVE_QUERY_ID.load(Ordering::Acquire)
        || generation != ACTIVE_GENERATION.load(Ordering::Acquire)
    {
        return None;
    }
    let event_id = current_local_event_id(generation);
    Some(Link { context, event_id })
}

fn current_local_event_id(generation: u64) -> Option<usize> {
    TLS_STACK.with(|stack| {
        stack
            .borrow()
            .iter()
            .rev()
            .find(|(stack_generation, _)| *stack_generation == generation)
            .map(|(_, id)| *id)
    })
}

/// Temporarily install an explicitly passed causal context on this thread.
/// A link's event id remains causal metadata; it is never used as a time parent.
pub fn enter(link: Option<Link>) -> Entered {
    let previous_stack = TLS_STACK.with(|stack| std::mem::take(&mut *stack.borrow_mut()));
    let previous = TLS_STATE.with(|state| {
        let mut state = state.borrow_mut();
        let previous = *state;
        *state = match link {
            Some(link) => TlsState {
                context: Some(link.context),
                related_event_id: link.event_id,
                generation: if ENABLED.load(Ordering::Acquire)
                    && link.context.query_id == ACTIVE_QUERY_ID.load(Ordering::Acquire)
                {
                    Some(ACTIVE_GENERATION.load(Ordering::Acquire))
                } else {
                    None
                },
            },
            None => TlsState {
                context: None,
                related_event_id: None,
                generation: None,
            },
        };
        previous
    });
    Entered {
        previous,
        previous_stack,
        _not_send: PhantomData,
    }
}

pub struct Entered {
    previous: TlsState,
    previous_stack: Vec<(u64, usize)>,
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        TLS_STATE.with(|state| *state.borrow_mut() = self.previous);
        TLS_STACK.with(|stack| *stack.borrow_mut() = std::mem::take(&mut self.previous_stack));
    }
}

/// Begin a synchronous local interval. Events without an explicitly owned
/// context are omitted, avoiding ownerless spans in the diagnostic stream.
pub fn scope(name: &'static str, bytes: u64) -> Option<Scope> {
    if !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let state = TLS_STATE.with(|state| *state.borrow());
    let context = state.context?;
    let state_generation = state.generation?;
    let mut stack = TLS_STACK.with(|stack| stack.borrow().clone());
    let (lock, _) = global();
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let journal = slot.as_mut()?;
    if journal.closing
        || journal.query_id != context.query_id
        || journal.generation != state_generation
    {
        return None;
    }
    if journal.events.len() >= EVENT_LIMIT {
        journal.dropped = journal.dropped.saturating_add(1);
        return None;
    }
    let id = journal.events.len();
    let generation = journal.generation;
    let parent_id = stack
        .iter()
        .rev()
        .find(|(g, _)| *g == generation)
        .map(|(_, id)| *id);
    let start_ns = elapsed_ns(journal.origin);
    journal.events.push(Event {
        id,
        parent_id,
        related_event_id: state.related_event_id,
        name,
        detail: None,
        kind: "scope",
        start_ns,
        end_ns: None,
        thread: current_thread(),
        end_thread: None,
        bytes,
        context,
    });
    TLS_STACK.with(|s| s.borrow_mut().push((generation, id)));
    stack.clear();
    Some(Scope {
        generation,
        id,
        _not_send: PhantomData,
    })
}

pub struct Scope {
    generation: u64,
    id: usize,
    _not_send: PhantomData<Rc<()>>,
}

impl Scope {
    /// Bounded diagnostic identity, e.g. the actual kernel name and cache key.
    pub fn annotate(&self, detail: &str) {
        let mut slot = global().0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(journal) = slot
            .as_mut()
            .filter(|j| j.generation == self.generation && !j.closing)
        {
            if let Some(event) = journal.events.get_mut(self.id) {
                event.detail = Some(detail.chars().take(1024).collect());
            }
        }
    }
    pub fn id(&self) -> usize {
        self.id
    }
    pub fn link(&self) -> Link {
        let (lock, _) = global();
        let slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        let context = slot
            .as_ref()
            .filter(|j| j.generation == self.generation)
            .and_then(|j| j.events.get(self.id))
            .map(|e| e.context)
            .unwrap_or(Context {
                query_id: ACTIVE_QUERY_ID.load(Ordering::Acquire),
                ..Context::default()
            });
        Link {
            context,
            event_id: Some(self.id),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        TLS_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(pos) = stack
                .iter()
                .rposition(|entry| *entry == (self.generation, self.id))
            {
                stack.remove(pos);
            }
        });
        if !ENABLED.load(Ordering::Relaxed) {
            return;
        }
        let (lock, _) = global();
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(journal) = slot
            .as_mut()
            .filter(|j| j.generation == self.generation && !j.closing)
        {
            if let Some(event) = journal.events.get_mut(self.id) {
                event.end_ns = Some(elapsed_ns(journal.origin));
                event.end_thread = Some(current_thread());
            }
        }
    }
}

/// Begin an asynchronous queue interval. It is Send and may be dropped on a
/// different thread; it deliberately has no time parent.
pub fn queued(name: &'static str, bytes: u64) -> Option<Queue> {
    if !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let state = TLS_STATE.with(|state| *state.borrow());
    let context = state.context?;
    let state_generation = state.generation?;
    let (lock, _) = global();
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let journal = slot.as_mut()?;
    if journal.closing
        || journal.query_id != context.query_id
        || journal.generation != state_generation
    {
        return None;
    }
    if journal.events.len() >= EVENT_LIMIT {
        journal.dropped = journal.dropped.saturating_add(1);
        return None;
    }
    let id = journal.events.len();
    let generation = journal.generation;
    journal.events.push(Event {
        id,
        parent_id: None,
        related_event_id: current_local_event_id(state_generation).or(state.related_event_id),
        name,
        detail: None,
        kind: "queue",
        start_ns: elapsed_ns(journal.origin),
        end_ns: None,
        thread: current_thread(),
        end_thread: None,
        bytes,
        context,
    });
    Some(Queue { generation, id })
}

pub struct Queue {
    generation: u64,
    id: usize,
}
impl Drop for Queue {
    fn drop(&mut self) {
        if !ENABLED.load(Ordering::Relaxed) {
            return;
        }
        let (lock, _) = global();
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(journal) = slot
            .as_mut()
            .filter(|j| j.generation == self.generation && !j.closing)
        {
            if let Some(event) = journal.events.get_mut(self.id) {
                event.end_ns = Some(elapsed_ns(journal.origin));
                event.end_thread = Some(current_thread());
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CommandToken {
    generation: u64,
    id: usize,
}

/// Register one native command and its causal dispatches. Command ids restart
/// at zero for each query generation.
pub fn register_command(ops: usize, dispatches: Vec<Link>) -> Option<CommandToken> {
    if !ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let cause = capture();
    let (lock, _) = global();
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let journal = slot.as_mut()?;
    if journal.closing {
        return None;
    }
    if journal.commands.len() >= COMMAND_LIMIT {
        journal.dropped = journal.dropped.saturating_add(1);
        return None;
    }
    let id = journal.commands.len();
    let generation = journal.generation;
    let registered_ns = elapsed_ns(journal.origin);
    journal.commands.push(Command {
        id,
        ops,
        cause,
        dispatches,
        registered_ns,
        callback_ns: None,
        completed: false,
        gpu_start_ns: None,
        gpu_end_ns: None,
        cpu_schedule_start_ns: None,
        cpu_schedule_end_ns: None,
    });
    Some(CommandToken { generation, id })
}

/// Complete a native command callback. Native timestamps are seconds; they are
/// rounded to nanoseconds only when finite, positive and representable as u64.
pub fn complete_command(token: CommandToken, completed: bool, gs: f64, ge: f64, ks: f64, ke: f64) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let (lock, wake) = global();
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let Some(journal) = slot
        .as_mut()
        .filter(|j| j.generation == token.generation && !j.closing)
    else {
        return;
    };
    let Some(command) = journal.commands.get_mut(token.id) else {
        journal.dropped = journal.dropped.saturating_add(1);
        return;
    };
    if command.callback_ns.is_some() {
        journal.dropped = journal.dropped.saturating_add(1);
        return;
    }
    command.callback_ns = Some(elapsed_ns(journal.origin));
    command.completed = completed;
    command.gpu_start_ns = native_ns(gs);
    command.gpu_end_ns = native_ns(ge);
    command.cpu_schedule_start_ns = native_ns(ks);
    command.cpu_schedule_end_ns = native_ns(ke);
    wake.notify_all();
}

/// Drain already-installed completion callbacks for at most ten seconds and
/// append one JSONL record. This function does not call any device API.
pub fn finish(sample: usize) {
    if !ENABLED.load(Ordering::Acquire) {
        return;
    }
    let (lock, wake) = global();
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let Some(generation) = slot.as_ref().map(|j| j.generation) else {
        ENABLED.store(false, Ordering::Release);
        return;
    };
    let drain_start = Instant::now();
    let deadline = drain_start + FINISH_DRAIN_LIMIT;
    loop {
        let pending = slot
            .as_ref()
            .is_some_and(|j| j.commands.iter().any(|c| c.callback_ns.is_none()));
        if !pending || Instant::now() >= deadline {
            break;
        }
        let now = Instant::now();
        let timeout = deadline.saturating_duration_since(now);
        let (next, result) = wake
            .wait_timeout(slot, timeout)
            .unwrap_or_else(|e| e.into_inner());
        slot = next;
        if !slot.as_ref().is_some_and(|j| j.generation == generation) {
            break;
        }
        if result.timed_out() {
            break;
        }
    }
    let Some(mut journal) = slot.take() else {
        ENABLED.store(false, Ordering::Release);
        return;
    };
    journal.closing = true;
    ENABLED.store(false, Ordering::Release);
    let callback_drain_ns = drain_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let record = serialize(&journal, sample, callback_drain_ns);
    drop(slot);
    match OpenOptions::new()
        .create(true)
        .append(true)
        .open(&journal.path)
    {
        Ok(mut file) => {
            if let Err(err) = writeln!(file, "{record}") {
                eprintln!("correlated observation write failed: {err}");
            }
        }
        Err(err) => eprintln!("correlated observation open failed: {err}"),
    }
}

fn serialize(j: &Journal, sample: usize, callback_drain_ns: u64) -> String {
    let active = j.events.iter().filter(|e| e.end_ns.is_none()).count();
    let pending = j
        .commands
        .iter()
        .filter(|c| c.callback_ns.is_none())
        .count();
    let mut out = String::new();
    out.push_str("{\"version\":1,\"query_id\":");
    push_num(&mut out, j.query_id as u128);
    out.push_str(",\"sample\":");
    push_num(&mut out, sample as u128);
    out.push_str(",\"clock\":\"query_host_ns\",\"dropped\":");
    push_num(&mut out, j.dropped as u128);
    out.push_str(",\"active\":");
    push_num(&mut out, active as u128);
    out.push_str(",\"pending\":");
    push_num(&mut out, pending as u128);
    out.push_str(",\"callback_drain_ns\":");
    push_num(&mut out, callback_drain_ns as u128);
    out.push_str(",\"host_clock\":");
    match j.host_clock {
        Some(clock) => {
            out.push_str("{\"source\":\"CLOCK_UPTIME_RAW\",\"origin_ns\":");
            push_num(&mut out, clock.origin_ns as u128);
            out.push_str(",\"uncertainty_ns\":");
            push_num(&mut out, clock.uncertainty_ns as u128);
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"events\":[");
    for (index, e) in j.events.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_num(&mut out, e.id as u128);
        out.push_str(",\"parent_id\":");
        push_opt_usize(&mut out, e.parent_id);
        out.push_str(",\"related_event_id\":");
        push_opt_usize(&mut out, e.related_event_id);
        out.push_str(",\"name\":");
        push_string(&mut out, e.name);
        out.push_str(",\"detail\":");
        push_opt_string(&mut out, e.detail.as_deref());
        out.push_str(",\"kind\":");
        push_string(&mut out, e.kind);
        out.push_str(",\"start_ns\":");
        push_num(&mut out, e.start_ns as u128);
        out.push_str(",\"end_ns\":");
        push_opt_u64(&mut out, e.end_ns);
        out.push_str(",\"thread\":");
        push_string(&mut out, &e.thread);
        out.push_str(",\"end_thread\":");
        push_opt_string(&mut out, e.end_thread.as_deref());
        out.push_str(",\"bytes\":");
        push_num(&mut out, e.bytes as u128);
        out.push_str(",\"query_id\":");
        push_num(&mut out, e.context.query_id as u128);
        out.push_str(",\"request_id\":");
        push_opt_usize(&mut out, e.context.request_id);
        out.push_str(",\"host_span_id\":");
        push_opt_usize(&mut out, e.context.host_span_id);
        out.push_str(",\"partition\":");
        push_opt_usize(&mut out, e.context.partition);
        out.push('}');
    }
    out.push_str("],\"commands\":[");
    for (index, c) in j.commands.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_num(&mut out, c.id as u128);
        out.push_str(",\"ops\":");
        push_num(&mut out, c.ops as u128);
        out.push_str(",\"cause\":");
        push_link(&mut out, c.cause);
        out.push_str(",\"dispatches\":[");
        for (di, link) in c.dispatches.iter().enumerate() {
            if di > 0 {
                out.push(',');
            }
            push_link(&mut out, Some(*link));
        }
        out.push_str("],\"registered_ns\":");
        push_num(&mut out, c.registered_ns as u128);
        out.push_str(",\"callback_ns\":");
        push_opt_u64(&mut out, c.callback_ns);
        out.push_str(",\"completed\":");
        out.push_str(if c.completed { "true" } else { "false" });
        out.push_str(",\"gpu_start_ns\":");
        push_opt_u64(&mut out, c.gpu_start_ns);
        out.push_str(",\"gpu_end_ns\":");
        push_opt_u64(&mut out, c.gpu_end_ns);
        out.push_str(",\"cpu_schedule_start_ns\":");
        push_opt_u64(&mut out, c.cpu_schedule_start_ns);
        out.push_str(",\"cpu_schedule_end_ns\":");
        push_opt_u64(&mut out, c.cpu_schedule_end_ns);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn push_num(out: &mut String, n: u128) {
    out.push_str(&n.to_string());
}
fn push_opt_u64(out: &mut String, value: Option<u64>) {
    match value {
        Some(n) => push_num(out, n as u128),
        None => out.push_str("null"),
    }
}
fn push_opt_usize(out: &mut String, value: Option<usize>) {
    match value {
        Some(n) => push_num(out, n as u128),
        None => out.push_str("null"),
    }
}
fn push_opt_string(out: &mut String, value: Option<&str>) {
    match value {
        Some(s) => push_string(out, s),
        None => out.push_str("null"),
    }
}
fn push_link(out: &mut String, value: Option<Link>) {
    let Some(link) = value else {
        out.push_str("null");
        return;
    };
    out.push_str("{\"context\":{\"query_id\":");
    push_num(out, link.context.query_id as u128);
    out.push_str(",\"request_id\":");
    push_opt_usize(out, link.context.request_id);
    out.push_str(",\"host_span_id\":");
    push_opt_usize(out, link.context.host_span_id);
    out.push_str(",\"partition\":");
    push_opt_usize(out, link.context.partition);
    out.push_str("},\"event_id\":");
    push_opt_usize(out, link.event_id);
    out.push('}');
}
fn push_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c <= '\u{1f}' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "correlated-journal-{}-{}.jsonl",
            std::process::id(),
            NEXT_GENERATION.load(Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        // Tests run single-threaded; this binary owns the variable for its duration.
        unsafe { std::env::set_var("CUBEREL_DEEP_TRACE_FILE", &path) };
        path
    }
    fn owner(query_id: u64, request_id: usize) -> Entered {
        enter(Some(Link {
            context: Context {
                query_id,
                request_id: Some(request_id),
                host_span_id: Some(7),
                partition: Some(2),
            },
            event_id: None,
        }))
    }
    fn read(path: &PathBuf) -> String {
        std::fs::read_to_string(path).unwrap()
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn uptime_host_clock_maps_query_origin_onto_native_clock() {
        let origin = Instant::now();
        let native_origin = uptime_raw_ns();
        std::thread::sleep(Duration::from_millis(2));
        let clock = host_clock(origin).unwrap();
        // The query origin was sampled between these native readings.
        assert!(clock.uncertainty_ns < 1_000_000, "{clock:?}");
        assert!(clock.uncertainty_ns >= native_tick_ns().unwrap(), "{clock:?}");
        let error = clock.origin_ns.abs_diff(native_origin);
        assert!(error < 200_000, "origin error {error} ns, {clock:?}");
        let path = setup();
        begin(110, origin);
        finish(0);
        let json = read(&path);
        assert!(json.contains("\"host_clock\":{\"source\":\"CLOCK_UPTIME_RAW\",\"origin_ns\":"), "{json}");
    }

    #[test]
    fn disabled_and_same_clock_nested_and_escaped_name() {
        // Tests run single-threaded; this binary owns the variable for its duration.
        unsafe { std::env::remove_var("CUBEREL_DEEP_TRACE_FILE") };
        assert!(scope("ignored", 1).is_none());
        let path = setup();
        let origin = Instant::now();
        begin(103, origin);
        let _owner = owner(103, 3);
        let outer = scope("outer\\\"\n", 10).unwrap();
        let outer_link = outer.link();
        let inner = scope("inner", 20).unwrap();
        assert_eq!(capture().unwrap().event_id, Some(inner.id()));
        drop(inner);
        drop(outer);
        finish(0);
        let json = read(&path);
        assert!(json.contains("\\\\\\\"\\n"));
        assert!(json.contains("\"parent_id\":0"));
        assert!(json.contains("\"query_id\":103"));
        assert_eq!(outer_link.event_id, Some(0));
    }

    #[test]
    fn enter_link_is_causal_not_parent_and_queue_crosses_threads() {
        let path = setup();
        begin(104, Instant::now());
        let _owner = owner(104, 1);
        let first = scope("source", 0).unwrap();
        let link = first.link();
        let queue = queued("queued", 5).unwrap();
        let join = thread::spawn(move || {
            let _entered = enter(Some(link));
            let local = scope("worker", 9).unwrap();
            drop(local);
            drop(queue);
        });
        join.join().unwrap();
        drop(first);
        finish(0);
        let json = read(&path);
        assert!(json.contains("\"kind\":\"queue\""));
        assert!(json.contains("\"related_event_id\":0,\"name\":\"queued\""));
        assert!(json.contains("\"name\":\"worker\",\"detail\":null,\"kind\":\"scope\",\"start_ns\""));
        assert!(json.contains("\"parent_id\":null"));
    }

    #[test]
    fn contexts_isolate_queries_and_unwind_restores_tls() {
        let path = setup();
        begin(102, Instant::now());
        let before = TLS_STATE.with(|s| *s.borrow());
        let result = std::panic::catch_unwind(|| {
            let _entered = owner(102, 4);
            let _span = scope("panic", 0).unwrap();
            panic!("expected");
        });
        assert!(result.is_err());
        assert_eq!(TLS_STATE.with(|s| *s.borrow()).context, before.context);
        {
            let _wrong = owner(32, 5);
            assert!(scope("wrong", 0).is_none());
        }
        {
            let _one = owner(102, 4);
            let _a = scope("request-a", 0).unwrap();
        }
        {
            let _two = owner(102, 5);
            let _b = scope("request-b", 0).unwrap();
        }
        {
            let _unfinished_owner = owner(102, 6);
            let unfinished = scope("unfinished", 0).unwrap();
            std::mem::forget(unfinished);
        }
        finish(1);
        let json = read(&path);
        assert!(json.contains("\"request_id\":4"));
        assert!(json.contains("\"request_id\":5"));
        assert!(json.contains("\"active\":1"));
        assert!(json.contains("\"end_ns\":null"));
    }

    #[test]
    fn native_callbacks_completion_missing_timestamps_duplicate_and_generations() {
        let path = setup();
        begin(106, Instant::now());
        let token = register_command(8, Vec::new()).unwrap();
        complete_command(token, true, 1000.000001, f64::NAN, 0.0, f64::INFINITY);
        complete_command(token, true, 2.0, 3.0, 4.0, 5.0);
        finish(0);
        let old = read(&path);
        assert!(old.contains("\"gpu_start_ns\":1000000001000"));
        assert!(old.contains("\"gpu_end_ns\":null"));
        assert!(old.contains("\"dropped\":1"));
        begin(107, Instant::now());
        let token2 = register_command(1, Vec::new()).unwrap();
        complete_command(
            token,
            true,
            1000.000004,
            1000.000001,
            1000.000004,
            1000.000001,
        ); // late generation is ignored
        complete_command(
            token2,
            true,
            1000.000001,
            1000.000004,
            1000.000001,
            1000.000004,
        );
        finish(0);
        assert_eq!(read(&path).lines().count(), 2);
        assert!(read(&path).contains("\"query_id\":107"));
        assert!(read(&path).contains("\"gpu_start_ns\":1000000001000"));
        assert!(read(&path).contains("\"gpu_end_ns\":1000000004000"));
        assert!(read(&path).contains("\"cpu_schedule_start_ns\":1000000001000"));
        assert!(token2.id == 0);
    }

    #[test]
    fn query_ids_cannot_be_reused_and_stale_thread_context_is_rejected() {
        let path = setup();
        begin(108, Instant::now());
        let stale = owner(108, 9);
        finish(0);
        std::mem::forget(stale);
        let repeated = std::panic::catch_unwind(|| begin(108, Instant::now()));
        assert!(repeated.is_err());
        begin(109, Instant::now());
        assert!(capture().is_none());
        assert!(scope("stale", 0).is_none());
        finish(1);
        assert_eq!(read(&path).lines().count(), 2);
    }

    #[test]
    fn event_limit_counts_drops_without_dangling_links() {
        let path = setup();
        begin(105, Instant::now());
        let _owner = owner(105, 1);
        let mut ids = Vec::new();
        for _ in 0..EVENT_LIMIT + 1 {
            if let Some(s) = scope("many", 0) {
                ids.push(s.id());
                drop(s);
            }
        }
        finish(0);
        let json = read(&path);
        assert!(json.contains("\"dropped\":1"));
        assert_eq!(ids.len(), EVENT_LIMIT);
        assert_eq!(ids.last().copied(), Some(EVENT_LIMIT - 1));
    }

    #[test]
    fn command_limit_counts_drops() {
        let path = setup();
        begin(101, Instant::now());
        for _ in 0..COMMAND_LIMIT {
            let token = register_command(1, Vec::new()).unwrap();
            complete_command(token, true, 1.0, 1.0, 1.0, 1.0);
        }
        assert!(register_command(1, Vec::new()).is_none());
        finish(7);
        let json = read(&path);
        assert!(json.contains("\"sample\":7"));
        assert!(json.contains("\"dropped\":1"));
        assert_eq!(json.matches("\"ops\":1").count(), COMMAND_LIMIT);
    }
}
