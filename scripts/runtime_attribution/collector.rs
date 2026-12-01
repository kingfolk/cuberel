//! Experimental process-wide host trace. Dedicated sequential benchmark use only.
use std::{
    fs::OpenOptions,
    io::Write,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread::ThreadId,
    time::Instant,
    vec::Vec,
};

#[cfg(not(test))]
const LIMIT: usize = 200_000;
#[cfg(test)]
const LIMIT: usize = 8;
static ENABLED: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static DROPPED: AtomicUsize = AtomicUsize::new(0);
static ORIGIN: OnceLock<Instant> = OnceLock::new();
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
struct Event {
    name: &'static str,
    start_ns: u64,
    end_ns: u64,
    bytes: u64,
    thread: ThreadId,
}
/// A host interval; queue intervals intentionally end on another thread.
pub struct Span {
    name: &'static str,
    start_ns: u64,
    bytes: u64,
    generation: u64,
    thread: ThreadId,
}
fn now() -> u64 {
    ORIGIN
        .get()
        .expect("trace origin")
        .elapsed()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}
/// Diagnostic callback collection uses the same host clock, never the GPU clock.
pub fn timestamp_ns() -> u64 {
    now()
}
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}
/// Does not invoke any runtime/Metal API. Disabled hooks read one atomic only.
pub fn span(name: &'static str, bytes: u64) -> Option<Span> {
    if !ENABLED.load(Ordering::Acquire) {
        return None;
    }
    let generation = GENERATION.load(Ordering::Acquire);
    ACTIVE.fetch_add(1, Ordering::AcqRel);
    Some(Span {
        name,
        start_ns: now(),
        bytes,
        generation,
        thread: std::thread::current().id(),
    })
}
impl Drop for Span {
    fn drop(&mut self) {
        let event = Event {
            name: self.name,
            start_ns: self.start_ns,
            end_ns: now(),
            bytes: self.bytes,
            thread: self.thread,
        };
        let mut events = EVENTS.lock().expect("trace lock");
        if self.generation != GENERATION.load(Ordering::Acquire) || events.len() == LIMIT {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        } else {
            events.push(event);
        }
        ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}
/// Start outside query timers. An unset output path keeps all hooks dormant.
pub fn begin() {
    if std::env::var_os("CUBEREL_RUNTIME_TRACE_FILE").is_none() {
        return;
    }
    assert!(
        !ENABLED.load(Ordering::Acquire),
        "overlapping trace samples"
    );
    assert_eq!(ACTIVE.load(Ordering::Acquire), 0, "unfinished prior spans");
    ORIGIN.get_or_init(Instant::now);
    let mut events = EVENTS.lock().expect("trace lock");
    events.clear();
    let capacity = events.capacity();
    if capacity < LIMIT {
        events.reserve(LIMIT - capacity);
    }
    DROPPED.store(0, Ordering::Release);
    GENERATION.fetch_add(1, Ordering::AcqRel);
    ENABLED.store(true, Ordering::Release);
}
/// Stop and serialize after query timers. No device work is submitted or drained.
pub fn finish(sample: usize) {
    if !ENABLED.swap(false, Ordering::AcqRel) {
        return;
    }
    let active = ACTIVE.load(Ordering::Acquire);
    assert_eq!(active, 0, "sample ended with unfinished runtime spans");
    let events = EVENTS.lock().expect("trace lock");
    let path = std::env::var_os("CUBEREL_RUNTIME_TRACE_FILE").expect("trace path");
    let mut line = std::format!(
        "{{\"sample\":{sample},\"active\":{active},\"dropped\":{},\"events\":[",
        DROPPED.load(Ordering::Acquire)
    );
    for (i, e) in events.iter().enumerate() {
        if i != 0 {
            line.push(',');
        }
        line.push_str(&std::format!(
            "{{\"name\":\"{}\",\"start_ns\":{},\"end_ns\":{},\"bytes\":{},\"thread\":\"{:?}\"}}",
            e.name,
            e.start_ns,
            e.end_ns,
            e.bytes,
            e.thread
        ));
    }
    line.push_str("]}\n");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("trace file");
    file.write_all(line.as_bytes()).expect("write trace");
}

#[cfg(test)]
mod tests {
    use super::{ACTIVE, DROPPED, ENABLED, EVENTS, LIMIT, Ordering, begin, finish, span};
    #[test]
    fn isolated_samples_nested_unwind_cross_thread_and_overflow() {
        // One test owns the process-global experimental collector.
        let path = std::env::temp_dir().join(std::format!(
            "cuberel-runtime-collector-{}.jsonl",
            std::process::id()
        ));
        assert!(!path.exists());
        assert!(span("disabled", 0).is_none());
        // SAFETY: this test is the only env reader/writer in its dedicated binary.
        unsafe {
            std::env::set_var("CUBEREL_RUNTIME_TRACE_FILE", &path);
        }
        begin();
        {
            let _outer = span("outer", 16);
            let queue = span("queue", 8);
            std::thread::spawn(move || drop(queue)).join().unwrap();
            let caught = std::panic::catch_unwind(|| {
                let _nested = span("nested", 4);
                panic!("exercise unwinding");
            });
            assert!(caught.is_err());
        }
        assert_eq!(ACTIVE.load(Ordering::Acquire), 0);
        finish(0);
        assert!(!ENABLED.load(Ordering::Acquire));
        assert!(span("disabled", 0).is_none());
        let first = std::fs::read_to_string(&path).unwrap();
        assert!(first.contains("\"sample\":0"));
        assert!(first.contains("\"active\":0,\"dropped\":0"));
        assert_eq!(first.matches("\"name\"").count(), 3);
        begin();
        assert!(EVENTS.lock().unwrap().is_empty());
        for _ in 0..LIMIT + 1 {
            drop(span("bounded", 1));
        }
        assert_eq!(DROPPED.load(Ordering::Acquire), 1);
        finish(1);
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);
        unsafe {
            std::env::remove_var("CUBEREL_RUNTIME_TRACE_FILE");
        }
        std::fs::remove_file(path).unwrap();
    }
}
