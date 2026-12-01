//! Native command-buffer metadata from the runtime's existing completion handler.
//! Dedicated sequential harness only. No Metal submission or wait is added.
use cubecl_common::diagnostic_trace::{is_enabled, timestamp_ns};
use std::{
    fs::OpenOptions,
    io::Write,
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};
#[cfg(not(test))]
const LIMIT: usize = 16_384;
#[cfg(test)]
const LIMIT: usize = 4;
#[derive(Clone, Copy)]
pub struct Token {
    generation: u64,
    id: usize,
}
struct Buffer {
    ops: usize,
    registered_ns: u64,
    result: Option<Completion>,
}
struct Completion {
    callback_ns: u64,
    completed: bool,
    gpu_start_ns: Option<u64>,
    gpu_end_ns: Option<u64>,
    kernel_start_ns: Option<u64>,
    kernel_end_ns: Option<u64>,
}
struct Journal {
    generation: u64,
    pending: usize,
    dropped: usize,
    buffers: Vec<Buffer>,
}
static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    generation: 0,
    pending: 0,
    dropped: 0,
    buffers: Vec::new(),
});
static DONE: Condvar = Condvar::new();
fn ticks(seconds: f64) -> Option<u64> {
    let value = seconds * 1e9;
    (seconds.is_finite() && seconds > 0.0 && value < u64::MAX as f64).then(|| value.round() as u64)
}
fn nullable(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |v| v.to_string())
}
/// Called outside query timers, immediately after the host collector begins.
pub fn begin() {
    if !is_enabled() {
        return;
    }
    let mut j = JOURNAL.lock().expect("native trace lock");
    assert_eq!(j.pending, 0, "unfinished prior native callbacks");
    j.buffers.clear();
    let capacity = j.buffers.capacity();
    if capacity < LIMIT {
        j.buffers.reserve(LIMIT - capacity);
    }
    j.generation += 1;
    j.dropped = 0;
}
/// Called when the existing completion handler is installed, before commit.
pub fn register(ops: usize) -> Option<Token> {
    if !is_enabled() {
        return None;
    }
    let mut j = JOURNAL.lock().expect("native trace lock");
    if j.buffers.len() == LIMIT {
        j.dropped += 1;
        return None;
    }
    let token = Token {
        generation: j.generation,
        id: j.buffers.len(),
    };
    j.buffers.push(Buffer {
        ops,
        registered_ns: timestamp_ns(),
        result: None,
    });
    j.pending += 1;
    Some(token)
}
/// Only scalars cross threads. The existing handler reads its command buffer;
/// no retained Objective-C object, added callback or new unsafe Send is needed.
pub fn complete(
    token: Token,
    completed: bool,
    gpu_start: f64,
    gpu_end: f64,
    kernel_start: f64,
    kernel_end: f64,
) {
    let result = Completion {
        callback_ns: timestamp_ns(),
        completed,
        gpu_start_ns: ticks(gpu_start),
        gpu_end_ns: ticks(gpu_end),
        kernel_start_ns: ticks(kernel_start),
        kernel_end_ns: ticks(kernel_end),
    };
    let mut j = JOURNAL.lock().expect("native trace lock");
    if token.generation != j.generation
        || token.id >= j.buffers.len()
        || j.buffers[token.id].result.is_some()
    {
        j.dropped += 1;
        return;
    }
    j.buffers[token.id].result = Some(result);
    j.pending -= 1;
    DONE.notify_all();
}
/// Outside query timers: await only journal delivery from already installed
/// handlers (maximum ten seconds), then serialize. No Metal/runtime API is
/// called. This inter-query drain can perturb the next sample and is reported.
pub fn finish(sample: usize) {
    if !is_enabled() {
        return;
    }
    let started = Instant::now();
    let deadline = started + Duration::from_secs(10);
    let mut j = JOURNAL.lock().expect("native trace lock");
    while j.pending != 0 {
        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        let (next, timeout) = DONE.wait_timeout(j, left).expect("native trace wait");
        j = next;
        if timeout.timed_out() {
            break;
        }
    }
    let drain_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let mut line = format!(
        "{{\"sample\":{sample},\"dropped\":{},\"pending\":{},\"drain_ns\":{drain_ns},\"buffers\":[",
        j.dropped, j.pending
    );
    for (id, buffer) in j.buffers.iter().enumerate() {
        if id != 0 {
            line.push(',');
        }
        // Missing completion is explicit and will be rejected by the validator.
        let (callback, completed, gs, ge, ks, ke) = match &buffer.result {
            Some(r) => (
                r.callback_ns,
                r.completed,
                r.gpu_start_ns,
                r.gpu_end_ns,
                r.kernel_start_ns,
                r.kernel_end_ns,
            ),
            None => (0, false, None, None, None, None),
        };
        line.push_str(&format!("{{\"id\":{},\"ops\":{},\"registered_ns\":{},\"callback_ns\":{callback},\"completed\":{completed},\"gpu_start_ns\":{},\"gpu_end_ns\":{},\"kernel_start_ns\":{},\"kernel_end_ns\":{}}}",id+1,buffer.ops,buffer.registered_ns,nullable(gs),nullable(ge),nullable(ks),nullable(ke)));
    }
    line.push_str("]}\n");
    let host_path = std::env::var_os("CUBEREL_RUNTIME_TRACE_FILE").expect("trace path");
    let path = std::path::PathBuf::from(host_path).with_extension("native.jsonl");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("native trace file");
    file.write_all(line.as_bytes()).expect("native trace write");
}
