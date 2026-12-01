extern crate self as cubecl_common;
#[path = "../runtime_attribution/collector.rs"]
pub mod diagnostic_trace;
#[path = "native_collector.rs"]
mod native;
#[test]
fn native_callback_journal_is_bounded_and_resets_without_metal_objects() {
    let host = std::env::temp_dir().join(format!("cuberel-native-{}.jsonl", std::process::id()));
    let path = host.with_extension("native.jsonl");
    assert!(!host.exists() && !path.exists());
    assert!(native::register(11).is_none());
    // SAFETY: dedicated test binary runs with --test-threads=1. Callback threads
    // below use only scalars and never access process environment variables.
    unsafe {
        std::env::set_var("CUBEREL_RUNTIME_TRACE_FILE", &host);
    }
    diagnostic_trace::begin();
    native::begin();
    let first = native::register(11).unwrap();
    let second = native::register(0).unwrap();
    let worker = std::thread::spawn(move || {
        native::complete(second, true, 2.0, 2.0001, 1.8, 1.9);
        native::complete(first, true, 1.0, 1.1, 0.8, 0.9);
    });
    native::finish(0);
    worker.join().unwrap();
    diagnostic_trace::finish(0);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("\"pending\":0") && text.contains("\"dropped\":0"));
    assert!(text.contains("\"id\":1,\"ops\":11") && text.contains("\"id\":2,\"ops\":0"));
    assert!(text.contains("\"gpu_start_ns\":1000000000"));
    diagnostic_trace::begin();
    native::begin();
    for _ in 0..4 {
        let token = native::register(1).unwrap();
        native::complete(token, true, 0.0, f64::NAN, 0.0, 0.0);
    }
    assert!(native::register(1).is_none());
    native::finish(1);
    diagnostic_trace::finish(1);
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.lines().count(), 2);
    let last = text.lines().last().unwrap();
    assert!(last.contains("\"dropped\":1,\"pending\":0"));
    assert!(last.contains("\"gpu_start_ns\":null,\"gpu_end_ns\":null"));
    unsafe {
        std::env::remove_var("CUBEREL_RUNTIME_TRACE_FILE");
    }
    assert!(native::register(1).is_none());
    std::fs::remove_file(host).unwrap();
    std::fs::remove_file(path).unwrap();
}
