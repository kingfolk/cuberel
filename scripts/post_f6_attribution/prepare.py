#!/usr/bin/env python3
"""Frozen R0 diagnostics in isolated sources; no product/cache mutation."""
import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path

BASE = "1b50bb1f188af8c571b4914e9f0c03b09fb82b7c"
PIN = "5037c0639ce3b1205392bdbe43dcf25e2ea09e29"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def prepare(repo, runtime_repo, out, harness_revision=BASE):
    scripts = repo / "scripts"
    legacy = module("r0_legacy_prepare", scripts / "runtime_attribution/prepare.py")
    complete = module("r0_completion_prepare", scripts / "completion_attribution/prepare.py")
    pinned_replace = legacy.replace
    git_source = f'git = "https://github.com/kingfolk/cubecl.git", rev = "{PIN}"'

    def cargo_replace(root, path, old, new):
        # A candidate may depend on other crates of the same pinned revision
        # (e.g. cubecl-common). Point each one at its local crate, then let the
        # frozen helper replace the single remaining `cubecl` source.
        if path == "Cargo.toml" and old == git_source:
            lines = (root / path).read_text().splitlines(keepends=True)
            for index, line in enumerate(lines):
                crate = line.split(" = {", 1)[0]
                if git_source in line and crate != "cubecl":
                    local = json.dumps(str(out / "cubecl" / "crates" / crate))
                    lines[index] = line.replace(git_source, f"path = {local}")
            (root / path).write_text("".join(lines))
        pinned_replace(root, path, old, new)

    legacy.replace = cargo_replace
    legacy.prepare(repo, runtime_repo, out, harness_revision=harness_revision)
    runtime, harness = out / "cubecl", out / "cuberel"
    # Preserve every registry version/checksum; only the 21 pinned CubeCL
    # packages become local path packages. Never regenerate the whole lockfile.
    lock = (harness / "Cargo.lock").read_text()
    source_line = f'source = "git+https://github.com/kingfolk/cubecl.git?rev={PIN}#{PIN}"\n'
    assert lock.count(source_line) == 21
    (harness / "Cargo.lock").write_text(lock.replace(source_line, ""))
    replace = legacy.replace
    client = "crates/cubecl-runtime/src/client.rs"
    text = (runtime / client).read_text()
    start, end = text.index("    fn do_create(\n"), text.index("    /// Returns a resource handle", text.index("    fn do_create(\n"))
    old = text[start:end]
    new = old.replace("        let (handle_base, layouts) =", '        let layout_trace = cubecl_common::diagnostic_trace::span("client_owned_layout", 0);\n        let (handle_base, layouts) =', 1)
    new = new.replace("        let descriptors = descriptors", "        drop(layout_trace);\n        let descriptors = descriptors", 1)
    new = new.replace("        self.device.submit(move |server| {", '        let enqueue = cubecl_common::diagnostic_trace::span("client_owned_enqueue", 0);\n        let queue = cubecl_common::diagnostic_trace::span("client_owned_queue", 0);\n        self.device.submit(move |server| {\n            drop(queue);\n            let _task = cubecl_common::diagnostic_trace::span("server_owned_task", 0);', 1)
    new = new.replace("        layouts\n", "        drop(enqueue);\n        layouts\n", 1)
    replace(runtime, client, old, new)

    # Optional detail closures run only with the host journal enabled. ASCII-only
    # generated metadata uses Rust Debug escaping, which is JSON-compatible here.
    collector = "crates/cubecl-common/src/diagnostic_trace.rs"
    p = runtime / collector
    text = p.read_text()
    text = text.replace("    fs::OpenOptions,", "    fs::OpenOptions,\n    string::String,")
    assert text.count("    thread: ThreadId,\n") == 2
    text = text.replace("    thread: ThreadId,\n", "    thread: ThreadId,\n    detail: Option<String>,\n")
    text = text.replace("        thread: std::thread::current().id(),", "        thread: std::thread::current().id(),\n        detail: None,")
    text = text.replace("            thread: self.thread,", "            thread: self.thread,\n            detail: self.detail.take(),")
    text = text.replace("impl Drop for Span {", '''pub fn span_detail(name: &'static str, bytes: u64, detail: impl FnOnce() -> String) -> Option<Span> {
    let mut value = span(name, bytes)?;
    let detail = detail();
    assert!(detail.is_ascii(), "diagnostic metadata must be ASCII");
    value.detail = Some(detail);
    Some(value)
}
impl Drop for Span {''')
    old_format = r'\"thread\":\"{:?}\"}}'
    new_format = r'\"thread\":\"{:?}\",\"detail\":{}}}'
    assert text.count(old_format) == 1
    text = text.replace(old_format, new_format)
    text = text.replace("            e.thread\n", '            e.thread,\n            e.detail.as_ref().map_or_else(|| String::from("null"), |d| std::format!("{d:?}"))\n')
    p.write_text(text)
    stream = "crates/cubecl-metal/src/compute/stream.rs"
    replace(runtime, stream, 'let _event = cubecl_common::diagnostic_trace::span("metal_event_wait", 0);', 'let _event = cubecl_common::diagnostic_trace::span_detail("metal_event_wait", 0, || format!("event_target={} event_object={:p}", self.value, &*self.shared_event));')
    replace(runtime, stream, 'let _flush = cubecl_common::diagnostic_trace::span("metal_flush", 0);', 'let _flush = cubecl_common::diagnostic_trace::span_detail("metal_flush", 0, || format!("event_target={} event_object={:p} ops={} active={}", stream.event_counter + 1, &*stream.shared_event, stream.batch_ops, stream.active_encoder.is_some()));')

    # Reuse the existing native scalar journal and completion handler hook.
    native = "crates/cubecl-metal/src/diagnostic_timing.rs"
    (runtime / native).write_bytes((scripts / "completion_attribution/native_collector.rs").read_bytes())
    replace(runtime, "crates/cubecl-metal/src/lib.rs", "pub mod compute;", "pub mod diagnostic_timing;\npub mod compute;")
    text = (runtime / stream).read_text()
    start, end = text.index("fn install_completion_handler("), text.index("/// Metal stream with")
    old = text[start:end]
    new = old.replace("    fault: Arc<Mutex<Option<String>>>,\n) {", "    fault: Arc<Mutex<Option<String>>>,\n    ops: usize,\n) {\n    let timing = crate::diagnostic_timing::register(ops);", 1)
    needle = "            }\n        },"
    assert new.count(needle) == 1
    new = new.replace(needle, '''            }
            if let Some(token) = timing {
                crate::diagnostic_timing::complete(token,
                    cmd_buf.status() == MTLCommandBufferStatus::Completed,
                    cmd_buf.GPUStartTime(), cmd_buf.GPUEndTime(),
                    cmd_buf.kernelStartTime(), cmd_buf.kernelEndTime());
            }
        },''', 1)
    replace(runtime, stream, old, new)
    for owner, signal, ops in [("self", "None", "self.batch_ops"), ("stream", "None", "stream.batch_ops"), ("stream", "signal", "stream.batch_ops")]:
        old = f"                {signal},\n                {owner}.fault.clone(),\n            );"
        replace(runtime, stream, old, f"                {signal},\n                {owner}.fault.clone(),\n                {ops},\n            );")
    replace(runtime, stream, "install_completion_handler(&signal_buffer, Vec::new(), signal, stream.fault.clone());", "install_completion_handler(&signal_buffer, Vec::new(), signal, stream.fault.clone(), 0);")

    # Existing methods are wrapped; expressions, allocation, error order and
    # original read/write/sync/launch calls are retained verbatim.
    hooks = [
        ("src/resident.rs", "    pub(crate) fn describe(executor: &Executor, batch: &Batch<'_>) -> Result<Self, ExecutionError> {", '        let _r0 = cubecl::diagnostic_trace::span("input_describe", batch.row_count() as u64);'),
        ("src/input_bytes.rs", "pub(crate) fn copy(bytes: &[u8]) -> Bytes {", '    let _r0 = cubecl::diagnostic_trace::span("value_owned_copy", bytes.len() as u64);'),
        ("src/validity.rs", "    pub(crate) fn input_bytes_batch(&self, batch: &Batch<'_>) -> Result<u64, ExecutionError> {", '        let _r0 = cubecl::diagnostic_trace::span("input_bytes_estimate", batch.row_count() as u64);'),
        ("src/validity.rs", "    pub(crate) fn has_null(self) -> bool {\n        match self {", '        let _r0 = cubecl::diagnostic_trace::span("has_null", 0);'),
        ("src/validity.rs", "    pub(crate) fn encode(self, rows: usize, kind: InputValidity) -> Option<Bytes> {", '        let _r0 = cubecl::diagnostic_trace::span("validity_encode", rows as u64);'),
    ]
    for path, needle, hook in hooks:
        if needle.endswith("        match self {"):
            replace(harness, path, needle, needle.replace("        match self {", hook + "\n        match self {"))
        else:
            replace(harness, path, needle, needle + "\n" + hook)
    replace(harness, "src/validity.rs", "            let n = (self.rows - i).min(32);\n            let all", '            let n = (self.rows - i).min(32);\n            let _r0 = cubecl::diagnostic_trace::span("has_null_word", n as u64);\n            let all')

    pipeline = "src/pipeline.rs"
    for signature, name in [("    pub fn estimate_pipeline_host(", "pipeline_estimate_host"), ("    pub fn execute_pipeline_host(", "pipeline_execute_host"), ("    fn prepare_pipeline(", "pipeline_prepare")]:
        text = (harness / pipeline).read_text()
        start = text.index(signature)
        opening = text.index(" {\n", start)
        text = text[:opening + 3] + f'        let _r0 = cubecl::diagnostic_trace::span("{name}", 0);\n' + text[opening + 3:]
        (harness / pipeline).write_text(text)
    window = "src/datafusion/global/window.rs"
    replace(harness, window, '        let _prepare_trace = crate::trace::scope!("窗口批次准备");', '        let _r0 = cubecl::diagnostic_trace::span("window_submit", batch.num_rows() as u64);\n        let _prepare_trace = crate::trace::scope!("窗口批次准备");')
    replace(harness, window, '        let _execute_trace = crate::trace::scope!("有界聚合窗口");', '        let _r0 = cubecl::diagnostic_trace::span_detail("window_run", requests.len() as u64, || format!("first_batch={ordinal}"));\n        let _execute_trace = crate::trace::scope!("有界聚合窗口");')

    example = "examples/sql_acceptance.rs"
    replace(harness, example, "        cubecl::diagnostic_trace::begin();", "        cubecl::diagnostic_trace::begin();\n        cubecl::metal::diagnostic_timing::begin();")
    replace(harness, example, "        cubecl::diagnostic_trace::finish(sample);", "        cubecl::metal::diagnostic_timing::finish(sample);\n        cubecl::diagnostic_trace::finish(sample);")
    replace(harness, example, "            let builder = SessionStateBuilder", '            let r0_prepare = cubecl::diagnostic_trace::span("sql_prepare", 0);\n            let builder = SessionStateBuilder')
    replace(harness, example, "            let p = ms(start);", "            let p = ms(start);\n            drop(r0_prepare);")
    replace(harness, example, "            let out = collect(plan.clone(), ctx.task_ctx()).await?;", '            let r0_execute = cubecl::diagnostic_trace::span("sql_execute", 0);\n            let out = collect(plan.clone(), ctx.task_ctx()).await?;')
    replace(harness, example, "            let x = ms(start);", "            let x = ms(start);\n            drop(r0_execute);")
    rp = complete.patch(runtime_repo, PIN, runtime)
    hp = complete.patch(repo, harness_revision, harness)
    (out / "runtime.patch").write_text(rp)
    (out / "harness.patch").write_text(hp)
    identity = {"runtime_revision": PIN, "harness_revision": harness_revision,
                "prepare_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "legacy_prepare_sha256": hashlib.sha256(Path(legacy.__file__).read_bytes()).hexdigest(),
                "native_collector_sha256": hashlib.sha256((scripts / "completion_attribution/native_collector.rs").read_bytes()).hexdigest(),
                "runtime_patch_sha256": hashlib.sha256(rp.encode()).hexdigest(),
                "harness_patch_sha256": hashlib.sha256(hp.encode()).hexdigest(),
                "runtime_source_sha256": legacy.source_digest(runtime),
                "harness_source_sha256": legacy.source_digest(harness),
                "diagnostic_lock_sha256": hashlib.sha256((harness / "Cargo.lock").read_bytes()).hexdigest()}
    (out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--harness-revision", default=BASE)
    args = parser.parse_args()
    prepare(args.repo.resolve(), args.runtime_repo.resolve(), args.out.resolve(), args.harness_revision)
