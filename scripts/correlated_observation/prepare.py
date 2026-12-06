#!/usr/bin/env python3
"""Build an isolated correlated observer; never edit production deps or Cargo caches."""
import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('legacy', HERE.parent / 'runtime_attribution/prepare.py')
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)
PIN = legacy.PIN


def patch_text(repo, rev, root):
    result = []
    names = subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', rev], text=True).splitlines()
    for name in sorted(set(names) | {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}):
        path = root / name
        if not path.is_file() or not (path.suffix == '.rs' or path.name == 'Cargo.toml'):
            continue
        before = subprocess.check_output(['git', '-C', str(repo), 'show', f'{rev}:{name}']) if name in names else b''
        after = path.read_bytes()
        if before != after:
            result.extend(difflib.unified_diff(before.decode().splitlines(True), after.decode().splitlines(True), fromfile='a/'+name, tofile='b/'+name))
    return ''.join(result)


def instrument_compiler(rt):
    replace = legacy.replace
    loader = 'crates/cubecl-server/src/compiler/loader.rs'
    replace(rt, loader, '            return Ok(loaded.clone());\n        }\n        self.load_missing(kernel, id, logger)', '            let _hit = cubecl_common::diagnostic_trace::scope("kernel_loaded_cache_hit", 0);\n            return Ok(loaded.clone());\n        }\n        let _missing = cubecl_common::diagnostic_trace::scope("kernel_load_missing_or_queued", 0);\n        self.load_missing(kernel, id, logger)')
    replace(rt, loader, '        for_each_at_once(&mut missing, self.parallelism, |job| {\n            job.lower(compiler, logger);', '        let observation = cubecl_common::diagnostic_trace::capture();\n        for_each_at_once(&mut missing, self.parallelism, |job| {\n            let _entered = cubecl_common::diagnostic_trace::enter(observation);\n            job.lower(compiler, logger);')
    artifact = 'crates/cubecl-metal/src/compute/artifact.rs'
    replace(rt, artifact, '        validate_cube_dim(&self.properties, &id.kernel)?;', '        let _lower = cubecl_common::diagnostic_trace::scope("metal_lower_to_msl", 0);\n        validate_cube_dim(&self.properties, &id.kernel)?;')
    replace(rt, artifact, '        let cube_dim = entry.cube_dim.into();', '        let _build = cubecl_common::diagnostic_trace::scope("metal_driver_pipeline_build", 0);\n        let cube_dim = entry.cube_dim.into();')
    replace(rt, artifact, '        let library = self\n', '        let library_scope = cubecl_common::diagnostic_trace::scope("metal_driver_library_compile", 0);\n        let library = self\n')
    replace(rt, artifact, '        let entrypoint_ns = NSString::from_str(entrypoint_name);', '        drop(library_scope);\n        let entrypoint_ns = NSString::from_str(entrypoint_name);')
    replace(rt, artifact, '        let pipeline = self\n', '        let pipeline_scope = cubecl_common::diagnostic_trace::scope("metal_driver_pipeline_state", 0);\n        let pipeline = self\n')
    replace(rt, artifact, '        // A kernel\'s register and shared-memory use can cap its threadgroup size below the', '        drop(pipeline_scope);\n        // A kernel\'s register and shared-memory use can cap its threadgroup size below the')


def prepare(repo, runtime_repo, out, revision):
    # Reuse verified pinned low-level boundaries, then replace its old uncorrelated journal.
    legacy.prepare(repo, runtime_repo, out, harness_revision=revision)
    rt, app = out / 'cubecl', out / 'cuberel'
    (rt / 'crates/cubecl-common/src/diagnostic_trace.rs').write_bytes((HERE / 'collector.rs').read_bytes())
    replace = legacy.replace
    # Undo the obsolete harness hooks: only query_timeline is used for this probe.
    (app / 'examples/sql_acceptance.rs').write_bytes(subprocess.check_output(['git', '-C', str(repo), 'show', revision+':examples/sql_acceptance.rs']))
    for path in rt.rglob('*.rs'):
        if path.name != 'diagnostic_trace.rs':
            text = path.read_text().replace('cubecl_common::diagnostic_trace::span(', 'cubecl_common::diagnostic_trace::scope(')
            path.write_text(text)
    client = 'crates/cubecl-runtime/src/client.rs'
    # Existing cloned-slice path: preserve it but carry query/host lineage across dispatch.
    replace(rt, client, 'let queue_trace = cubecl_common::diagnostic_trace::scope("client_create_queue", 0);', 'let link = cubecl_common::diagnostic_trace::capture();\n        let queue_trace = cubecl_common::diagnostic_trace::queued("client_create_queue", 0);')
    replace(rt, client, '            drop(queue_trace);\n            let _task', '            let _entered = cubecl_common::diagnostic_trace::enter(link);\n            drop(queue_trace);\n            let _task')
    # Current owned input path (including Batched transport).
    path = rt / client
    text = path.read_text(); a = text.index('    fn do_create(\n'); b = text.index('    /// Returns a resource handle', a)
    old = text[a:b]
    new = old.replace('        let (handle_base, layouts) =', '        let layout_trace = cubecl_common::diagnostic_trace::scope("client_layout", 0);\n        let (handle_base, layouts) =', 1)
    new = new.replace('        let descriptors = descriptors', '        drop(layout_trace);\n        let descriptors = descriptors', 1)
    new = new.replace('        self.device.submit(move |server| {', '''        let enqueue = cubecl_common::diagnostic_trace::scope("client_create_enqueue", 0);
        let link = cubecl_common::diagnostic_trace::capture();
        let queue = cubecl_common::diagnostic_trace::queued("client_create_queue", 0);
        self.device.submit(move |server| {
            let _entered = cubecl_common::diagnostic_trace::enter(link);
            drop(queue);
            let _server = cubecl_common::diagnostic_trace::scope("server_create_task", 0);''', 1)
    new = new.replace('        layouts\n', '        drop(enqueue);\n        layouts\n', 1)
    replace(rt, client, old, new)
    # Logical empty allocations: queue and server execution are separately observed.
    text = path.read_text(); a = text.index('    fn do_empty('); b = text.index('    /// Reserves', a); old = text[a:b]
    new = old.replace('        self.device.submit(move |server| {', '''        let _enqueue = cubecl_common::diagnostic_trace::scope("client_empty_enqueue", size as u64);
        let link = cubecl_common::diagnostic_trace::capture();
        let queue = cubecl_common::diagnostic_trace::queued("client_empty_queue", 0);
        self.device.submit(move |server| {
            let _entered = cubecl_common::diagnostic_trace::enter(link);
            drop(queue);
            let _server = cubecl_common::diagnostic_trace::scope("server_empty_task", size as u64);''', 1)
    replace(rt, client, old, new)
    # Reads may return a future; do not hold a thread-local guard across await.
    replace(rt, client, '''        let _dispatch = cubecl_common::diagnostic_trace::scope("client_read_dispatch", 0);
        let queue = cubecl_common::diagnostic_trace::scope("client_read_queue", 0);
        self.device
            .submit_blocking(move |server| {
                drop(queue);
                let _server = cubecl_common::diagnostic_trace::scope("server_read", 0);
                server.read(descriptors, stream_id)
            })
            .unwrap_or_resume()''', '''        let dispatch = cubecl_common::diagnostic_trace::scope("client_read_dispatch", 0);
        let link = cubecl_common::diagnostic_trace::capture();
        let queue = cubecl_common::diagnostic_trace::queued("client_read_queue", 0);
        let fut = self.device.submit_blocking(move |server| {
            let _entered = cubecl_common::diagnostic_trace::enter(link);
            drop(queue);
            let _server = cubecl_common::diagnostic_trace::scope("server_read", 0);
            server.read(descriptors, stream_id)
        }).unwrap_or_resume();
        drop(dispatch);
        Box::pin(async move {
            let wait = { let _entered = cubecl_common::diagnostic_trace::enter(link);
                cubecl_common::diagnostic_trace::queued("client_read_await", 0) };
            let result = fut.await;
            drop(wait);
            result
        })''')
    replace(rt, client, '''        let queue = cubecl_common::diagnostic_trace::scope("client_sync_queue", 0);
        let fut = self.device.submit_blocking(move |server| {
            drop(queue);
            server.sync(bindings, stream_id)''', '''        let link = cubecl_common::diagnostic_trace::capture();
        let queue = cubecl_common::diagnostic_trace::queued("client_sync_queue", 0);
        let fut = self.device.submit_blocking(move |server| {
            let _entered = cubecl_common::diagnostic_trace::enter(link);
            drop(queue);
            server.sync(bindings, stream_id)''')
    replace(rt, client, '''            let _await = cubecl_common::diagnostic_trace::scope("client_sync_await", 0);
            fut.await''', '''            let wait = { let _entered = cubecl_common::diagnostic_trace::enter(link);
                cubecl_common::diagnostic_trace::queued("client_sync_await", 0) };
            let result = fut.await;
            drop(wait);
            result''')
    # Scope is intentionally the normal non-profiled launch path. No extra profiling windows.
    replace(rt, client, '''                let utilities = self.utilities.clone();
                self.device.submit(move |state| {
                    let execution_info''', '''                let utilities = self.utilities.clone();
                let _enqueue = cubecl_common::diagnostic_trace::scope("client_launch_enqueue", 0);
                let link = cubecl_common::diagnostic_trace::capture();
                let queue = cubecl_common::diagnostic_trace::queued("client_launch_queue", 0);
                self.device.submit(move |state| {
                    let _entered = cubecl_common::diagnostic_trace::enter(link);
                    drop(queue);
                    let _server = cubecl_common::diagnostic_trace::scope("server_launch_task", 0);
                    let execution_info''')
    server = 'crates/cubecl-metal/src/compute/server.rs'
    # Native read body: physical CPU read_pitched copy is distinct from its existing wait.
    replace(rt, server, '                let bytes = read_pitched(\n', '                let copy = cubecl_common::diagnostic_trace::scope("metal_read_copy", (descriptor.shape.iter().product::<usize>() * descriptor.elem_size) as u64);\n                let bytes = read_pitched(\n')
    replace(rt, server, '                Ok(Bytes::from_bytes_vec(bytes))', '                drop(copy);\n                let _pack = cubecl_common::diagnostic_trace::scope("metal_read_pack", bytes.len() as u64);\n                Ok(Bytes::from_bytes_vec(bytes))')
    replace(rt, server, '            stream.batch_ops += 1;', '''            if let Some(launch) = _launch.as_ref() { stream.trace_dispatches.push(launch.link()); }
            stream.batch_ops += 1;''')
    replace(rt, server, '        let load = cubecl_common::diagnostic_trace::scope("metal_kernel_load", 0);', '        if let Some(launch) = _launch.as_ref() { launch.annotate(&format!("{} {:?}", kernel.name(), id.kernel)); }\n        let load = cubecl_common::diagnostic_trace::scope("metal_kernel_load", 0);')
    stream = 'crates/cubecl-metal/src/compute/stream.rs'
    replace(rt, stream, '    pub batch_ops: usize,', '    pub batch_ops: usize,\n    pub trace_dispatches: Vec<cubecl_common::diagnostic_trace::Link>,')
    replace(rt, stream, '            batch_ops: 0,', '            batch_ops: 0,\n            trace_dispatches: Vec::new(),')
    replace(rt, stream, '''    fault: Arc<Mutex<Option<String>>>,
) {
    let temporaries''', '''    fault: Arc<Mutex<Option<String>>>,
    ops: usize,
    dispatches: Vec<cubecl_common::diagnostic_trace::Link>,
) {
    let observation = cubecl_common::diagnostic_trace::register_command(ops, dispatches);
    let temporaries''')
    text = (rt / stream).read_text(); a = text.index('fn install_completion_handler('); b = text.index('/// Metal stream with', a); old = text[a:b]
    needle = '            }\n        },'
    assert old.count(needle) == 1
    new = old.replace(needle, '''            }
            if let Some(token) = observation {
                cubecl_common::diagnostic_trace::complete_command(token,
                    cmd_buf.status() == MTLCommandBufferStatus::Completed,
                    cmd_buf.GPUStartTime(), cmd_buf.GPUEndTime(),
                    cmd_buf.kernelStartTime(), cmd_buf.kernelEndTime());
            }
        },''')
    replace(rt, stream, old, new)
    for owner, signal in [('self', 'None'), ('stream', 'None'), ('stream', 'signal')]:
        replace(rt, stream, f'                {signal},\n                {owner}.fault.clone(),\n            );', f'                {signal},\n                {owner}.fault.clone(),\n                {owner}.batch_ops,\n                core::mem::take(&mut {owner}.trace_dispatches),\n            );')
    replace(rt, stream, 'install_completion_handler(&signal_buffer, Vec::new(), signal, stream.fault.clone());', 'install_completion_handler(&signal_buffer, Vec::new(), signal, stream.fault.clone(), 0, Vec::new());')
    instrument_compiler(rt)
    # The bridge exists only in this copied diagnostic harness, not product Cargo features.
    trace = 'src/trace.rs'
    replace(app, trace, '    pub fn context(&self) -> TraceContext {\n        TraceContext {', '''    pub fn begin_runtime_observation(&self) {
        cubecl::diagnostic_trace::begin(self.state.id, self.state.origin);
    }
    pub fn context(&self) -> TraceContext {
        TraceContext {''')
    replace(app, trace, '''        Entered {
            previous: CURRENT.with''', '''        Entered {
            _runtime: cubecl::diagnostic_trace::enter(Some(cubecl::diagnostic_trace::Link {
                context: cubecl::diagnostic_trace::Context {
                    query_id: self.state.id, request_id: self.request,
                    host_span_id: self.parent, partition: self.partition,
                }, event_id: None,
            })),
            previous: CURRENT.with''')
    replace(app, trace, 'pub struct Entered {\n', 'pub struct Entered {\n    _runtime: cubecl::diagnostic_trace::Entered,\n')
    example = 'examples/query_timeline.rs'
    replace(app, example, '        let resources = SharedResources::default();', '''        if std::env::var_os("CUBEREL_DEEP_TRACE_FILE").is_some() {
            trace.as_ref().expect("deep observation requires timeline on").begin_runtime_observation();
        }
        let resources = SharedResources::default();''')
    replace(app, example, '        // Verification, statistics and JSON conversion are outside query timers.', '''        cubecl::diagnostic_trace::finish(sample);
        // Verification, statistics and JSON conversion are outside query timers.''')
    runtime_patch, app_patch = patch_text(runtime_repo, PIN, rt), patch_text(repo, revision, app)
    (out / 'runtime.patch').write_text(runtime_patch); (out / 'harness.patch').write_text(app_patch)
    identity = {'runtime_revision': PIN, 'harness_revision': revision,
                'prepare_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'collector_sha256': hashlib.sha256((HERE/'collector.rs').read_bytes()).hexdigest(),
                'runtime_patch_sha256': hashlib.sha256(runtime_patch.encode()).hexdigest(),
                'harness_patch_sha256': hashlib.sha256(app_patch.encode()).hexdigest(),
                'runtime_source_sha256': legacy.source_digest(rt), 'harness_source_sha256': legacy.source_digest(app),
                'production_cargo_lock_sha256': hashlib.sha256((repo/'Cargo.lock').read_bytes()).hexdigest()}
    (out / 'identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    return identity


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=HERE.parents[1]); parser.add_argument('--runtime-repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo.resolve(), args.runtime_repo.resolve(), args.out.resolve(), args.revision), indent=2))
