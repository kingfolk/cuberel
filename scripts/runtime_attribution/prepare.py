#!/usr/bin/env python3
"""Prepare an isolated diagnostic build of exactly the pinned runtime.

No edits to Cargo caches, the user's CubeCL checkout, or production dependencies.
All substitutions are exact and fail closed if the pinned source changes.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

PIN = "5037c0639ce3b1205392bdbe43dcf25e2ea09e29"
BASE = "9fb65ef34e51ff46a917e49fb46c690a2bd769dc"
HERE = Path(__file__).resolve().parent


def archive(repo, revision, destination):
    raw = subprocess.check_output(["git", "-C", str(repo), "archive", revision])
    destination.mkdir()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        tar.extractall(destination, filter="data")


def replace(root, path, old, new):
    target = root / path
    text = target.read_text()
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one pinned match: {path}: {old[:90]!r}")
    target.write_text(text.replace(old, new))


def source_digest(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and (path.suffix == ".rs" or path.name == "Cargo.toml"):
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def prepare(repo, runtime_repo, out):
    out.mkdir(parents=True, exist_ok=False)
    runtime, harness = out / "cubecl", out / "cuberel"
    archive(runtime_repo, PIN, runtime)
    archive(repo, BASE, harness)
    originals = {}
    def edit(path, old, new):
        originals.setdefault(path, (runtime / path).read_bytes())
        replace(runtime, path, old, new)
    module = "crates/cubecl-common/src/diagnostic_trace.rs"
    (runtime / module).write_bytes((HERE / "collector.rs").read_bytes())
    edit("crates/cubecl-common/src/lib.rs", "mod obfuscation;", '#[cfg(feature = "std")]\npub mod diagnostic_trace;\n\nmod obfuscation;')
    edit("crates/cubecl/src/lib.rs", "pub use cubecl_core::*;", "pub use cubecl_core::*;\npub use cubecl_common::diagnostic_trace;")
    client = "crates/cubecl-runtime/src/client.rs"
    # do_create_from_slices only, preserving the separate owned-Bytes path.
    text = (runtime / client).read_text()
    start, end = text.index("    fn do_create_from_slices("), text.index("    fn do_create(\n")
    old = text[start:end]
    new = old.replace("        let (handle_base, layouts) =", '        let layout_trace = cubecl_common::diagnostic_trace::span("client_layout", 0);\n        let (handle_base, layouts) =', 1)
    new = new.replace("        let descriptors = descriptors", "        drop(layout_trace);\n        let descriptors = descriptors", 1)
    new = new.replace("                    Bytes::from_bytes_vec(data.to_vec()),", '                    { let _clone = cubecl_common::diagnostic_trace::span("client_clone2", data.len() as u64); Bytes::from_bytes_vec(data.to_vec()) },', 1)
    new = new.replace("        self.device.submit(move |server| {", '        let enqueue_trace = cubecl_common::diagnostic_trace::span("client_create_enqueue", 0);\n        let queue_trace = cubecl_common::diagnostic_trace::span("client_create_queue", 0);\n        self.device.submit(move |server| {\n            drop(queue_trace);\n            let _task = cubecl_common::diagnostic_trace::span("server_create_task", 0);', 1)
    new = new.replace("        layouts\n", "        drop(enqueue_trace);\n        layouts\n", 1)
    edit(client, old, new)
    edit(client, "            vec![slice.to_vec()],\n        )\n        .remove(0)\n        .memory", '            vec![{ let _clone = cubecl_common::diagnostic_trace::span("client_clone1", slice.len() as u64); slice.to_vec() }],\n        )\n        .remove(0)\n        .memory')
    edit(client, "        self.device\n            .submit_blocking(move |server| server.read(descriptors, stream_id))\n            .unwrap_or_resume()", '''        let _dispatch = cubecl_common::diagnostic_trace::span("client_read_dispatch", 0);
        let queue = cubecl_common::diagnostic_trace::span("client_read_queue", 0);
        self.device
            .submit_blocking(move |server| {
                drop(queue);
                let _server = cubecl_common::diagnostic_trace::span("server_read", 0);
                server.read(descriptors, stream_id)
            })
            .unwrap_or_resume()''')
    edit(client, '''        let fut = self
            .device
            .submit_blocking(move |server| server.sync(bindings, stream_id))
            .unwrap_or_resume();

        self.utilities.logger.profile_summary();

        fut''', '''        let dispatch = cubecl_common::diagnostic_trace::span("client_sync_dispatch", 0);
        let queue = cubecl_common::diagnostic_trace::span("client_sync_queue", 0);
        let fut = self.device.submit_blocking(move |server| {
            drop(queue);
            server.sync(bindings, stream_id)
        }).unwrap_or_resume();
        drop(dispatch);
        self.utilities.logger.profile_summary();
        Box::pin(async move {
            let _await = cubecl_common::diagnostic_trace::span("client_sync_await", 0);
            fut.await
        })''')
    server = "crates/cubecl-metal/src/compute/server.rs"
    edit(server, '''    ) -> Result<(), ServerError> {
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())''', '''    ) -> Result<(), ServerError> {
        let _initialize = cubecl_common::diagnostic_trace::span("metal_initialize", size);
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())''')
    edit(server, '''    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        use objc2_metal::MTLBuffer;''', '''    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        let _write = cubecl_common::diagnostic_trace::span("metal_write", 0);
        use objc2_metal::MTLBuffer;''')
    # Distinguish the write barrier from read/sync without adding any barrier.
    edit(server, '''        let event = MetalStreamBackend::flush(stream, failures);
        if let Err(err) = MetalStreamBackend::wait_event_sync(event) {''', '''        let flush = cubecl_common::diagnostic_trace::span("metal_write_flush", 0);
        let event = MetalStreamBackend::flush(stream, failures);
        drop(flush);
        let wait = cubecl_common::diagnostic_trace::span("metal_write_wait", 0);
        let result = MetalStreamBackend::wait_event_sync(event);
        drop(wait);
        if let Err(err) = result {''')
    edit(server, '''                write_pitched(
                    dst_ptr,''', '''                let _copy = cubecl_common::diagnostic_trace::span("metal_write_copy", data.len() as u64);
                write_pitched(
                    dst_ptr,''')
    edit(server, '''        // The claim check a read would have made, without the read; claims''', '''        let _sync = cubecl_common::diagnostic_trace::span("metal_sync", 0);
        // The claim check a read would have made, without the read; claims''')
    edit(server, "        use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLResourceOptions};", '        let _launch = cubecl_common::diagnostic_trace::span("metal_launch", 0);\n        use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLResourceOptions};')
    edit(server, "        let compiled = self.context.load(&*kernel, &id, &self.utilities.logger);", '        let load = cubecl_common::diagnostic_trace::span("metal_kernel_load", 0);\n        let compiled = self.context.load(&*kernel, &id, &self.utilities.logger);\n        drop(load);')
    stream = "crates/cubecl-metal/src/compute/stream.rs"
    edit(stream, '''    pub fn wait_sync(self) -> Result<(), ServerError> {
        let timeout_ms''', '''    pub fn wait_sync(self) -> Result<(), ServerError> {
        let _event = cubecl_common::diagnostic_trace::span("metal_event_wait", 0);
        let timeout_ms''')
    edit(stream, '''    fn flush(stream: &mut Self::Stream, _failures: &mut ErrorGraph) -> Self::Event {
        use''', '''    fn flush(stream: &mut Self::Stream, _failures: &mut ErrorGraph) -> Self::Event {
        let _flush = cubecl_common::diagnostic_trace::span("metal_flush", 0);
        let _kind = cubecl_common::diagnostic_trace::span(if stream.batch_ops > 0 { "metal_flush_work" } else { "metal_flush_signal" }, 0);
        use''')
    storage = "crates/cubecl-metal/src/memory/storage.rs"
    edit(storage, '''        let id = StorageId::new();''', '''        let _alloc = cubecl_common::diagnostic_trace::span("metal_storage_alloc", size);
        let id = StorageId::new();''')
    # Temporary harness hooks have no normal-product dependency or feature.
    harness_path = "examples/sql_acceptance.rs"
    harness_original = (harness / harness_path).read_bytes()
    replace(harness, harness_path, "    for sample in 0..=samples {", "    for sample in 0..=samples {\n        cubecl::diagnostic_trace::begin();")
    replace(harness, harness_path, "        let stats = delta(before,", "        cubecl::diagnostic_trace::finish(sample);\n        let stats = delta(before,")
    replace(harness, "Cargo.toml", f'git = "https://github.com/kingfolk/cubecl.git", rev = "{PIN}"', f'path = {json.dumps(str(runtime / "crates/cubecl"))}')
    import difflib
    patch = ""
    for path, original in originals.items():
        patch += "".join(difflib.unified_diff(original.decode().splitlines(True), (runtime / path).read_text().splitlines(True), fromfile="a/" + path, tofile="b/" + path))
    patch += "".join(difflib.unified_diff([], (runtime / module).read_text().splitlines(True), fromfile="/dev/null", tofile="b/" + module))
    (out / "runtime.patch").write_text(patch)
    (out / "harness.patch").write_text("".join(difflib.unified_diff(harness_original.decode().splitlines(True), (harness / harness_path).read_text().splitlines(True), fromfile="a/" + harness_path, tofile="b/" + harness_path)))
    identity = {"runtime_revision": PIN, "harness_revision": BASE,
                "prepare_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "collector_sha256": hashlib.sha256((HERE / "collector.rs").read_bytes()).hexdigest(),
                "runtime_patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                "runtime_source_sha256": source_digest(runtime),
                "harness_source_sha256": source_digest(harness)}
    (out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps({"harness": str(harness), "runtime": str(runtime), **identity}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.repo.resolve(), args.runtime_repo.resolve(), args.out.resolve())
