#!/usr/bin/env python3
"""Prepare current-baseline host + native completion diagnostics in isolated copies."""
import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = 'f9a1b0bcf6f8113441c397df30297c725778056c'
_spec = importlib.util.spec_from_file_location('legacy_prepare', HERE.parent/'runtime_attribution/prepare.py')
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)
PIN = legacy.PIN


def patch(repo, revision, root):
    result = ''
    names = subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',revision],text=True).splitlines()
    for name in sorted(set(names) | {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}):
        p = root/name
        if not p.is_file() or not (p.suffix=='.rs' or p.name=='Cargo.toml'):
            continue
        old = subprocess.check_output(['git','-C',str(repo),'show',f'{revision}:{name}']) if name in names else b''
        if old != p.read_bytes():
            result += ''.join(difflib.unified_diff(old.decode().splitlines(True),p.read_text().splitlines(True),fromfile='a/'+name,tofile='b/'+name))
    return result


def prepare(repo, runtime_repo, out):
    legacy.prepare(repo,runtime_repo,out,harness_revision=BASE)
    runtime,harness=out/'cubecl',out/'cuberel'
    replace=legacy.replace
    client='crates/cubecl-runtime/src/client.rs'
    text=(runtime/client).read_text();start=text.index('    fn do_create(\n');end=text.index('    /// Returns a resource handle',start)
    old=text[start:end]
    new=old.replace('        let (handle_base, layouts) =','        let layout_trace = cubecl_common::diagnostic_trace::span("client_layout", 0);\n        let (handle_base, layouts) =',1)
    new=new.replace('        let descriptors = descriptors','        drop(layout_trace);\n        let descriptors = descriptors',1)
    new=new.replace('        self.device.submit(move |server| {','        let enqueue_trace = cubecl_common::diagnostic_trace::span("client_create_enqueue", 0);\n        let queue_trace = cubecl_common::diagnostic_trace::span("client_create_queue", 0);\n        self.device.submit(move |server| {\n            drop(queue_trace);\n            let _task = cubecl_common::diagnostic_trace::span("server_create_task", 0);',1)
    new=new.replace('        layouts\n','        drop(enqueue_trace);\n        layouts\n',1)
    replace(runtime,client,old,new)
    native='crates/cubecl-metal/src/diagnostic_timing.rs'
    (runtime/native).write_bytes((HERE/'native_collector.rs').read_bytes())
    replace(runtime,'crates/cubecl-metal/src/lib.rs','pub mod compute;','pub mod diagnostic_timing;\npub mod compute;')
    stream='crates/cubecl-metal/src/compute/stream.rs'
    text=(runtime/stream).read_text();start=text.index('fn install_completion_handler(');end=text.index('/// Metal stream with',start)
    old=text[start:end]
    new=old.replace('    fault: Arc<Mutex<Option<String>>>,\n) {','    fault: Arc<Mutex<Option<String>>>,\n    ops: usize,\n) {\n    let timing = crate::diagnostic_timing::register(ops);',1)
    needle='''            }
        },'''
    assert new.count(needle)==1
    new=new.replace(needle,'''            }
            if let Some(token) = timing {
                crate::diagnostic_timing::complete(token,
                    cmd_buf.status() == MTLCommandBufferStatus::Completed,
                    cmd_buf.GPUStartTime(), cmd_buf.GPUEndTime(),
                    cmd_buf.kernelStartTime(), cmd_buf.kernelEndTime());
            }
        },''',1)
    replace(runtime,stream,old,new)
    for fault,signal,ops in [('self','None','self.batch_ops'),('stream','None','stream.batch_ops'),('stream','signal','stream.batch_ops')]:
        old=f'                {signal},\n                {fault}.fault.clone(),\n            );'
        new=f'                {signal},\n                {fault}.fault.clone(),\n                {ops},\n            );'
        replace(runtime,stream,old,new)
    replace(runtime,stream,'install_completion_handler(&signal_buffer, Vec::new(), signal, stream.fault.clone());','install_completion_handler(&signal_buffer, Vec::new(), signal, stream.fault.clone(), 0);')
    replace(harness,'examples/sql_acceptance.rs','        cubecl::diagnostic_trace::begin();','        cubecl::diagnostic_trace::begin();\n        cubecl::metal::diagnostic_timing::begin();')
    replace(harness,'examples/sql_acceptance.rs','        cubecl::diagnostic_trace::finish(sample);','        cubecl::metal::diagnostic_timing::finish(sample);\n        cubecl::diagnostic_trace::finish(sample);')
    replace(harness,'src/resident.rs','            self.client.create(Bytes::from_bytes_vec(bytes))','''            let trace = cubecl::diagnostic_trace::span("client_owned_bytes", length as u64);
            let bytes = Bytes::from_bytes_vec(bytes);
            drop(trace);
            self.client.create(bytes)''')
    runtime_patch=patch(runtime_repo,PIN,runtime);harness_patch=patch(repo,BASE,harness)
    (out/'runtime.patch').write_text(runtime_patch);(out/'harness.patch').write_text(harness_patch)
    identity={'runtime_revision':PIN,'harness_revision':BASE,'prepare_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'legacy_prepare_sha256':hashlib.sha256(Path(legacy.__file__).read_bytes()).hexdigest(),'collector_sha256':hashlib.sha256((HERE.parent/'runtime_attribution/collector.rs').read_bytes()).hexdigest(),'native_collector_sha256':hashlib.sha256((HERE/'native_collector.rs').read_bytes()).hexdigest(),'runtime_patch_sha256':hashlib.sha256(runtime_patch.encode()).hexdigest(),'harness_patch_sha256':hashlib.sha256(harness_patch.encode()).hexdigest(),'runtime_source_sha256':legacy.source_digest(runtime),'harness_source_sha256':legacy.source_digest(harness)}
    (out/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    print(json.dumps(identity,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=HERE.parents[1]);p.add_argument('--runtime-repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.repo.resolve(),a.runtime_repo.resolve(),a.out.resolve())
