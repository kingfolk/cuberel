#!/usr/bin/env python3
"""Current-baseline completion study; reuse strict host evidence and add native validation."""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
from native import parse_native
import sql_candidate_comparison as comparison
_spec=importlib.util.spec_from_file_location('host_study',HERE.parent/'runtime_attribution/study.py')
host=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(host)
host.TRACE_NAMES=(*host.TRACE_NAMES,'client_owned_bytes')
host.UPLOAD_COPY_NAMES=('client_owned_bytes','metal_write_copy')
TRACE_NAMES,VARIANTS,percentile=host.TRACE_NAMES,host.VARIANTS,host.percentile
ORIGINAL_EVENT=host.validate_event_contract
ORIGINAL_WORK=host.verify_matched_work
ORIGINAL_ANALYZE=host.analyze


def validate_events(events,row,sample):
    ORIGINAL_EVENT(events,row,sample)
    if any(e['name'] in ('client_clone1','client_clone2') for e in events):
        raise ValueError('owned-input baseline unexpectedly used cloned-slice path')
    for name in ('client_layout','client_create_enqueue','server_create_task'):
        if sum(e['name']==name for e in events)!=int(row['upload_calls']):
            raise ValueError(f'{name} does not match owned uploads')


def verify_work(rows):
    ORIGINAL_WORK(rows)
    groups={}
    for row in rows:
        groups.setdefault((row['case_id'],row['repeat']),{}).setdefault(row['variant'],[]).append(row)
    for (case,repeat),variants in groups.items():
        remap={'cpu':'cpu','baseline-off':'stock-off','candidate-off':'probe-disabled',
               'baseline-host':'stock-host','candidate-host':'probe-enabled'}
        comparison.validate_workloads({k:variants[v] for k,v in remap.items()},case,repeat,True)
        for sample in range(len(variants['cpu'])):
            comparison._same(variants,['stock-host','probe-disabled','probe-enabled'],
                             comparison.PROFILE_BYTES+comparison.PROFILE_COUNTS,case,repeat,sample)


def job_specs(manifest,repeats):
    jobs=[]
    for case in manifest['cases']:
        for repeat in range(1,repeats+1):
            order=list(VARIANTS)
            if repeat%2==0:order.reverse()
            offset=(repeat-1)%len(order);order=order[offset:]+order[:offset]
            jobs.extend(host.make_job(case,repeat,v) for v in order)
    return jobs


def analyze(out_dir,require_binaries=True):
    out=Path(out_dir);marker=out/'COMPLETE';marker.unlink(missing_ok=True)
    meta=json.loads((out/'environment.json').read_text())
    if meta.get('study_sha256')!=host.sha256(Path(__file__)):
        raise ValueError('study script hash differs; use frozen archive scripts')
    if meta.get('acceptance_runner_sha256')!=host.sha256(host.ACCEPTANCE_PATH):
        raise ValueError('acceptance script hash differs; use frozen archive scripts')
    # Bind the reused host validator, native parser and work contract too.
    identity=json.loads((out/'build-identity.json').read_text())
    for name,path in companion_files().items():
        if identity.get('analysis_sha256',{}).get(name)!=host.sha256(path):
            raise ValueError(f'companion hash mismatch: {name}')
    inherited=meta.get('environment_inherited',{})
    if not isinstance(inherited,dict) or any(k not in host.SAFE_ENV_KEYS or not isinstance(v,str) for k,v in inherited.items()):
        raise ValueError('invalid safe inherited environment')
    manifest=json.loads((out/'workload-manifest.json').read_text())
    for job in job_specs(manifest,meta['repeats']):
        expected=dict(inherited)
        if job['variant']=='probe-enabled':
            expected[host.TRACE_ENV]=str(Path(meta['output_path'])/'runs'/host.job_name(job)/'trace.jsonl')
        actual=json.loads((out/'runs'/host.job_name(job)/'environment.json').read_text())
        if actual!=expected:
            raise ValueError('process environment differs from the frozen request')
    result=ORIGINAL_ANALYZE(out,require_binaries)
    manifest=json.loads((out/'workload-manifest.json').read_text());native_rows=[]
    for job in job_specs(manifest,meta['repeats']):
        folder=out/'runs'/host.job_name(job)
        native_path=folder/'trace.native.jsonl'
        if job['variant']!='probe-enabled':
            if native_path.exists():raise ValueError('disabled process has native trace')
            continue
        rows=host._read_csv(folder/'stdout.csv')
        records=host._trace_records(folder/'trace.jsonl',meta['warm_samples'],rows)
        native=parse_native(native_path,meta['warm_samples'],rows,records)
        native_rows.extend(dict(case_id=job['case_id'],repeat=job['repeat'],**r) for r in native)
    fields=['case_id','repeat',*native_rows[0].keys()]
    fields=list(dict.fromkeys(fields))
    host._write_csv(out/'native-summary.csv',native_rows,fields)
    result['native_samples']=len(native_rows)
    result['native_buffers']=sum(r['work_buffers']+r['signal_buffers'] for r in native_rows)
    return result


def companion_files():
    return {'host_study.py':HERE.parent/'runtime_attribution/study.py',
            'native.py':HERE/'native.py','sql_candidate_comparison.py':HERE.parent/'sql_candidate_comparison.py'}


host.validate_event_contract=validate_events
host.verify_matched_work=verify_work
host._job_specs=job_specs
host.analyze=analyze
# Legacy runner records this file's hash for the new entry point.
host.__file__=str(Path(__file__).resolve())
if __name__=='__main__':raise SystemExit(host.main())
