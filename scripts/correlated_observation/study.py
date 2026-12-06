#!/usr/bin/env python3
"""Sequential paired capture/dormant study with one frozen diagnostic binary."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess

import import_trace as trace


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def p50(values):
    return sorted(values)[math.ceil(len(values)*0.5)-1]


def run(binary, prepared, out, backend='metal', rows=1048576, warm=10, batch=262144, repeats=3, timeout=180):
    out.mkdir(parents=True, exist_ok=False)
    binary=binary.resolve();prepared=prepared.resolve()
    identity=json.loads((prepared/'identity.json').read_text())
    receipt={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'binary':str(binary),'binary_sha256':sha(binary),'prepared_identity':identity,
        'platform':platform.platform(),'machine':platform.machine(),
        'backend':backend,'rows':rows,'warm':warm,'batch_rows':batch,'repeats':repeats,
        'method':'alternating paired fresh processes; application timeline on in both; runtime journal enabled vs dormant in same binary; first retained separately',
        'timeout_seconds':timeout,'runs':[]}
    for name in ['identity.json','runtime.patch','harness.patch']:
        shutil.copy2(prepared/name,out/name)
    def save():
        (out/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    save();work_reference=None
    for repeat in range(repeats):
        order=['dormant','capture'] if repeat%2==0 else ['capture','dormant']
        for mode in order:
            prefix=f'r{repeat+1}-{mode}';application=(out/(prefix+'.app.json')).resolve();runtime=(out/(prefix+'.runtime.jsonl')).resolve()
            command=[str(binary),backend,'on',str(application),str(rows),str(warm),'1',str(batch)]
            env=os.environ.copy();env.pop('CUBEREL_DEEP_TRACE_FILE',None)
            if mode=='capture':env['CUBEREL_DEEP_TRACE_FILE']=str(runtime)
            entry={'repeat':repeat+1,'mode':mode,'command':command,
                   'environment':{'CUBEREL_DEEP_TRACE_FILE':str(runtime) if mode=='capture' else None},
                   'status':'running','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
            receipt['runs'].append(entry);save()
            try:
                if sha(binary)!=receipt['binary_sha256']:raise ValueError('measured binary changed')
                with (out/(prefix+'.stdout.log')).open('xb') as stdout,(out/(prefix+'.stderr.log')).open('xb') as stderr:
                    process=subprocess.run(command,env=env,stdout=stdout,stderr=stderr,timeout=timeout,check=False)
                entry['exit_code']=process.returncode
                if process.returncode:raise ValueError(f'{prefix} failed; see preserved logs')
                document=trace.viewer.load_timeline(application)
                if len(document['samples'])!=warm+1:raise ValueError('sample count mismatch')
                for i,sample in enumerate(document['samples']):
                    if sample['phase']!=('first' if i==0 else 'warm'):raise ValueError('phase mismatch')
                    if sample['result']!='typed host oracle matched; resources drained':raise ValueError('oracle/drain missing')
                    if work_reference is None:work_reference=sample['work']
                    if sample['work']!=work_reference:raise ValueError('work differs across processes/modes')
                if mode=='capture':
                    records=[json.loads(line,object_pairs_hook=trace.viewer._unique_json_object) for line in runtime.read_text().splitlines()]
                    document,summary=trace.attach(document,records)
                    (out/(prefix+'.summary.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
                entry['status']='validated';entry['first_wall_ns']=document['samples'][0]['wall_ns']
                entry['warm_p50_wall_ns']=p50([s['wall_ns'] for s in document['samples'][1:]])
                save()
            except Exception as error:
                entry['status']='failed';entry['error']=str(error);save();raise
    receipt['binary_sha256_after']=sha(binary)
    if receipt['binary_sha256_after']!=receipt['binary_sha256']:raise ValueError('measured binary changed')
    receipt['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    analyze(out)


def analyze(out):
    """Reanalyze already-validated raw runs without rerunning any benchmark."""
    receipt=json.loads((out/'receipt.json').read_text())
    if not receipt['runs'] or any(r['status']!='validated' for r in receipt['runs']):
        raise ValueError('cannot analyze failed or incomplete study; raw failures are retained')
    captures=[]
    work_reference=None
    for entry in receipt['runs']:
        prefix=f"r{entry['repeat']}-{entry['mode']}"
        document=trace.viewer.load_timeline(out/(prefix+'.app.json'))
        if len(document['samples'])!=receipt['warm']+1 or document['samples'][0]['phase']!='first' or any(s['phase']!='warm' for s in document['samples'][1:]):raise ValueError('raw first/warm cohort mismatch')
        if document['samples'][0]['wall_ns']!=entry['first_wall_ns'] or p50([s['wall_ns'] for s in document['samples'][1:]])!=entry['warm_p50_wall_ns']:raise ValueError('recorded percentile differs from actual raw samples')
        for sample in document['samples']:
            if work_reference is None:work_reference=sample['work']
            if sample['work']!=work_reference:raise ValueError('work differs across raw runs')
        if entry['mode']!='capture':continue
        records=[json.loads(line,object_pairs_hook=trace.viewer._unique_json_object) for line in (out/(prefix+'.runtime.jsonl')).read_text().splitlines()]
        document,_=trace.attach(document,records)
        for sample in document['samples']:sample['id']=prefix+'-'+sample['id']
        (out/(prefix+'.timeline.json')).write_text(json.dumps(document,ensure_ascii=False)+'\n')
        captures.append(document)
    target=p50([r['warm_p50_wall_ns'] for r in receipt['runs'] if r['mode']=='capture'])
    chosen=next(s for d in captures for s in d['samples'][1:] if s['wall_ns']==target)
    # Keep the selected process's first and every warm query together. Other processes
    # have their own complete pages rather than exceeding the viewer's event budget.
    selected=next(d for d in captures if chosen in d['samples'])
    combined={'format':trace.viewer.FORMAT,'metadata':{**selected['metadata'],
        'selection':'actual warm query whose duration equals the nearest-rank median of capture process warm p50s; this page contains its full process, other processes retained separately',
        'default_sample_id':chosen['id'],'measurement_identity':'receipt.json; runtime.patch; harness.patch'},'samples':selected['samples']}
    trace.viewer.validate_timeline(combined)
    (out/'timeline.json').write_text(json.dumps(combined,ensure_ascii=False)+'\n')
    pairs=[]
    for repeat in range(1,receipt['repeats']+1):
        pair={r['mode']:r for r in receipt['runs'] if r['repeat']==repeat}
        before=pair['dormant']['warm_p50_wall_ns'];after=pair['capture']['warm_p50_wall_ns']
        pairs.append({'repeat':repeat,'dormant_warm_p50_ns':before,'capture_warm_p50_ns':after,
                      'change_percent':100*(after/before-1)})
    summary={'work':work_reference,'pairs':pairs,'paired_change_median_percent':p50([p['change_percent'] for p in pairs]),
        'selected_sample_id':chosen['id'],'selected':trace.summarize(chosen),
        'interpretation':'small diagnostic cohort; captures inclusive wall intervals, not causal optimization benefit; dormant still contains probe hooks; no stock binary comparison'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    if receipt.get('binary_sha256_after')!=receipt['binary_sha256']:raise ValueError('missing or mismatched post-measurement binary identity')
    receipt['analyzed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt['status']='validated'
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'selected':chosen['id'],'pairs':pairs},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path);parser.add_argument('--prepared',type=Path);parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--backend',choices=['cpu','metal'],default='metal')
    parser.add_argument('--rows',type=int,default=1048576);parser.add_argument('--warm',type=int,default=10)
    parser.add_argument('--batch',type=int,default=262144);parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--timeout',type=int,default=180)
    args=parser.parse_args()
    if not (args.rows>=0 and 1<=args.warm<=100 and args.batch>0 and 1<=args.repeats<=10 and args.timeout>0):parser.error('invalid bounded study configuration')
    if args.analyze_only:analyze(args.out)
    else:
        if args.binary is None or args.prepared is None:parser.error('--binary and --prepared required for measurements')
        run(args.binary,args.prepared,args.out,args.backend,args.rows,args.warm,args.batch,args.repeats,args.timeout)
