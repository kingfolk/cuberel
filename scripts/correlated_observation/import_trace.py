#!/usr/bin/env python3
"""Strictly attach a query-local runtime journal.

Native GPU command-buffer timestamps are placed on the query host clock when the
journal recorded the query origin on the native clock (``host_clock``); every
command must then satisfy registration <= GPU start <= GPU end <= callback.
Older journals without ``host_clock`` keep a separate, uncalibrated GPU axis.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import query_flamechart as viewer


def integer(value, label, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f'{label} must be a nonnegative integer')
    return value


def union(intervals):
    total = 0
    end = None
    for left, right in sorted(intervals):
        if end is None or left > end:
            total += right - left
        elif right > end:
            total += right - end
        end = right if end is None else max(end, right)
    return total


def merged(intervals):
    result=[]
    for left,right in sorted(intervals):
        if result and left<=result[-1][1]:result[-1][1]=max(result[-1][1],right)
        else:result.append([left,right])
    return result


def gpu_utilization(sample, gpu):
    """GPU busy/idle inside the query root; valid only on an aligned clock."""
    root=sample['trace']['spans'][0] if sample['trace']['spans'] else None
    if root is None or root['end_ns'] is None:return None
    lo,hi=root['start_ns'],root['end_ns']
    busy=merged([(max(lo,a),min(hi,b)) for a,b in gpu if max(lo,a)<min(hi,b)])
    gaps=[]
    cursor=busy[0][0] if busy else None
    for a,b in busy:
        if a>cursor:gaps.append({'start_ns':cursor,'end_ns':a,'idle_ns':a-cursor})
        cursor=max(cursor,b)
    busy_ns=sum(b-a for a,b in busy)
    active=(busy[-1][1]-busy[0][0]) if busy else 0
    return {'query_ns':hi-lo,'gpu_busy_union_ns':busy_ns,
            'gpu_busy_ratio_of_query':round(busy_ns/(hi-lo),4) if hi>lo else None,
            'first_gpu_start_ns':busy[0][0] if busy else None,'last_gpu_end_ns':busy[-1][1] if busy else None,
            'gpu_busy_ratio_between_first_and_last':round(busy_ns/active,4) if active else None,
            'largest_idle_gaps_between_buffers':sorted(gaps,key=lambda g:-g['idle_ns'])[:5],
            'interpretation':'command-buffer wall intervals on the query clock; busy means a buffer was executing, not shader occupancy'}


def overlap(a, b):
    return union([(max(x,u), min(y,v)) for x,y in a for u,v in b if max(x,u) < min(y,v)])


def normalize(record, sample, sample_index, strict=True):
    expected = {'version','sample','query_id','clock','dropped','active','pending','callback_drain_ns','events','commands'}
    if not isinstance(record,dict) or set(record) - {'host_clock'} != expected:
        raise ValueError('runtime journal has unexpected fields')
    host_clock = record.get('host_clock')
    if host_clock is not None:
        if not isinstance(host_clock,dict) or set(host_clock)!={'source','origin_ns','uncertainty_ns'} or host_clock['source']!='CLOCK_UPTIME_RAW':
            raise ValueError('runtime host_clock has unexpected fields')
        integer(host_clock['origin_ns'],'host_clock.origin_ns',True);integer(host_clock['uncertainty_ns'],'host_clock.uncertainty_ns')
    if record['sample'] != sample_index or type(record['sample']) is not int:
        raise ValueError('runtime sample sequence mismatch')
    if sample.get('trace') is None or record['query_id'] != sample['trace']['query_id']:
        raise ValueError('runtime/app query identity mismatch')
    if strict and any(integer(record[k],k) for k in ['dropped','active','pending']):
        raise ValueError('incomplete runtime journal: dropped, active or pending observations')
    if strict and any(sample['trace'][k] for k in ['dropped','open_spans','containment_violations']):
        raise ValueError('application trace is incomplete')
    if not isinstance(record['events'],list) or not isinstance(record['commands'],list):
        raise ValueError('runtime events and commands must be arrays')
    result=copy.deepcopy(record)
    result.pop('host_clock',None)
    absolute=[]
    for command in record['commands']:
        if not isinstance(command,dict) or set(command)!={'id','ops','cause','dispatches','registered_ns','callback_ns','completed','gpu_start_ns','gpu_end_ns','cpu_schedule_start_ns','cpu_schedule_end_ns'}:
            raise ValueError('unexpected native command fields')
        for field in ['gpu_start_ns','gpu_end_ns','cpu_schedule_start_ns','cpu_schedule_end_ns']:
            if command[field] is not None:integer(command[field],field,True)
        gs,ge=command['gpu_start_ns'],command['gpu_end_ns']
        if gs is not None and ge is not None:
            if ge<gs:raise ValueError('native GPU endpoints are reversed')
        elif strict:
            raise ValueError('completed Metal run has unavailable GPU endpoints')
        absolute.extend(t for t in (gs,ge) if t is not None)
        if strict and (not command['completed'] or command['callback_ns'] is None):
            raise ValueError('native command did not complete')
    if host_clock is not None and absolute:
        origin=host_clock['origin_ns']
        if min(absolute)<origin:raise ValueError('native GPU timestamp precedes the query origin; clocks are not comparable')
        result['native_clock']={'origin_ns':str(origin),'alignment':'query_host','uncertainty_ns':host_clock['uncertainty_ns']}
    else:
        origin=min(absolute) if absolute else None
        result['native_clock']={'origin_ns':str(origin),'alignment':'unavailable'} if origin is not None else None
    dispatched=[]
    for command in result['commands']:
        if command['gpu_start_ns'] is None or command['gpu_end_ns'] is None:
            command['gpu_start_ns']=None;command['gpu_end_ns']=None
        command['gpu_start_ns']=None if command['gpu_start_ns'] is None or origin is None else command['gpu_start_ns']-origin
        command['gpu_end_ns']=None if command['gpu_end_ns'] is None or origin is None else command['gpu_end_ns']-origin
        cs,ce=command.pop('cpu_schedule_start_ns'),command.pop('cpu_schedule_end_ns')
        if (cs is None) != (ce is None) or (cs is not None and ce<cs):raise ValueError('invalid native CPU scheduling endpoints')
        command['cpu_schedule_duration_ns']=None if cs is None else ce-cs
        if command['callback_ns'] is not None and command['callback_ns']<command['registered_ns']:
            raise ValueError('callback precedes command registration')
        if strict and command['cause'] is None:raise ValueError('native command is missing causal ownership')
        dispatched.extend(link['event_id'] for link in command['dispatches'])
    if result['native_clock'] is not None and result['native_clock']['alignment']=='query_host':
        slack=result['native_clock']['uncertainty_ns']
        for command in result['commands']:
            gs,ge=command['gpu_start_ns'],command['gpu_end_ns']
            if gs is None:continue
            if gs+slack<command['registered_ns'] or (command['callback_ns'] is not None and ge>command['callback_ns']+slack):
                raise ValueError(f"aligned GPU interval of command {command['id']} violates registration/callback causality; clocks are not comparable")
    # Validate references/types/clock domains before using IDs to calculate anything.
    test_sample={**sample,'runtime':result}
    viewer.validate_timeline({'format':viewer.FORMAT,'metadata':{},'samples':[test_sample]})
    events=result['events']
    for event in events:
        if strict and event['end_ns'] is None:raise ValueError('runtime event is unfinished')
        if strict and event['host_span_id'] is None:raise ValueError('runtime event missing application ownership')
        if event['parent_id'] is not None:
            parent=events[event['parent_id']]
            if parent['query_id']!=event['query_id'] or parent['request_id']!=event['request_id']:
                raise ValueError('runtime parent crosses query/request ownership')
            if parent['end_ns'] is not None and event['end_ns'] is not None and not (parent['start_ns']<=event['start_ns']<=event['end_ns']<=parent['end_ns']):
                raise ValueError('synchronous runtime parent does not contain child')
    if strict and result['commands']:
        launch_ids=[e['id'] for e in events if e['name']=='metal_launch']
        if sorted(dispatched)!=launch_ids or len(dispatched)!=len(set(dispatched)):
            raise ValueError('native commands do not account for every actual Metal dispatch exactly once')
        if sum(c['ops'] for c in result['commands']) != sample['work']['launches']:
            raise ValueError('GPU command dispatches differ from executor launches')
        for field,name in [('upload_bytes','metal_write_copy'),('readback_bytes','metal_read_copy')]:
            if sum(e['bytes'] for e in events if e['name']==name)!=sample['work'][field]:
                raise ValueError(f'{name} byte count differs from executor {field}')
    return result


def summarize(sample):
    rt=sample['runtime'];events=rt['events']
    names=sorted({e['name'] for e in events})
    intervals=lambda name:[(e['start_ns'],e['end_ns']) for e in events if e['name']==name and e['end_ns'] is not None]
    categories={name:{'count':sum(e['name']==name for e in events),'union_ns':union(intervals(name)),
                      'bytes':sum(e['bytes'] for e in events if e['name']==name)} for name in names}
    per_request=[]
    for request in [s for s in sample['trace']['spans'] if s['name']=='请求（含排队）']:
        rid=request['id'];selected=[e for e in events if e['request_id']==rid]
        per_request.append({'request_id':rid,'partition':request['partition'],'events':len(selected),
            'dispatches':sum(e['name']=='metal_launch' for e in selected),
            'query_clock':'same monotonic origin; intervals are inclusive and may overlap'})
    gpu=[(c['gpu_start_ns'],c['gpu_end_ns']) for c in rt['commands'] if c['ops'] and c['gpu_start_ns'] is not None and c['gpu_end_ns'] is not None]
    queue=intervals('client_sync_queue')
    overlaps={name:overlap(queue,intervals(name)) for name in ['metal_write_copy','metal_launch','metal_initialize','metal_event_wait']}
    coverage=[]
    for host in sample['trace']['spans']:
        if host['name'] not in ['profile_pipeline_submit_ns','profile_completion_sync_ns','profile_readback_api_ns']:continue
        matching=[e for e in events if e['host_span_id']==host['id'] and e['end_ns'] is not None]
        inside=[(max(host['start_ns'],e['start_ns']),min(host['end_ns'],e['end_ns'])) for e in matching if max(host['start_ns'],e['start_ns'])<min(host['end_ns'],e['end_ns'])]
        measured=union(inside)
        coverage.append({'host_span_id':host['id'],'name':host['name'],'request_id':host['request_id'],
                         'api_duration_ns':host['end_ns']-host['start_ns'],'related_events':len(matching),
                         'observed_overlap_union_ns':measured,'unobserved_inside_api_ns':host['end_ns']-host['start_ns']-measured,
                         'interpretation':'coverage of observed intervals, including passive waits; not exclusive CPU cost'})
    return {'sample':sample['id'],'wall_ns':sample['wall_ns'],'runtime_events':len(events),'command_buffers':len(rt['commands']),
            'dispatches':sum(c['ops'] for c in rt['commands']),'gpu_work_buffer_union_ns':union(gpu),
            'callback_drain_ns':rt['callback_drain_ns'],
            'gpu_clock':rt['native_clock']['alignment'] if rt['native_clock'] else None,
            'gpu_utilization':gpu_utilization(sample,gpu) if rt['native_clock'] and rt['native_clock']['alignment']=='query_host' else None,
            'categories':categories,'requests':per_request,
            'overlap_with_sync_queue_ns':overlaps,'api_coverage':coverage,
            'limits':('GPU command buffers aligned to the query clock via CLOCK_UPTIME_RAW within uncertainty_ns; '
                      if rt['native_clock'] and rt['native_clock']['alignment']=='query_host' else 'host/GPU origins uncalibrated; no cross-domain overlap/subtraction; ')
                     +'no per-kernel GPU busy time, OS on-CPU accounting or complete latency critical-path claim'}


def attach(document, records, strict=True):
    result=copy.deepcopy(viewer.validate_timeline(document))
    if len(records)!=len(result['samples']):raise ValueError('one runtime record required per application sample')
    summaries=[]
    for i,(sample,record) in enumerate(zip(result['samples'],records)):
        sample['runtime']=normalize(record,sample,i,strict)
        summaries.append(summarize(sample))
    aligned=all(s['runtime']['native_clock'] is None or s['runtime']['native_clock']['alignment']=='query_host' for s in result['samples'])
    result['metadata']['deep_observation']=('isolated pinned-runtime probe; backend events share query Instant; '
        +('GPU command buffers aligned to the query clock' if aligned else 'GPU clock independently normalized'))
    viewer.validate_timeline(result)
    return result,summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('application',type=Path);parser.add_argument('runtime_jsonl',type=Path);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--summary',type=Path,required=True);parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    if args.out.exists() or args.summary.exists():parser.error('output paths must not already exist')
    if args.runtime_jsonl.stat().st_size>viewer.MAX_FILE_BYTES:parser.error('raw runtime journal exceeds input budget; split by process')
    records=[json.loads(line,object_pairs_hook=viewer._unique_json_object,parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f'invalid number: {v}'))) for line in args.runtime_jsonl.read_text().splitlines()]
    result,summary=attach(viewer.load_timeline(args.application),records,not args.allow_partial)
    with args.out.open('x') as f:json.dump(result,f,ensure_ascii=False)
    with args.summary.open('x') as f:json.dump(summary,f,indent=2,ensure_ascii=False)


if __name__=='__main__':main()
