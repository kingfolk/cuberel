import copy
import unittest
import import_trace as importer


def fixture():
    def span(i,parent,name,start,end,req=None):
        return dict(id=i,parent_id=parent,name=name,start_ns=start,end_ns=end,thread='async',partition=None if req is None else 0,request_id=req,fragment=None if req is None else 'root')
    spans=[span(0,None,'完整查询：准备＋执行',0,20_000),span(1,0,'准备',0,2000),span(2,0,'执行',2000,20_000),
           span(3,2,'请求（含排队）',3000,19_000,3),span(4,3,'profile_pipeline_submit_ns',3000,6000,3),
           span(5,3,'profile_completion_sync_ns',6000,10_000,3),span(6,3,'profile_readback_api_ns',10_000,14_000,3)]
    sample=dict(id='on',phase='warm',mode='on',wall_ns=20_000,work=dict(launches=1,upload_bytes=4,readback_bytes=4),trace=dict(query_id=1,clock='monotonic_host_ns',spans=spans,sealed=True,dropped=0,open_spans=0,containment_violations=0))
    events=[]
    def event(name,start,end,host=4,parent=None,related=None,kind='scope',thread='T2',nbytes=0):
        events.append(dict(id=len(events),parent_id=parent,related_event_id=related,name=name,detail=None,kind=kind,start_ns=start,end_ns=end,thread=thread,end_thread=thread,bytes=nbytes,query_id=1,request_id=3,host_span_id=host,partition=0))
    event('client_launch_enqueue',4000,4300,thread='T1')
    event('client_launch_queue',4100,4600,related=0,kind='queue',thread='T1');events[-1]['end_thread']='T2'
    event('server_launch_task',4700,8000,related=0)
    event('metal_launch',4800,7900,parent=2);events[-1]['detail']='actual kernel identity'
    event('metal_write_copy',3200,3500,nbytes=4)
    event('metal_read_copy',11_000,11_500,host=6,nbytes=4)
    event('client_sync_queue',6100,6500,host=5,kind='queue',thread='T1')
    def link(e):
        v=events[e]
        return dict(context={k:v[k] for k in ['query_id','request_id','host_span_id','partition']},event_id=e)
    # Intentionally above JavaScript's exact range: normalize with Python integers.
    native=10**17
    commands=[dict(id=0,ops=1,cause=link(2),dispatches=[link(3)],registered_ns=7800,callback_ns=18_000,completed=True,
                   gpu_start_ns=native+55,gpu_end_ns=native+155,cpu_schedule_start_ns=native-400,cpu_schedule_end_ns=native-300)]
    record=dict(version=1,sample=0,query_id=1,clock='query_host_ns',dropped=0,active=0,pending=0,callback_drain_ns=50,events=events,commands=commands)
    return sample,record


class ImportTests(unittest.TestCase):
    def test_real_clock_lineage_and_native_integer_normalization(self):
        sample,raw=fixture();before=copy.deepcopy(raw)
        value=importer.normalize(raw,sample,0)
        self.assertEqual(raw,before,'raw records must remain unchanged')
        self.assertEqual(value['native_clock']['origin_ns'],str(10**17+55))
        self.assertEqual(value['commands'][0]['gpu_start_ns'],0)
        self.assertEqual(value['commands'][0]['gpu_end_ns'],100)
        self.assertEqual(value['commands'][0]['cpu_schedule_duration_ns'],100)
        # Async server work is allowed to outlive its caller interval.
        self.assertGreater(value['events'][2]['end_ns'],sample['trace']['spans'][4]['end_ns'])
        summary=importer.summarize({**sample,'runtime':value})
        self.assertEqual(summary['gpu_work_buffer_union_ns'],100)
        self.assertEqual(summary['overlap_with_sync_queue_ns']['metal_launch'],400)
        self.assertEqual(summary['api_coverage'][0]['unobserved_inside_api_ns'],800)

    def test_rejects_incomplete_identity_refs_work_and_native_failures(self):
        base,original=fixture()
        def mutations():
            r=copy.deepcopy(original);r['query_id']=2;yield r
            r=copy.deepcopy(original);r['events'][0]['request_id']=None;yield r
            r=copy.deepcopy(original);r['events'][0]['host_span_id']=999;yield r
            r=copy.deepcopy(original);r['events'][1]['parent_id']=0;yield r
            r=copy.deepcopy(original);r['events'][0]['end_ns']=None;r['active']=1;yield r
            r=copy.deepcopy(original);r['dropped']=1;yield r
            r=copy.deepcopy(original);r['commands'][0]['completed']=False;yield r
            r=copy.deepcopy(original);r['commands'][0]['gpu_start_ns']=None;yield r
            r=copy.deepcopy(original);r['commands'][0]['gpu_end_ns']=1;yield r
            r=copy.deepcopy(original);r['commands'][0]['callback_ns']=1;yield r
            r=copy.deepcopy(original);r['events'][4]['bytes']=5;yield r
            r=copy.deepcopy(original);r['commands'][0]['dispatches']=[];yield r
        for raw in mutations():
            with self.subTest(raw=str(raw)[:80]),self.assertRaises(ValueError):importer.normalize(raw,base,0)

    def test_partial_command_never_invents_a_missing_endpoint(self):
        sample,raw=fixture()
        command=raw['commands'][0]
        command['gpu_end_ns']=None;command['callback_ns']=None;command['completed']=False;raw['pending']=1
        value=importer.normalize(raw,sample,0,strict=False)
        self.assertIsNone(value['commands'][0]['gpu_start_ns'])
        self.assertIsNone(value['commands'][0]['gpu_end_ns'])
        self.assertIsNotNone(raw['commands'][0]['gpu_start_ns'],'raw single endpoint is preserved')
        self.assertEqual(value['pending'],1)

    def test_union_and_overlap_do_not_double_count(self):
        self.assertEqual(importer.union([(0,10),(2,8),(8,20)]),20)
        self.assertEqual(importer.overlap([(0,10),(2,8)],[(5,15)]),5)
        sample,record=fixture()
        with self.assertRaisesRegex(ValueError,'one runtime record'):
            importer.attach({'format':'cuberel-timeline-v1','metadata':{},'samples':[sample]},[])


if __name__=='__main__':unittest.main()
