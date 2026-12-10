from pathlib import Path
import subprocess,csv,json,hashlib,time,os,platform
out=Path('/private/tmp/cuberel-lingodb-stack-tpch-2026-12-10');root=Path('/Users/devilhill/Codes/cuberel')
meta=json.loads((out/'source-metadata.json').read_text());meta.update(scale=1,queries=[1,18,12],source_partitions=1,source_batch_rows=8192,warm=10,profiling='Off',order=['parent','candidate','candidate','parent','parent','candidate'],platform=platform.platform(),binary_sha256={v:hashlib.sha256((out/v).read_bytes()).hexdigest() for v in ['parent','candidate']},processes=[])
assert meta['binary_sha256']['parent']!=meta['binary_sha256']['candidate']
assert b'join keys exceed device buffer bindings' not in (out/'parent').read_bytes()
assert b'join keys exceed device buffer bindings' in (out/'candidate').read_bytes()
counts={'parent':0,'candidate':0}
for v in meta['order']:
 counts[v]+=1;name=f'{v}-{counts[v]}';command=[str(out/v),'metal','1','10','1,18,12']
 process={'name':name,'command':command,'load_before':os.getloadavg(),'started_unix':time.time()}
 with (out/f'{name}.csv').open('w') as stdout,(out/f'{name}.stderr').open('w') as stderr:
  result=subprocess.run(command,cwd=root,stdout=stdout,stderr=stderr)
 process.update(exit_code=result.returncode,load_after=os.getloadavg(),finished_unix=time.time());meta['processes'].append(process)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 assert result.returncode==0,(name,(out/f'{name}.stderr').read_text()[-4000:])
 rows=list(csv.DictReader((out/f'{name}.csv').open()));assert len(rows)==33,(name,len(rows))
 for q in ['1','18','12']:
  cases=[r for r in rows if r['query']==q]
  assert [r['sample'] for r in cases]==['first']+[f'warm{i}' for i in range(1,11)]
  if q!='1': assert all(int(r['device_joins'])>0 for r in cases)
 plans=(out/f'{name}.stderr').read_text();q1=plans.split('Q1 first physical plan:')[1].split('Q18 first physical plan:')[0]
 assert 'CubeGroupAggregateExec' in q1
 print(name,'33 CPU-oracle-validated samples',flush=True)
print('Completed6 processes /198 verified device queries.',flush=True)
