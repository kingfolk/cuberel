from pathlib import Path
import subprocess,hashlib,json,time,os,platform,csv
out=Path('/private/tmp/cuberel-lingodb-05-evidence');root=Path('/Users/devilhill/Codes/cuberel')
meta={'parent':'85ee77c','candidate':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'rows':262144,'warm':10,'cases':['wide','i32'],'profiling':'Off','order':['parent','candidate','candidate','parent','parent','candidate'],'platform':platform.platform(),'harness_sha256':hashlib.sha256((root/'examples/bench_join_hash.rs').read_bytes()).hexdigest(),'binary_sha256':{v:hashlib.sha256((out/v).read_bytes()).hexdigest() for v in ['parent','candidate']},'processes':[]}
assert meta['binary_sha256']['parent']!=meta['binary_sha256']['candidate']
assert b'join keys exceed device buffer bindings' not in (out/'parent').read_bytes()
assert b'join keys exceed device buffer bindings' in (out/'candidate').read_bytes()
counts={'parent':0,'candidate':0}
for v in meta['order']:
 counts[v]+=1;name=f'{v}-{counts[v]}'
 cmd=[str(out/v),'metal','262144','10']
 p={'name':name,'command':cmd,'load_before':os.getloadavg(),'started_unix':time.time()}
 with (out/f'{name}.csv').open('w') as stdout,(out/f'{name}.stderr').open('w') as stderr:
  r=subprocess.run(cmd,cwd=root,stdout=stdout,stderr=stderr)
 p.update(exit_code=r.returncode,load_after=os.getloadavg(),finished_unix=time.time());meta['processes'].append(p)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 assert r.returncode==0,(name,(out/f'{name}.stderr').read_text())
 rows=list(csv.DictReader((out/f'{name}.csv').open()));assert len(rows)==22
 for case in ['wide','i32']:
  cases=[r for r in rows if r['case']==case]
  assert [r['sample'] for r in cases]==['first']+[f'warm{i}' for i in range(1,11)]
 print(name,'22 oracle-validated samples',flush=True)
print('Completed 132 samples in6 processes.',flush=True)
