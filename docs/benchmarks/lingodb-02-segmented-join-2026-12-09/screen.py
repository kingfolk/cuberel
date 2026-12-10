from pathlib import Path
import csv,hashlib,json,os,subprocess,time
root=Path('/Users/devilhill/Codes/cuberel');out=Path('/private/tmp/cuberel-lingodb-02-evidence')
meta={'parent':'e9c639c09b8106bf0c73053a96079786f87f00cb','candidate':'b1f9cb4ddf444c9d8a8a623a7b648ae24d7ec246','scale':1,'queries':[18,12],'warm':10,'profiling':'Off','order':['parent','candidate','candidate','parent','parent','candidate'],'binary_sha256':{v:hashlib.sha256((out/v).read_bytes()).hexdigest() for v in ['parent','candidate']},'harness_sha256':hashlib.sha256((root/'examples/bench_join_payload.rs').read_bytes()).hexdigest(),'processes':[]}
assert meta['binary_sha256']['parent']!=meta['binary_sha256']['candidate']
assert b'join build batch schema changed' not in (out/'parent').read_bytes()
assert b'join build batch schema changed' in (out/'candidate').read_bytes()
counts={'parent':0,'candidate':0}
for variant in meta['order']:
 counts[variant]+=1;name=f'{variant}-{counts[variant]}'
 command=[str(out/variant),'metal','1','10','18,12']
 row={'name':name,'command':command,'load_before':os.getloadavg(),'started_unix':time.time()}
 with (out/f'{name}.csv').open('w') as stdout,(out/f'{name}.stderr').open('w') as stderr:
  result=subprocess.run(command,cwd=root,stdout=stdout,stderr=stderr)
 row.update(exit_code=result.returncode,load_after=os.getloadavg(),finished_unix=time.time());meta['processes'].append(row)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 assert result.returncode==0,(name,(out/f'{name}.stderr').read_text()[-3000:])
 rows=list(csv.DictReader((out/f'{name}.csv').open()));assert len(rows)==22,(name,len(rows))
 for query in ['18','12']:
  cases=[r for r in rows if r['query']==query]
  assert [r['sample'] for r in cases]==['first']+[f'warm{i}' for i in range(1,11)]
  assert all(int(r['device_joins'])>0 for r in cases)
 print(name,'validated 22 samples',flush=True)
print('Completed 6 processes / 132 validated device queries.',flush=True)
