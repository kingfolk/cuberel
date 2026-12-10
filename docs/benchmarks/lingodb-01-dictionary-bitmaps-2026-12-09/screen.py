from pathlib import Path
import hashlib,json,os,subprocess,time,csv
root=Path('/Users/devilhill/Codes/cuberel'); out=Path('/private/tmp/cuberel-lingodb-01-evidence')
hashes={v:hashlib.sha256((out/v).read_bytes()).hexdigest() for v in ['parent','candidate']}
assert hashes['parent']!=hashes['candidate'],hashes
meta={'parent':'2bd204e7dcf04cca03bcf4119d9389759dc36ae9','candidate':'8a07a09','binary_sha256':hashes,'harness_sha256':hashlib.sha256((root/'examples/bench_dictionary_predicates.rs').read_bytes()).hexdigest(),'rows':1048576,'warm':10,'order':['parent','candidate','candidate','parent','parent','candidate'],'processes':[]}
counts={'parent':0,'candidate':0}
for variant in meta['order']:
    counts[variant]+=1; name=f'{variant}-{counts[variant]}'
    command=[str(out/variant),'metal','1048576','10']
    record={'name':name,'command':command,'load_before':os.getloadavg(),'started_unix':time.time()}
    with (out/f'{name}.csv').open('w') as stdout,(out/f'{name}.stderr').open('w') as stderr:
        result=subprocess.run(command,cwd=root,stdout=stdout,stderr=stderr)
    record.update(exit_code=result.returncode,load_after=os.getloadavg(),finished_unix=time.time())
    meta['processes'].append(record)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    assert result.returncode==0,(name,(out/f'{name}.stderr').read_text()[-3000:])
    rows=list(csv.DictReader((out/f'{name}.csv').open()))
    assert len(rows)==22,(name,len(rows))
    assert {r['case'] for r in rows}=={'range','dispersed'}
    for case in ['range','dispersed']:
        assert [r['sample'] for r in rows if r['case']==case]==['first']+[f'warm{i}' for i in range(1,11)]
    print(name,'validated 22 samples',flush=True)
print('Completed 6 processes / 132 verified samples:',out,flush=True)
