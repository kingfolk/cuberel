import csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parent
def quantile(xs,q):
    a=sorted(xs);return a[max(0,math.ceil(len(a)*q)-1)]
process=[]
for path in sorted(root.glob('integrated-r*.csv')):
    rows=list(csv.DictReader(path.open()));warm=[r for r in rows if int(r['sample'])>0]
    if len(warm)!=30:raise ValueError((path,len(warm)))
    first=rows[0];entry={'file':path.name,**{k:first[k] for k in ['mode','rows','batch','nulls']}}
    entry['first_ms']=float(first['total_ms']);entry['p95_ms']=quantile([float(r['total_ms']) for r in warm],.95)
    for key in ['prepare_ms','execute_ms','total_ms','native_wall_ms','copy_ms','gpu_ms']:
        entry[key]=quantile([float(r[key]) for r in warm],.5)
    for key in ['launches','upload_bytes','readback_bytes']:
        vals={int(r[key]) for r in warm};assert len(vals)==1,(path,key,vals);entry[key]=vals.pop()
    process.append(entry)
groups=defaultdict(list)
for p in process:groups[(p['rows'],p['batch'],p['nulls'],p['mode'])].append(p)
summary=[]
for key,ps in sorted(groups.items()):
    if len(ps)!=5:raise ValueError((key,len(ps)))
    s={'rows':int(key[0]),'batch':int(key[1]),'nulls':int(key[2]),'mode':key[3],'processes':len(ps)}
    for field in ['prepare_ms','execute_ms','total_ms','native_wall_ms','copy_ms','gpu_ms','p95_ms','first_ms']:
        vs=[p[field] for p in ps];s[field]=statistics.median(vs);s[field+'_range']=[min(vs),max(vs)]
    for field in ['launches','upload_bytes','readback_bytes']:s[field]=ps[0][field]
    summary.append(s)
(root/'integrated-process-summary.json').write_text(json.dumps(process,indent=2)+'\n')
(root/'integrated-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('rows,batch,nulls,mode,total_ms,execute_ms,prepare_ms,total_p50_min,total_p50_max,copy_ms,gpu_ms')
for s in summary:print(','.join(str(s[k]) if k!='total_ms_range' else str(s[k]) for k in ['rows','batch','nulls','mode','total_ms','execute_ms','prepare_ms'])+f",{s['total_ms_range'][0]},{s['total_ms_range'][1]},{s['copy_ms']},{s['gpu_ms']}")
