import csv,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EXE=Path('/private/tmp/cuberel-runtime-stock/release/examples/bench_ceiling_sql')
STOCK=Path('/Users/devilhill/Codes/cuberel/target/performance-baselines/sql-bitmap-validity-2026-11-30/candidate-sql-acceptance')
def call(name,args,env=None):
    print(name,flush=True)
    t=time.time()
    with (ROOT/(name+'.csv')).open('w') as out,(ROOT/(name+'.log')).open('w') as err:
        cp=subprocess.run([str(a) for a in args],stdout=out,stderr=err,env=env)
    with (ROOT/'commands.jsonl').open('a') as f:
        f.write(json.dumps(dict(name=name,args=[str(a) for a in args],exit=cp.returncode,elapsed=time.time()-t))+'\n')
    if cp.returncode:
        print((ROOT/(name+'.log')).read_text()[-3000:]);raise SystemExit(cp.returncode)
def main():
    env=os.environ.copy();env['CEILING_DYLIB']=str(ROOT/'libceiling.dylib')
    suite=sys.argv[1]
    if suite=='correctness':
        for n in [0,1,3,31,32,33,255,256,257,65539,1048579]:
            for pattern in range(6):
                call(f'check-{n}-{pattern}',[ROOT/'ceiling',n,1,128,pattern])
        for n in [0,1,33,65539,1048576]:
            for null in [0,20,100]:
                call(f'integrated-check-{n}-{null}',[EXE,'native',n,262144,1,null],env)
    elif suite=='integrated':
        for repeat in range(5):
            cases=[(1048576,262144,20),(8388608,262144,20),(1048576,65536,20),(1048576,1048576,20),(8388608,1048576,20),(1048576,262144,0),(65536,65536,20)]
            if repeat%2:cases.reverse()
            for n,b,null in cases:
                modes=['datafusion','stock','native','native_chunk256k','native_chunk1m'];modes=modes[repeat%5:]+modes[:repeat%5]
                for mode in modes:
                    env['CEILING_CHUNK_ROWS']={'native_chunk256k':'262144','native_chunk1m':'1048576'}.get(mode,'0')
                    call(f'integrated-r{repeat}-{n}-{b}-{null}-{mode}',[EXE,mode,n,b,30,null],env)
    elif suite=='native':
        for repeat in range(5):
            ns=[8192,65536,1048576,8388608]
            if repeat%2:ns.reverse()
            for n in ns:call(f'native-r{repeat}-{n}',[ROOT/'ceiling',n,31,128,0])
    elif suite=='tune':
        for n in [1048576,8388608]:
            for groups in [32,64,128,256,512]:call(f'tune-{n}-{groups}',[ROOT/'ceiling',n,15,groups,0])
    elif suite=='original':
        for repeat in range(3):
            for n,b in [(1048576,262144),(8388608,262144),(1048576,1048576),(8388608,1048576)]:
                for mode in (['datafusion','metal'] if repeat%2==0 else ['metal','datafusion']):
                    args=[STOCK,mode,'sql','aggregate',n,50,20,1,1,20,b]
                    if mode=='metal':args+=['batched']
                    args+=['--shared-host-bytes',536870912,'--shared-device-bytes',268435456]
                    call(f'original-r{repeat}-{n}-{b}-{mode}',args)
    else:raise ValueError(suite)
main()
