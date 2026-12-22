#!/usr/bin/env python3
"""Cuberel, DataFusion, DuckDB and gpudb on TPC-H from the same in-memory rows.

The method is in docs/experiments/benchmark-method.md. In short:

* Every engine starts from the same projected rows, exported once from the
  TPC-H DuckDB database to Arrow IPC and loaded before timing starts.
* One process per (engine, query, round). Each process runs the base query
  twice, then each of the two literal variants twice:
  base, base, v1, v1, v2, v2.
  Run 1 of the base query is the first query after load, run 2 an exact
  repeat; run 1 of a variant is the first run after a literal change.
* DataFusion is timed inside the Cuberel process on the same input. DuckDB and
  gpudb get as many threads as DataFusion gets partitions.
* Every result is checked against plain DuckDB on the database file.

Environment: CUBEREL_BENCH_HOME (default ~/Library/Caches/cuberel-bench) holds
venv/ (duckdb 1.5.5, duckdb-gpudb 0.7.5, pyarrow) and data/sf{N}.duckdb.

    bench.py run OUT --sf 10 [--threads 8] [--rounds 5] [--queries 1-22]
                     [--engines cuberel,duckdb,gpudb-bg,gpudb-eager]
                     [--engine-rounds gpudb-eager=3] [--binary PATH]
    bench.py attrib OUT --sf 10 [--threads 8] [--queries ...]
    bench.py kernels OUT --sf 10 [--threads 8] [--rounds 3] [--runs 8] [--micro sum,...]
    bench.py summarize OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics as st
import subprocess
import sys
import time
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get('CUBEREL_BENCH_HOME', Path.home() / 'Library/Caches/cuberel-bench'))
PYTHON = HOME / 'venv/bin/python'
TABLES = ('region', 'nation', 'part', 'supplier', 'partsupp', 'customer', 'orders', 'lineitem')
SEQ = (0, 0, 1, 1, 2, 2)
ENGINES = ('cuberel', 'duckdb', 'gpudb-bg', 'gpudb-eager')
# The cache configuration accepted in G41: Cuberel's normal repeat-query setup.
CUBEREL_ENV = dict(TPCH_INPUT_CACHE_MIB='512', TPCH_BUILD_CACHE_MIB='128',
                   TPCH_RESULT_CACHE_MIB='256', TPCH_COMPACT_RESULTS='1')
TIMEOUT = 1800


def db(sf):
    return HOME / 'data' / f'sf{sf}.duckdb'


def sql(q, v):
    path = (REPO / f'benchmarks/tpch/q{q:02}.sql' if v == 0
            else REPO / f'benchmarks/tpch/variants/q{q:02}-{v}.sql')
    return path.read_text().strip().rstrip(';')


def queries_arg(text):
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


# ---------------------------------------------------------------- inputs


def export(sf, q):
    """Project the columns the base query and its variants name, 8192-row batches."""
    return export_sql(sf, f'q{q:02}', [sql(q, v) for v in (0, 1, 2)])


def export_sql(sf, name, texts):
    dest = HOME / 'ipc' / f'sf{sf}' / name
    if (dest / 'done').exists():
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    words = set()
    for text in texts:
        words.update(re.findall(r'[a-z0-9_]+', text.lower()))
    script = f'''
import duckdb, pyarrow as pa
con = duckdb.connect({str(db(sf))!r}, read_only=True)
con.execute("SET threads=1")
con.execute("SET enable_progress_bar=false")
for table in {TABLES!r}:
    fields = [r[0] for r in con.execute(f"describe {{table}}").fetchall() if r[0] in {sorted(words)!r}]
    if not fields:
        continue
    reader = con.execute(f"select {{','.join(fields)}} from {{table}}").to_arrow_reader(8192)
    with pa.ipc.new_file({str(dest)!r} + f"/{{table}}.arrow", reader.schema) as w:
        for batch in reader:
            w.write_batch(batch)
'''
    subprocess.run([str(PYTHON), '-I', '-c', script], check=True)
    (dest / 'done').write_text('')
    return dest


def reference_sql(sf, name, text):
    path = HOME / 'ref' / f'sf{sf}' / f'{name}.json'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        script = f'''
import duckdb, json
con = duckdb.connect({str(db(sf))!r}, read_only=True)
con.execute("SET enable_progress_bar=false")
rows = con.execute({text!r}).fetchall()
open({str(path)!r}, "w").write(json.dumps(rows, default=str))
'''
        subprocess.run([str(PYTHON), '-I', '-c', script], check=True)
    return path


def references(sf, queries):
    """Plain DuckDB on the database file: the answer every engine is checked against."""
    dest = HOME / 'ref' / f'sf{sf}'
    dest.mkdir(parents=True, exist_ok=True)
    todo = [(q, v) for q in queries for v in (0, 1, 2) if not (dest / f'q{q:02}-{v}.json').exists()]
    if not todo:
        return dest
    script = f'''
import duckdb, json
con = duckdb.connect({str(db(sf))!r}, read_only=True)
con.execute("SET enable_progress_bar=false")
for q, v, text in {[(q, v, sql(q, v)) for q, v in todo]!r}:
    rows = con.execute(text).fetchall()
    open({str(dest)!r} + f"/q{{q:02}}-{{v}}.json", "w").write(json.dumps(rows, default=str))
'''
    subprocess.run([str(PYTHON), '-I', '-c', script], check=True)
    return dest


# ---------------------------------------------------------------- checking


def cell(x):
    if x is None:
        return None
    if isinstance(x, (int, float, Decimal)) and not isinstance(x, bool):
        return float(x)
    s = str(x)
    try:
        return float(Decimal(s))
    except (InvalidOperation, ValueError):
        return s


def same(a, b):
    a, b = cell(a), cell(b)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-4)
    return a == b


def compare(ref, rows):
    """'ordered', 'multiset', or what failed."""
    if len(ref) != len(rows):
        return 'count'
    if any(len(x) != len(y) for x, y in zip(ref, rows)):
        return 'width'
    if all(all(map(same, x, y)) for x, y in zip(ref, rows)):
        return 'ordered'

    def key(r):
        return tuple(('%.6g' % c) if isinstance(c, float) else str(c) for c in map(cell, r))
    if all(all(map(same, x, y)) for x, y in zip(sorted(ref, key=key), sorted(rows, key=key))):
        return 'multiset'
    return 'values'


def correct(match):
    return match in ('ordered', 'multiset')


def cuberel_rows(path):
    return parse_cuberel_rows(json.loads(path.read_text()))


def parse_cuberel_rows(lines):
    width = lines[0].count('|') + 1
    rows = [line.split('|') for line in lines[1:]]
    return rows if all(len(r) == width for r in rows) else None


# ---------------------------------------------------------------- engines


def footprint(text):
    m = re.search(r'^\s*(\d+)\s+peak memory footprint$', text, re.M)
    return int(m[1]) if m else None


def layout_pad(name):
    """Padding for the environment, by process name (query and round).

    The environment's size moves the process's initial stack. At SF10 one
    binary planned Q22 in 57 ms instead of 32 ms only with 88-96 bytes more
    environment, which the benchmark's output path happened to supply
    (docs/roadmap-2026-12.md, phase 2). Varying the padding by round spreads
    such layout effects over the rounds instead of fixing one per binary;
    the baseline and the candidate of a round get the same padding.
    """
    return 'x' * (zlib.crc32(name.encode()) % 256 * 16)


def run_cuberel(proc_dir, sf, threads, binary, seq, ipc, refs, env_extra=None, extra=()):
    """`seq`: [(q, variant)]; `refs`: {(q, variant): reference file}."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('TPCH_')}
    env.update(TPCH_IPC_DIR=str(ipc), TPCH_RESULTS_DIR=str(proc_dir))
    # Until phase 0 of docs/experiments/roadmap-2026-12.md, Q7, Q12 and Q19 with 8
    # partitions failed at the 512 MiB default host limit. They now run, with
    # fewer device nodes; 1024 MiB keeps runs comparable with 2026-12-16.
    env['TPCH_HOST_MIB'] = '1024'
    if sf >= 10:
        env['TPCH_DEVICE_MIB'] = '1024'
        # SF10 tables and their compression fill a 16 GB machine's memory:
        # Q19 on DataFusion takes 0.5-0.9 s for about 13 s after loading, then
        # 0.2 s. A faster first run would move the changed-literal runs into
        # that time (docs/roadmap-2026-12.md, phase 4 item 3).
        env['TPCH_SETTLE_S'] = '10'
    env.update(env_extra if env_extra is not None else
               dict(CUBEREL_ENV, TPCH_VARIANT_DIR=str(REPO / 'benchmarks/tpch/variants')))
    env['CUBEREL_BENCH_PAD'] = layout_pad(proc_dir.name)
    order = ','.join(f'{q}.{v}' if v else str(q) for q, v in seq)
    args = ['/usr/bin/time', '-l', str(binary), 'metal', str(sf), str(threads), order,
            '--sequence', *extra]
    with (proc_dir / 'out').open('x') as out, (proc_dir / 'err').open('x') as err:
        code = subprocess.run(args, cwd=REPO, env=env, stdout=out, stderr=err,
                              timeout=TIMEOUT).returncode
    text = (proc_dir / 'err').read_text()
    load = re.search(r'loaded IPC SF \S+ in (\d+) ms', text)
    records = []
    for line in text.splitlines():
        if not line.startswith('sample '):
            continue
        s = json.loads(line[7:])
        q, v, run = s['q'], s['variant'], s['run']
        name = f'q{q:02}-{run}.json' if v == 0 else f'q{q:02}v{v}-{run}.json'
        rows = cuberel_rows(proc_dir / name) if (proc_dir / name).exists() else None
        match = compare(json.loads(refs[q, v].read_text()), rows) if rows is not None else 'missing'
        base = dict(q=q, variant=v, run=run, sf=sf, threads=threads)
        # DataFusion ran first in the same process and Cuberel's result matched it ('ok').
        records.append(dict(base, engine='datafusion', ms=s['cpu_ms'], plan_ms=s['cpu_plan_ms'],
                            correct=s['ok'] and correct(match), match=match))
        records.append(dict(base, engine='cuberel', ms=s['adapter_ms'], plan_ms=s['adapter_plan_ms'],
                            correct=s['ok'] and correct(match), match=match, ok=s['ok'],
                            hits=s['hits'], peak_device=s['peak_device'],
                            misses=s.get('misses'), cache_bytes=s.get('cache_bytes')))
    proc = dict(exit=code, samples=len(records) // 2, load_ms=int(load[1]) if load else None,
                peak_memory=footprint(text))
    return records, proc


CHILD = r'''
import json, re, sys, time
from pathlib import Path
import pyarrow as pa
engine, threads, ipc, seq = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4])
if engine == 'duckdb':
    import duckdb
    con = raw = duckdb.connect(':memory:', config={'threads': threads})
else:
    import gpudb
    if engine == 'gpudb-force':   # kernel layer: GPU wherever gpudb can, no row floor
        con = gpudb.connect(':memory:', config={'threads': threads}, residency='eager',
                            thresholds=False, floor_rows=0)
    else:
        con = gpudb.connect(':memory:', config={'threads': threads},
                            residency='eager' if engine == 'gpudb-eager' else 'background')
    raw = con._raw
raw.execute('SET enable_progress_bar=false')
start = time.perf_counter()
for f in sorted(ipc.glob('*.arrow')):
    with pa.memory_map(str(f)) as source:
        table = pa.ipc.open_file(source).read_all()
    raw.register('src', table)
    con.execute(f'CREATE TABLE {f.stem} AS SELECT * FROM src')
    raw.unregister('src')
    del table
print(json.dumps({'load_ms': (time.perf_counter() - start) * 1e3}), flush=True)
runs, last_stats = {}, None
for q, v, text in seq:
    runs[q, v] = runs.get((q, v), 0) + 1
    start = time.perf_counter_ns()
    rows = con.execute(text).fetchall()
    ms = (time.perf_counter_ns() - start) / 1e6
    rec = {'q': q, 'variant': v, 'run': runs[q, v], 'ms': ms,
           'rows': json.loads(json.dumps(rows, default=str))}
    if engine != 'duckdb':
        lr = con.last_rewrite()
        stats = raw.execute('select gpu_last_stats()').fetchone()[0]
        tag = lr.get('tag') or ''
        kernel = re.search(r'kernel_ms=([\d.]+)', stats)
        rec.update(tag=tag, rewritten=bool(lr.get('rewritten')), fallback=bool(lr.get('fallback')),
                   reason=lr.get('reason', ''), detail=lr.get('detail', ''),
                   path=('join_upload' if ':joinu-' in tag else 'join_device' if ':join-' in tag
                         else 'single_table' if lr.get('rewritten') else 'native'),
                   stats=stats if stats != last_stats else '',
                   kernel_ms=float(kernel[1]) if kernel and stats != last_stats else None,
                   resident_bytes=con.memory().get('bytes'))
        last_stats = stats
    print(json.dumps(rec, default=str), flush=True)
'''


def run_child(proc_dir, engine, sf, threads, items, ipc, refs):
    """`items`: [(q, variant, sql)]; `refs`: {(q, variant): reference file}."""
    args = ['/usr/bin/time', '-l', str(PYTHON), '-I', '-c', CHILD, engine, str(threads),
            str(ipc), json.dumps(items)]
    with (proc_dir / 'out').open('x') as out, (proc_dir / 'err').open('x') as err:
        try:
            code = subprocess.run(args, cwd=REPO, stdout=out, stderr=err, timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
    records, load = [], None
    for line in (proc_dir / 'out').read_text().splitlines():
        if not line.startswith('{'):
            continue
        r = json.loads(line)
        if 'load_ms' in r:
            load = r['load_ms']
            continue
        rows = r.pop('rows')
        r['match'] = compare(json.loads(refs[r['q'], r['variant']].read_text()), rows)
        r.update(engine=engine, sf=sf, threads=threads, correct=correct(r['match']))
        records.append(r)
    proc = dict(exit=code, samples=len(records), load_ms=load,
                peak_memory=footprint((proc_dir / 'err').read_text()))
    return records, proc


# ---------------------------------------------------------------- run


def meta(out, args, binary, *, cuberel_env=CUBEREL_ENV):
    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO).stdout.strip()
        except OSError:
            return ''
    versions = subprocess.run([str(PYTHON), '-I', '-c',
                               'import duckdb,gpudb,pyarrow;print(duckdb.__version__,gpudb.__version__,pyarrow.__version__)'],
                              capture_output=True, text=True).stdout.split()
    info = dict(args=vars(args), commit=sh('git', 'rev-parse', 'HEAD'),
                dirty=bool(sh('git', 'status', '--porcelain', '--untracked-files=no')),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                duckdb=versions[0] if versions else None, gpudb=versions[1] if len(versions) > 1 else None,
                pyarrow=versions[2] if len(versions) > 2 else None,
                machine=sh('sysctl', '-n', 'machdep.cpu.brand_string'),
                cores=sh('sysctl', '-n', 'hw.perflevel0.physicalcpu', 'hw.perflevel1.physicalcpu').split(),
                memory=sh('sysctl', '-n', 'hw.memsize'), macos=platform.mac_ver()[0],
                started=time.ctime(), load=os.getloadavg(), cuberel_env=cuberel_env)
    (out / 'meta.json').write_text(json.dumps(info, indent=1, default=str))


def append(out, rec):
    with (out / 'raw.jsonl').open('a') as f:
        f.write(json.dumps(rec, default=str) + '\n')


def cmd_run(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    binary = out / 'tpch'
    if not binary.exists():
        shutil.copy2(args.binary, binary)          # frozen: rebuilding the repo mid-run changes nothing
    queries = queries_arg(args.queries)
    engines = args.engines.split(',')
    rounds = {e: args.rounds for e in engines}
    for item in filter(None, args.engine_rounds.split(',')):
        e, n = item.split('=')
        rounds[e] = int(n)
    meta(out, args, binary)
    print('load average', os.getloadavg(), flush=True)
    cuberel_env = dict(CUBEREL_ENV, TPCH_VARIANT_DIR=str(REPO / 'benchmarks/tpch/variants'))
    cuberel_env.update(item.split('=', 1) for item in args.cuberel_env.split(',') if item)
    ref = references(args.sf, queries)
    for q in queries:
        export(args.sf, q)
    done = set()
    if (out / 'raw.jsonl').exists():
        done = {(r['engine'], r['q'], r['round']) for r in map(json.loads, (out / 'raw.jsonl').open())
                if r.get('kind') == 'process'}
    for rnd in range(max(rounds.values())):
        for q in queries:
            k = (rnd + q) % len(engines)
            for engine in engines[k:] + engines[:k]:     # rotate who goes first
                if rnd >= rounds[engine] or (engine, q, rnd) in done:
                    continue
                proc_dir = out / f'sf{args.sf}' / f'{engine}-q{q:02}-r{rnd}'
                shutil.rmtree(proc_dir, ignore_errors=True)
                proc_dir.mkdir(parents=True)
                started = time.time()
                refs = {(q, v): ref / f'q{q:02}-{v}.json' for v in (0, 1, 2)}
                if engine == 'cuberel':
                    recs, proc = run_cuberel(proc_dir, args.sf, args.threads, binary,
                                             [(q, v) for v in SEQ], export(args.sf, q), refs,
                                             env_extra=cuberel_env,
                                             extra=('--project-inputs', *args.cuberel_flags.split()))
                else:
                    recs, proc = run_child(proc_dir, engine, args.sf, args.threads,
                                           [(q, v, sql(q, v)) for v in SEQ], export(args.sf, q), refs)
                for r in recs:
                    append(out, dict(r, round=rnd))
                bad = sum(not r['correct'] for r in recs)
                append(out, dict(proc, kind='process', engine=engine, q=q, round=rnd, sf=args.sf,
                                 threads=args.threads, bad=bad, seconds=time.time() - started))
                print(f'r{rnd} q{q:02} {engine:12} exit {proc["exit"]} samples {proc["samples"]} '
                      f'bad {bad} {time.time() - started:.0f}s', flush=True)


# ---------------------------------------------------------------- attribution

UNITS = {'': 1, 'K': 1e3, 'M': 1e6, 'B': 1e9, 'G': 1e9}
TIME_UNITS = {'ns': 1e-6, 'µs': 1e-3, 'us': 1e-3, 'ms': 1.0, 's': 1e3}


def count(text):
    m = re.fullmatch(r'([\d.]+)\s*([KMBG]?)', text.strip())
    return float(m[1]) * UNITS[m[2]] if m else 0.0


def duration_ms(text):
    m = re.fullmatch(r'([\d.]+)(ns|µs|us|ms|s)', text.strip())
    return float(m[1]) * TIME_UNITS[m[2]] if m else 0.0


ATTRIB = ('profile_device_window_ns', 'profile_runtime_upload_ns', 'profile_runtime_allocate_ns',
          'profile_pipeline_prepare_ns', 'profile_pipeline_submit_ns', 'profile_completion_sync_ns',
          'profile_readback_api_ns', 'profile_value_encode_ns', 'profile_validity_encode_ns')


def parse_metrics(text):
    """One dict per 'QN metrics:' block: device counters summed over Cube nodes (ms),
    elapsed_compute summed over CPU nodes (ms, CPU time across partitions)."""
    blocks, cur = [], None
    for line in text.splitlines():
        if re.match(r'^Q\d+ metrics:', line):
            cur = dict.fromkeys(ATTRIB, 0.0) | {'cpu_compute_ms': 0.0, 'cube_nodes': 0, 'cpu_nodes': 0}
            blocks.append(cur)
            continue
        if cur is None or 'metrics=[' not in line:
            continue
        name = line.strip().split(':', 1)[0]
        metrics = line[line.index('metrics=[') + 9:]
        if name.startswith('Cube'):
            cur['cube_nodes'] += 1
            for key in ATTRIB:
                m = re.search(key + r'=([^,\]]+)', metrics)
                if m:
                    cur[key] += count(m[1]) / 1e6
        else:
            cur['cpu_nodes'] += 1
            m = re.search(r'elapsed_compute=([^,\]]+)', metrics)
            if m:
                cur['cpu_compute_ms'] += duration_ms(m[1])
    return blocks


def cmd_attrib(args):
    """Cuberel with host profiling, one process per query: where the time goes.

    Host scopes add no device synchronization. Device profiling opens one device
    window per request and inflates operators that issue thousands of requests
    (a global SUM over SF10 lineitem: 31 ms becomes 2.7 s), so it is opt-in.
    """
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    binary = out / 'tpch'
    if not binary.exists():
        shutil.copy2(args.binary, binary)
    queries = queries_arg(args.queries)
    ref = references(args.sf, queries)
    for q in queries:
        proc_dir = out / f'sf{args.sf}' / f'attrib-q{q:02}'
        shutil.rmtree(proc_dir, ignore_errors=True)
        proc_dir.mkdir(parents=True)
        refs = {(q, v): ref / f'q{q:02}-{v}.json' for v in (0, 1, 2)}
        recs, proc = run_cuberel(proc_dir, args.sf, args.threads, binary, [(q, v) for v in SEQ],
                                 export(args.sf, q), refs,
                                 extra=('--project-inputs', '--metrics',
                                        '--profiling-device' if args.device else '--profiling-host'))
        blocks = parse_metrics((proc_dir / 'err').read_text())
        cub = [r for r in recs if r['engine'] == 'cuberel']
        for r, b in zip(cub, blocks):
            append(out, dict(r, kind='attrib', **b))
        print(f'attrib q{q:02} exit {proc["exit"]} samples {len(cub)} blocks {len(blocks)}', flush=True)


# ---------------------------------------------------------------- kernels

MICRO = {
    'sum': "SELECT sum(l_extendedprice) AS s FROM lineitem",
    'filter_sum': "SELECT sum(l_extendedprice) AS s FROM lineitem WHERE l_shipdate < DATE '1995-06-17'",
    'group_low': "SELECT l_returnflag, l_linestatus, sum(l_quantity) AS q, count(*) AS n FROM lineitem "
                 "GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus",
    'group_mid': "SELECT l_suppkey, sum(l_extendedprice) AS s FROM lineitem GROUP BY l_suppkey "
                 "ORDER BY s DESC, l_suppkey LIMIT 10",
    'group_high': "SELECT l_orderkey, sum(l_quantity) AS q FROM lineitem GROUP BY l_orderkey "
                  "ORDER BY q DESC, l_orderkey LIMIT 10",
    'join_small': "SELECT c_nationkey, sum(o_totalprice) AS s FROM orders JOIN customer ON o_custkey = c_custkey "
                  "GROUP BY c_nationkey ORDER BY c_nationkey",
    'join_large': "SELECT o_orderpriority, count(*) AS n FROM orders JOIN lineitem ON l_orderkey = o_orderkey "
                  "WHERE l_commitdate < l_receiptdate GROUP BY o_orderpriority ORDER BY o_orderpriority",
}
# 'cuberel-prof' repeats Cuberel with device profiling only to read device time:
# one device window per request inflates wall time where requests are many.
KERNEL_ENGINES = ('cuberel', 'cuberel-prof', 'duckdb', 'gpudb-force')


def cmd_kernels(args):
    """Layer 1: inputs resident on the device, the same operator recomputed every run.

    Cuberel keeps its input cache (inputs stay resident) with the build and
    result caches off; gpudb is forced onto the GPU wherever it can go. Run 1
    is staging; runs 2.. are the steady state. Device time: Cuberel's device
    windows (--profiling-device), gpudb's kernel_ms from gpu_last_stats.
    """
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    binary = out / 'tpch'
    if not binary.exists():
        shutil.copy2(args.binary, binary)
    meta(out, args, binary)
    names = args.micro.split(',') if args.micro else list(MICRO)
    for rnd in range(args.rounds):
        for i, name in enumerate(names):
            text = MICRO[name]
            ipc = export_sql(args.sf, f'micro-{name}', [text])
            refs = {(1, 0): reference_sql(args.sf, f'micro-{name}', text)}
            k = (rnd + i) % len(KERNEL_ENGINES)
            for engine in KERNEL_ENGINES[k:] + KERNEL_ENGINES[:k]:
                proc_dir = out / f'sf{args.sf}' / f'{engine}-{name}-r{rnd}'
                shutil.rmtree(proc_dir, ignore_errors=True)
                proc_dir.mkdir(parents=True)
                if engine.startswith('cuberel'):
                    sql_file = proc_dir / 'micro.sql'
                    sql_file.write_text(text)
                    env = dict(TPCH_SQL_FILE=str(sql_file), TPCH_INPUT_CACHE_MIB='4096',
                               TPCH_DEVICE_MIB='4096')
                    profiled = engine == 'cuberel-prof'
                    recs, proc = run_cuberel(proc_dir, args.sf, args.threads, binary,
                                             [(1, 0)] * args.runs, ipc, refs, env_extra=env,
                                             extra=('--project-inputs', '--metrics')
                                             + (('--profiling-device',) if profiled else ()))
                    blocks = parse_metrics((proc_dir / 'err').read_text())
                    cub = [r for r in recs if r['engine'] == 'cuberel']
                    for r, b in zip(cub, blocks):
                        r.update(b)
                    if profiled:   # keep only the profiled Cuberel rows, renamed
                        recs = [dict(r, engine='cuberel-prof') for r in cub]
                else:
                    recs, proc = run_child(proc_dir, engine, args.sf, args.threads,
                                           [(1, 0, text)] * args.runs, ipc, refs)
                for r in recs:
                    append(out, dict(r, micro=name, round=rnd))
                bad = sum(not r['correct'] for r in recs)
                append(out, dict(proc, kind='process', engine=engine, micro=name, round=rnd,
                                 sf=args.sf, bad=bad))
                print(f'r{rnd} {name:11} {engine:12} exit {proc["exit"]} bad {bad}', flush=True)
    summarize_kernels(out)


def summarize_kernels(out):
    raw = [json.loads(l) for l in (out / 'raw.jsonl').open()]
    samples = [r for r in raw if r.get('kind') is None]
    engines = ('cuberel', 'datafusion', 'duckdb', 'gpudb-force')
    lines = ['|微查询|' + '|'.join(f'{e} 稳态 ms' for e in engines) +
             '|Cuberel 设备时间 ms（剖析进程稳态 ms）|gpudb 内核 ms|Cuberel 设备节点|gpudb 路径|首次 Cuberel / gpudb ms|全部正确|',
             '|---|' + '---:|' * (len(engines) + 2) + '---|---|---:|---|']
    csv = ['micro,engine,steady_median_ms,first_median_ms,device_ms,kernel_ms,correct']
    for name in MICRO:
        rows = [r for r in samples if r['micro'] == name]
        if not rows:
            continue
        def pick(e, field='ms', steady=True):
            v = [r[field] for r in rows if r['engine'] == e and (r['run'] > 1) == steady
                 and r.get(field) is not None]
            return st.median(v) if v else None
        cells = [pick(e) for e in engines]
        dev = pick('cuberel-prof', 'profile_device_window_ns')
        ker = pick('gpudb-force', 'kernel_ms')
        nodes = st.median([r['cube_nodes'] for r in rows if r['engine'] == 'cuberel' and 'cube_nodes' in r] or [0])
        prof = pick('cuberel-prof')
        paths = sorted({r.get('detail') or r.get('path') for r in rows
                        if r['engine'] == 'gpudb-force' and r['run'] > 1})
        first = (pick('cuberel', steady=False), pick('gpudb-force', steady=False))
        ok = all(r['correct'] for r in rows)
        f = lambda x: f'{x:.1f}' if x is not None else '—'
        lines.append(f'|{name}|' + '|'.join(map(f, cells)) + f'|{f(dev)} ({f(prof)})|{f(ker)}|{nodes:g}|'
                     f'{"; ".join(map(str, paths))}|{f(first[0])} / {f(first[1])}|{ok}|')
        for e in engines:
            csv.append(f'{name},{e},{pick(e)},{pick(e, steady=False)},'
                       f'{dev if e == "cuberel" else ""},{ker if e == "gpudb-force" else ""},'
                       f'{all(r["correct"] for r in rows if r["engine"] == e)}')
    (out / 'kernels.md').write_text('\n'.join(lines) + '\n')
    (out / 'kernels.csv').write_text('\n'.join(csv) + '\n')
    print('\n'.join(lines))

# ---------------------------------------------------------------- summary

SCEN = {'first': (0, 1), 'repeat': (0, 2), 'changed': ((1, 2), 1), 'changed_repeat': ((1, 2), 2)}
SCEN_ZH = {'first': '加载后首次', 'repeat': '原样重复', 'changed': '换常量首次', 'changed_repeat': '换常量重复'}


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(st.mean(map(math.log, xs))) if xs else None


def scenario_value(rows, scen):
    """Per round: the scenario's time (mean of the two variants for 'changed')."""
    vs, run = SCEN[scen]
    vs = vs if isinstance(vs, tuple) else (vs,)
    by_round = {}
    for r in rows:
        if r['variant'] in vs and r['run'] == run:
            by_round.setdefault(r['round'], []).append(r['ms'])
    return {k: st.mean(v) for k, v in by_round.items() if len(v) == len(vs)}


def cmd_summarize(args):
    out = Path(args.out).resolve()
    raw = [json.loads(l) for l in (out / 'raw.jsonl').open()]
    samples = [r for r in raw if r.get('kind') is None]
    procs = [r for r in raw if r.get('kind') == 'process']
    engines = [e for e in ('cuberel', 'datafusion', 'duckdb', 'gpudb-bg', 'gpudb-eager')
               if any(r['engine'] == e for r in samples)]
    lines, csv = [], ['sf,q,scenario,engine,median_ms,min_ms,max_ms,rounds,correct']
    for sf in sorted({r['sf'] for r in samples}):
        qs = sorted({r['q'] for r in samples if r['sf'] == sf})
        bad = {(r['engine'], r['q']) for r in samples if r['sf'] == sf and not r['correct']}
        failed = {(p['engine'], p['q']) for p in procs if p['sf'] == sf and (p['exit'] != 0 or p['bad'])}
        lines.append(f'## SF{sf}\n')
        lines.append(f'进程：{len([p for p in procs if p["sf"] == sf])} 个；退出非零或结果错误：'
                     f'{sorted(failed) or "无"}\n')
        excluded = sorted({q for _, q in bad | failed})
        common = [q for q in qs if q not in excluded]
        lines.append(f'合计只用所有引擎都正确的 {len(common)} 题；剔除 {excluded or "无"}。\n')
        med = {}
        per_round_total = {}
        for scen in SCEN:
            for e in engines:
                for q in qs:
                    rows = [r for r in samples if r['sf'] == sf and r['engine'] == e and r['q'] == q]
                    vals = scenario_value(rows, scen)
                    if not vals:
                        continue
                    med[scen, e, q] = st.median(vals.values())
                    ok = (e, q) not in bad and (e, q) not in failed
                    csv.append(f'{sf},{q},{scen},{e},{med[scen, e, q]:.3f},{min(vals.values()):.3f},'
                               f'{max(vals.values()):.3f},{len(vals)},{ok}')
                    for rnd, v in vals.items():
                        if q in common:
                            per_round_total.setdefault((scen, e, rnd), 0.0)
                            per_round_total[scen, e, rnd] += v
        lines.append('### 第三层：端到端合计（ms，逐题中位数之和；括号内为各轮合计的最小–最大）\n')
        lines.append('|场景|' + '|'.join(engines) + '|')
        lines.append('|---|' + '---:|' * len(engines))
        for scen in SCEN:
            cells = []
            for e in engines:
                if not all((scen, e, q) in med for q in common):
                    cells.append('—')
                    continue
                total = sum(med[scen, e, q] for q in common)
                rt = [v for (s, ee, _), v in per_round_total.items() if s == scen and ee == e]
                full = [v for v in rt]
                cells.append(f'{total:.0f} ({min(full):.0f}–{max(full):.0f})' if full else f'{total:.0f}')
            lines.append(f'|{SCEN_ZH[scen]}|' + '|'.join(cells) + '|')
        lines.append('\n### 相对 DuckDB 的逐题几何平均耗时比（<1 表示比 DuckDB 快）\n')
        lines.append('|场景|' + '|'.join(e for e in engines if e != 'duckdb') + '|')
        lines.append('|---|' + '---:|' * (len(engines) - 1))
        for scen in SCEN:
            cells = []
            for e in engines:
                if e == 'duckdb':
                    continue
                g = geomean([med[scen, e, q] / med[scen, 'duckdb', q] for q in common
                             if (scen, e, q) in med and (scen, 'duckdb', q) in med])
                cells.append(f'{g:.2f}' if g else '—')
            lines.append(f'|{SCEN_ZH[scen]}|' + '|'.join(cells) + '|')
        lines.append('\n### 第二层：GPU 引擎相对自身 CPU 宿主的加速比（逐题几何平均，>1 表示 GPU 引擎更快）\n')
        pairs = [('cuberel', 'datafusion')] + [(g, 'duckdb') for g in ('gpudb-bg', 'gpudb-eager') if g in engines]
        lines.append('|场景|' + '|'.join(f'{a} / {b}' for a, b in pairs) + '|')
        lines.append('|---|' + '---:|' * len(pairs))
        for scen in SCEN:
            cells = []
            for a, b in pairs:
                g = geomean([med[scen, b, q] / med[scen, a, q] for q in common
                             if (scen, a, q) in med and (scen, b, q) in med])
                cells.append(f'{g:.2f}' if g else '—')
            lines.append(f'|{SCEN_ZH[scen]}|' + '|'.join(cells) + '|')
        lines.append('\n### 逐题中位数（ms）\n')
        for scen in SCEN:
            lines.append(f'**{SCEN_ZH[scen]}**\n')
            lines.append('|题号|' + '|'.join(engines) + '|')
            lines.append('|---|' + '---:|' * len(engines))
            for q in qs:
                mark = '' if q in common else ' ✗'
                lines.append(f'|Q{q}{mark}|' + '|'.join(
                    f'{med[scen, e, q]:.1f}' if (scen, e, q) in med else '—' for e in engines) + '|')
            lines.append('')
        paths = {}
        for r in samples:
            if r['sf'] == sf and r['engine'].startswith('gpudb') and r['variant'] == 0 and r['run'] == 2:
                paths.setdefault((r['engine'], r['q']), set()).add(r['path'])
        if paths:
            lines.append('### gpudb 原样重复时的执行路径\n')
            for e in ('gpudb-bg', 'gpudb-eager'):
                got = {q: '/'.join(sorted(paths.get((e, q), ()))) for q in qs if (e, q) in paths}
                if got:
                    lines.append(f'- {e}: ' + '; '.join(f'Q{q} {p}' for q, p in got.items()))
            lines.append('')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    (out / 'summary.csv').write_text('\n'.join(csv) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'attrib', 'kernels'):
        s = sub.add_parser(name)
        s.add_argument('out')
        s.add_argument('--sf', type=int, required=True)
        s.add_argument('--threads', type=int, default=8)
        s.add_argument('--queries', default='1-22')
        s.add_argument('--binary', default=str(REPO / 'target/release/examples/tpch'))
        if name == 'attrib':
            s.add_argument('--device', action='store_true')
        if name == 'kernels':
            s.add_argument('--rounds', type=int, default=3)
            s.add_argument('--runs', type=int, default=8)
            s.add_argument('--micro', default='')
        if name == 'run':
            s.add_argument('--rounds', type=int, default=5)
            s.add_argument('--engines', default=','.join(ENGINES))
            s.add_argument('--engine-rounds', default='')
            s.add_argument('--resume', action='store_true')
            s.add_argument('--cuberel-flags', default='',
                           help='extra examples/tpch flags for Cuberel, e.g. "--partitioned-joins"')
            s.add_argument('--cuberel-env', default='',
                           help='extra Cuberel environment, e.g. TPCH_MAX_DEVICE_GROUPS=0 (comma separated)')
    s = sub.add_parser('summarize')
    s.add_argument('out')
    args = p.parse_args()
    {'run': cmd_run, 'attrib': cmd_attrib, 'kernels': cmd_kernels,
     'summarize': cmd_summarize}[args.cmd](args)


if __name__ == '__main__':
    main()
