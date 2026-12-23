"""Pair strict CPU placement with the default on the same TPC-H inputs."""
import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from statistics import median

import bench


def adapter(directory, binary, args, mode, q, ipc, refs):
    flags = ['--project-inputs']
    if mode == 'cpu':
        flags.append('--cpu-placement')
    return bench.run_cuberel(
        directory, args.sf, args.threads, binary, [(q, v) for v in bench.SEQ],
        ipc, refs, extra=flags)


def connection(directory, binary, args, mode, q, ipc, refs, *, shared=None):
    env = dict(os.environ, CUBEREL_BENCH_PAD=bench.layout_pad(directory.name))
    flags = [] if shared is None else [str(shared)]
    with (directory / 'out').open('x') as out, (directory / 'err').open('x') as err:
        proc = subprocess.run(['/usr/bin/time', '-l', binary, mode, str(q), ipc, *flags],
                              cwd=bench.REPO, env=env, stdout=out, stderr=err,
                              timeout=bench.TIMEOUT)
    status = dict(exit=proc.returncode, peak_memory=bench.footprint((directory / 'err').read_text()))
    if proc.returncode:
        return [], status
    data = json.loads((directory / 'out').read_text())
    samples, plans = data.pop('samples'), data.pop('plans')
    if data.get('shared_override') != shared:
        raise ValueError('connection did not apply the requested sharing setting')
    status.update(data, samples=len(samples), shared=plans[0]['shared'] or {},
                  readers=[plan.get('readers') for plan in plans],
                  explained_nodes=[plan['nodes'] for plan in plans])
    rows = []
    for sample in samples:
        v = sample['variant']
        actual = bench.parse_cuberel_rows(sample.pop('rows'))
        match = bench.compare(json.loads(refs[q, v].read_text()), actual) if actual is not None else 'width'
        rows.append(dict(sample, engine='cuberel', sf=args.sf, q=q, threads=data['threads'],
                         match=match, correct=bench.correct(match)))
    return rows, status


def validate(rows, status, mode, connect):
    timed = [r for r in rows if r['engine'] == 'cuberel']
    expected = [(v, i) for v in (0, 1, 2) for i in (1, 2)]
    if status['exit'] or status['samples'] != len(expected):
        return False
    if [(r['variant'], r['run']) for r in timed] != expected:
        return False
    if not all(r['correct'] and r.get('ok', True)
               and math.isfinite(r['ms']) and r['ms'] >= 0 for r in rows):
        return False
    if len(rows) != len(expected) * (1 if connect else 2):
        return False
    if connect:
        resources = status['shared'].get('resources', {})
        if mode == 'auto':
            return status['device'] == 'metal' and 'completed_requests' in resources
        return (status['device'] == 'cpu' and not any(status['explained_nodes'])
                and not resources.get('completed_requests') and not resources.get('peak_device_bytes'))
    reference = [r for r in rows if r['engine'] == 'datafusion']
    return ([(r['variant'], r['run']) for r in reference] == expected
            and (mode != 'cpu' or all(r['peak_device'] == 0 for r in timed)))


def summarize(out):
    """Refuse partial runs. Compute the changed-literal mean within each process."""
    args = json.loads((out / 'meta.json').read_text())['args']
    processes = {}
    for row in map(json.loads, (out / 'raw.jsonl').read_text().splitlines()):
        key = (row['q'], row['round'], row['mode'])
        samples, statuses = processes.setdefault(key, ([], []))
        (statuses if row.get('kind') == 'process' else samples).append(row)
    print('query  mode  first_ms  changed_ms  six_total_ms  changed_ms_by_round')
    for q in bench.queries_arg(args['queries']):
        for mode in ('cpu', 'auto'):
            first, changed, total = [], [], []
            for rnd in range(args['rounds']):
                key = (q, rnd, mode)
                rows, statuses = processes.pop(key, ([], []))
                if len(statuses) != 1 or not validate(rows, statuses[0], mode, args.get('connect')):
                    raise ValueError(f'Invalid or missing process {key}')
                ms = [r['ms'] for r in rows if r['engine'] == 'cuberel']
                first.append(ms[0])
                changed.append((ms[2] + ms[4]) / 2)
                total.append(sum(ms))
            print(f'Q{q:<5} {mode:4} {median(first):9.1f} {median(changed):11.1f} '
                  f'{median(total):13.1f}  {[round(t, 1) for t in changed]}')
    if processes:
        raise ValueError(f'Unexpected processes {list(processes)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--sf', type=int, default=10)
    parser.add_argument('--threads', type=int, help='adapter only (default 8)')
    parser.add_argument('--connect', action='store_true', help='use the public database API with default limits')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--queries', default='1,6,13,15')
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--summarize', action='store_true', help='validate and summarize existing output')
    args = parser.parse_args()
    if args.summarize:
        return summarize(args.out)
    queries = bench.queries_arg(args.queries)
    if (args.rounds < 1 or len(queries) != len(set(queries))
            or any(q not in range(1, 23) for q in queries)):
        parser.error('use positive rounds and distinct query IDs in 1..22')
    if args.connect and args.threads is not None:
        parser.error('--connect uses the default thread count')
    if not args.connect and args.threads is None:
        args.threads = 8
    example = 'tpch_connect' if args.connect else 'tpch'
    if args.binary is None:
        args.binary = bench.REPO / 'target/release/examples' / example
    runner = connection if args.connect else adapter
    out = args.out.resolve()
    out.mkdir(parents=True)
    binary = out / args.binary.name
    shutil.copy2(args.binary, binary)
    bench.meta(out, args, binary, cuberel_env={} if args.connect else bench.CUBEREL_ENV)
    ref = bench.references(args.sf, queries)
    for rnd in range(args.rounds):
        for q in queries:
            ipc = bench.export(args.sf, q)
            refs = {(q, v): ref / f'q{q:02}-{v}.json' for v in set(bench.SEQ)}
            for mode in (('cpu', 'auto') if (rnd + q) % 2 else ('auto', 'cpu')):
                # The basename determines bench.layout_pad and must match within a pair.
                directory = out / mode / f'cuberel-q{q:02}-r{rnd}'
                directory.mkdir(parents=True)
                rows, status = runner(directory, binary, args, mode, q, ipc, refs)
                for row in rows:
                    bench.append(out, dict(row, mode=mode, round=rnd))
                bench.append(out, dict(status, kind='process', mode=mode, round=rnd, q=q))
                timed = [r for r in rows if r['engine'] == 'cuberel']
                print(rnd, q, mode, status['exit'], [round(r['ms'], 1) for r in timed], flush=True)
                if not validate(rows, status, mode, args.connect):
                    raise SystemExit(f'Failed validation in {directory}')
    summarize(out)


if __name__ == '__main__':
    main()
