"""Compare the connection default to disabling shared subplans on CPU and Metal."""
import argparse
import shutil
from pathlib import Path

import bench
import placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--sf', type=int, default=10)
    parser.add_argument('--queries', default='11,15')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--binary', type=Path, default=bench.REPO / 'target/release/examples/tpch_connect')
    args = parser.parse_args()
    args.connect = True
    queries = bench.queries_arg(args.queries)
    if args.rounds < 1 or not queries:
        parser.error('provide queries and positive rounds')
    base = args.out.resolve()
    base.mkdir(parents=True)
    binary = base / 'tpch_connect'
    shutil.copy2(args.binary, binary)
    ref = bench.references(args.sf, queries)
    settings = [('disabled', 0), ('default', None)]
    for label, limit in settings:
        out = base / label
        out.mkdir()
        args.shared_override = limit
        bench.meta(out, args, binary, cuberel_env={})
    for rnd in range(args.rounds):
        for index, q in enumerate(queries):
            ipc = bench.export(args.sf, q)
            refs = {(q, v): ref / f'q{q:02}-{v}.json' for v in set(bench.SEQ)}
            modes = ['cpu', 'auto']
            if (rnd + index) % 2:
                modes.reverse()
            for mode in modes:
                for label, limit in (settings if (rnd + (mode == 'cpu')) % 2 else settings[::-1]):
                    out = base / label
                    directory = out / mode / f'cuberel-q{q:02}-r{rnd}'
                    directory.mkdir(parents=True)
                    rows, status = placement.connection(directory, binary, args, mode, q, ipc, refs,
                                                        shared=limit)
                    for row in rows:
                        bench.append(out, dict(row, mode=mode, round=rnd))
                    bench.append(out, dict(status, kind='process', mode=mode, round=rnd, q=q))
                    print(rnd, q, mode, label, status.get('readers'),
                          [round(r['ms'], 1) for r in rows], flush=True)
                    if not placement.validate(rows, status, mode, True):
                        raise SystemExit(f'Failed validation in {directory}')
                    if limit == 0 and any(status['readers']):
                        raise SystemExit(f'Unexpected shared reader in {directory}')
    for label, _ in settings:
        print(label)
        placement.summarize(base / label)


if __name__ == '__main__':
    main()
