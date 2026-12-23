"""Separate an idle interval, CPU work and partial input residency on SF10 Q15."""
import argparse
import re
import shutil
from pathlib import Path

import bench
import placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('positive rounds required')
    out = args.out.resolve()
    out.mkdir(parents=True)
    binary = out / 'tpch'
    shutil.copy2(bench.REPO / 'target/release/examples/tpch', binary)
    bench.meta(out, args, binary)
    cases = [('continuous', 512, 0), ('idle', 512, 10), ('busy', 512, 10), ('full', 1024, 10)]
    ipc = bench.export(10, 15)
    ref = bench.references(10, [15])
    refs = {(15, v): ref / f'q15-{v}.json' for v in set(bench.SEQ)}
    for rnd in range(args.rounds):
        k = rnd % len(cases)
        for mode, cache, seconds in cases[k:] + cases[:k]:
            directory = out / mode / f'cuberel-q15-r{rnd}'
            directory.mkdir(parents=True)
            env = dict(bench.CUBEREL_ENV, TPCH_VARIANT_DIR=str(bench.REPO / 'benchmarks/tpch/variants'),
                       TPCH_INPUT_CACHE_MIB=str(cache), TPCH_SETTLE_S=str(seconds))
            flags = ['--project-inputs']
            if mode == 'idle':
                flags.append('--idle-settle')
            rows, status = bench.run_cuberel(directory, 10, 8, binary, [(15, v) for v in bench.SEQ],
                                             ipc, refs, env, flags)
            interval = re.search(r'^settle_ms=([0-9.]+)$', (directory / 'err').read_text(), re.M)
            elapsed = float(interval[1]) if interval else 0
            for row in rows:
                bench.append(out, dict(row, mode=mode, round=rnd))
            bench.append(out, dict(status, kind='process', mode=mode, round=rnd, q=15,
                                   settle_ms=elapsed, input_cache_mib=cache))
            timed = [r for r in rows if r['engine'] == 'cuberel']
            print(rnd, mode, round(elapsed), [round(r['ms'], 1) for r in timed], flush=True)
            if (not placement.validate(rows, status, 'auto', False)
                    or elapsed < seconds * 1000 or not all(r['peak_device'] for r in timed)):
                raise SystemExit(f'Failed validation in {directory}')


if __name__ == '__main__':
    main()
