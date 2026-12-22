"""Q15: move the 10s DataFusion work relative to the changed dates."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'benchmarks/compare'))
import bench

out = Path(sys.argv[1]).resolve()
binary = out / 'adapter/tpch'
dest = out / 'q15'
dest.mkdir()
ref = bench.references(10, [15])
refs = {(15, v): ref / f'q15-{v}.json' for v in range(3)}
for rnd in range(3):
    for mode in (['reverse', 'continuous'] if rnd % 2 == 0 else ['continuous', 'reverse']):
        reverse = mode == 'reverse'
        seq = (0, 0, 2, 2, 1, 1) if reverse else bench.SEQ
        env = dict(bench.CUBEREL_ENV, TPCH_VARIANT_DIR=str(bench.REPO / 'benchmarks/tpch/variants'),
                   TPCH_SETTLE_S='10' if reverse else '0')
        d = dest / mode / f'cuberel-q15-r{rnd}'
        d.mkdir(parents=True)
        rows, status = bench.run_cuberel(d, 10, 8, binary, [(15, v) for v in seq],
                                          bench.export(10, 15), refs, env, ['--project-inputs'])
        for row in rows:
            bench.append(dest, dict(row, round=rnd, mode=mode))
        bench.append(dest, dict(status, q=15, round=rnd, mode=mode, kind='process'))
        timed = [r for r in rows if r['engine'] == 'cuberel']
        print(rnd, mode, [round(r['ms'], 1) for r in timed], flush=True)
        if (status['exit'] or tuple(r['variant'] for r in timed) != seq
                or not all(r['correct'] for r in rows)):
            raise SystemExit(f'Failed validation in {d}')
