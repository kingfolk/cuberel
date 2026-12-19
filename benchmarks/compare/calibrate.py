#!/usr/bin/env python3
"""Fit the placement cost model (docs/roadmap-2026-12.md, 阶段 3).

    calibrate.py run BINARY OUT.json [--partitions 8] [--samples 5] [--ops semi,global]
    calibrate.py fit OUT.json [--rust src/datafusion/cost_m1.rs]

`run` executes `examples/calibrate_cost` (BINARY, built with
`cargo build --release --locked --all-features --example calibrate_cost`)
on Metal, keeps its samples and fits them. With `--ops` it runs only those
operator classes and, when OUT.json exists, replaces only their samples in
it. `fit` refits saved samples.

Each side is fitted as milliseconds = fixed + Σ coefficient × feature / 1e6,
minimizing relative error (small cases decide the fixed costs as much as
large ones decide the per-row ones): inner joins, and semi and anti joins,
once per mode over probe rows, build rows after the build side's filter and
output rows; GROUP BY once per calibrated groups count over input rows and
input rows times aggregates; global aggregates the same, and over a table
snapshot also over input rows times columns read (device) or times
comparisons and arithmetic operations (CPU). The device sides use the
device aggregates, the CPU side the SQL ones; aggregates over a snapshot have
a third side whose input is already resident on the device. A
negative coefficient is dropped and the rest refitted. `--rust` writes the
coefficients as the `CostModel` expression `src/datafusion/cost.rs` includes.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

# The device must win by this factor (see `CostModel::device_margin`): the
# fits miss their own samples by about 15%.
MARGIN = 1.25

JOINS = {
    # class: (filter on samples, feature names)
    'collect_left_join': (lambda s: s['op'] == 'join' and s['mode'] == 'collect_left',
                          ['probe', 'kept_build', 'out']),
    'partitioned_join': (lambda s: s['op'] == 'join' and s['mode'] == 'partitioned',
                         ['probe', 'kept_build', 'out']),
    'collect_left_semi_join': (lambda s: s['op'] == 'semi' and s['mode'] == 'collect_left',
                               ['probe', 'kept_build', 'out']),
    # `Partitioned` LeftSemi and LeftAnti joins are not covered (see
    # `covers_join` in src/datafusion/cost.rs).
    'partitioned_semi_join': (lambda s: s['op'] == 'semi' and s['mode'] == 'partitioned'
                              and not s['join_type'].startswith('Left'),
                              ['probe', 'kept_build', 'out']),
    'streamed_global': (lambda s: s['op'] == 'global', ['rows', 'rows_x_aggregates']),
    'snapshot_global': (lambda s: s['op'] == 'snapshot',
                        ['rows', 'rows_x_aggregates', 'rows_x_third']),
}
# Classes with a `resident` side (`ScanSides` in src/datafusion/cost.rs).
SCANS = {'snapshot_global'}


def feature(s, name, side):
    if name == 'rows_x_aggregates':
        return s['rows'] * s['aggregates' if side == 'cpu' else 'device_aggregates']
    if name == 'rows_x_third':
        return s['rows'] * s['operations' if side == 'cpu' else 'columns']
    return s[name]


def solve(a, b):
    """Gaussian elimination with partial pivoting; None when singular."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit(rows, ys):
    """Non-negative relative least squares over columns of `rows`."""
    active = list(range(len(rows[0])))
    while True:
        a = [[0.0] * len(active) for _ in active]
        b = [0.0] * len(active)
        for x, y in zip(rows, ys):
            w = 1.0 / max(y, 1e-3) ** 2
            for i, ci in enumerate(active):
                b[i] += w * x[ci] * y
                for j, cj in enumerate(active):
                    a[i][j] += w * x[ci] * x[cj]
        sol = solve(a, b) or [0.0] * len(active)
        coef = [0.0] * len(rows[0])
        for ci, v in zip(active, sol):
            coef[ci] = v
        negative = [ci for ci in active if coef[ci] < 0]
        if not negative:
            return coef
        active.remove(min(negative, key=lambda ci: coef[ci]))


def side(x, y, features):
    coef = fit(x, y)
    err = [abs(sum(c * v for c, v in zip(coef, xi)) - yi) / yi for xi, yi in zip(x, y)]
    per = coef[1:] + [0.0] * (3 - features)
    return dict(fixed_ms=round(coef[0], 3), per_million=[round(c, 3) for c in per],
                mean_relative_error=round(sum(err) / len(err), 3))


def fit_all(samples):
    """GROUP BY per-row cost depends on the groups far from linearly: one
    fit per calibrated groups count (the model interpolates in log2 groups)
    over rows and rows x aggregates. Joins: one linear fit per mode."""
    model = {'group': []}
    groups = sorted({s['groups'] for s in samples if s['op'] == 'group'})
    for g in groups:
        chosen = [s for s in samples if s['op'] == 'group' and s['groups'] == g]
        point = dict(groups=g, samples=len(chosen))
        for name in ('device', 'resident', 'cpu'):
            x = [[1.0] + [feature(s, f, name) / 1e6 for f in ('rows', 'rows_x_aggregates')]
                 for s in chosen]
            y = [s[f'{name}_ms'] for s in chosen]
            if len({s['rows'] for s in chosen}) == 1:
                # One size only: no fixed part to separate.
                x1 = [[xi[1], xi[2]] for xi in x]
                coef = fit(x1, y)
                point[name] = dict(fixed_ms=0.0, per_million=[round(c, 3) for c in coef] + [0.0],
                                   mean_relative_error=None)
            else:
                point[name] = side(x, y, 2)
        model['group'].append(point)
    for name, (keep, features) in JOINS.items():
        chosen = [s for s in samples if keep(s)]
        if not chosen:
            sys.exit(f'no samples for {name}')
        model[name] = dict(features=features, samples=len(chosen))
        for n in ('device', 'resident', 'cpu') if name in SCANS else ('device', 'cpu'):
            x = [[1.0] + [feature(s, f, n) / 1e6 for f in features] for s in chosen]
            model[name][n] = side(x, [s[f'{n}_ms'] for s in chosen], len(features))
    return model


def rust(model, partitions):
    def linear(s):
        per = ', '.join(f'{c:.3f}' for c in s['per_million'])
        return f"Linear {{ fixed_ms: {s['fixed_ms']:.3f}, per_million: [{per}] }}"
    out = ['// Generated by benchmarks/compare/calibrate.py; do not edit.', 'CostModel {',
           '    group: vec![']
    for p in model['group']:
        out.append(f"        GroupPoint {{ groups: {p['groups']}, sides: ScanSides {{")
        for n in ('device', 'resident', 'cpu'):
            out.append(f"            {n}: {linear(p[n])},")
        out.append('        } },')
    out.append('    ],')
    for name in JOINS:
        out.append(f"    {name}: {'ScanSides' if name in SCANS else 'Sides'} {{")
        for n in ('device', 'resident', 'cpu') if name in SCANS else ('device', 'cpu'):
            out.append(f"        {n}: {linear(model[name][n])},")
        out.append('    },')
    out.append(f"    device_margin: {MARGIN},")
    out.append(f"    partitions: {partitions},")
    out.append('}')
    return '\n'.join(out) + '\n'


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('binary')
    r.add_argument('out')
    r.add_argument('--partitions', type=int, default=8)
    r.add_argument('--samples', type=int, default=5)
    r.add_argument('--ops', default='group,join,semi,global,snapshot')
    r.add_argument('--rust')
    f = sub.add_parser('fit')
    f.add_argument('out')
    f.add_argument('--rust')
    a = p.parse_args()
    if a.cmd == 'run':
        started = time.ctime()
        ops = a.ops.split(',')
        text = subprocess.run([a.binary, 'metal', str(a.partitions), str(a.samples), a.ops],
                              check=True, stdout=subprocess.PIPE, text=True).stdout
        samples = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
        run = dict(started=started, ops=ops, partitions=a.partitions, samples_per_case=a.samples)
        if Path(a.out).exists():
            doc = json.loads(Path(a.out).read_text())
            if doc['partitions'] != a.partitions:
                sys.exit(f"{a.out} was calibrated with {doc['partitions']} partitions")
            doc['samples'] = [s for s in doc['samples'] if s['op'] not in ops] + samples
        else:
            doc = dict(machine=platform.machine(), partitions=a.partitions, samples=samples)
        doc.setdefault('runs', []).append(run)
    else:
        doc = json.loads(Path(a.out).read_text())
    doc['model'] = fit_all(doc['samples'])
    Path(a.out).write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps(doc['model'], indent=1))
    if a.rust:
        Path(a.rust).write_text(rust(doc['model'], doc['partitions']))


if __name__ == '__main__':
    main()
