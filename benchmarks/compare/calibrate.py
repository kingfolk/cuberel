#!/usr/bin/env python3
"""Fit the placement cost model (docs/roadmap-2026-12.md, 阶段 3).

    calibrate.py run BINARY OUT.json [--partitions 8] [--samples 5] [--ops semi,global]
                     [--groups 4,1024]
    calibrate.py fit OUT.json [--rust src/datafusion/cost_m1.rs]

`run` executes `examples/calibrate_cost` (BINARY, built with
`cargo build --release --locked --all-features --example calibrate_cost`)
on Metal, keeps its samples and fits them. With `--ops` it runs only those
operator classes and, when OUT.json exists, replaces only their samples in
it, and with `--groups` of `group` only those with these numbers of groups. The
class `strings` is the samples of `group` whose key is a long string. `fit`
refits saved samples.

Each side is fitted as milliseconds = fixed + Σ coefficient × feature / 1e6,
minimizing relative error (small cases decide the fixed costs as much as
large ones decide the per-row ones): inner joins, outer ones, and semi and anti
joins, once per mode over probe rows, build rows after the build side's filter and
output rows; GROUP BY once per calibrated groups count over input rows, the
rows that pass its filter times aggregates, and those (device) or those times
the keys that are long strings (CPU; the device reads their codes); global aggregates over
input rows and input rows times aggregates, and over a table snapshot also over
input rows times columns read (device) or times comparisons and arithmetic
operations (CPU); aggregates over joins with small
tables over the keys looked up, the rows left times aggregates and the rows
times columns read (device) or the rows that a filter of the large table tests (CPU). The device sides use the
device aggregates, the CPU side the SQL ones; aggregates over a snapshot have
a third side whose input is already resident on the device, and a fourth, the
CPU's over columns kept in fewer bytes than their types take (`narrow`; where
there are no samples of it, the CPU side's). A
negative coefficient is dropped and the rest refitted. `--rust` writes the
coefficients as the `CostModel` expression `src/datafusion/cost.rs` includes.
"""
import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

# The device must win by this factor (see `CostModel::device_margin`): the
# fits miss their own samples by about 15%.
MARGIN = 1.25
# And by this much (see `CostModel::device_gain_ms`).
GAIN_MS = 1.0

# GROUP BY: what every row read costs, and what only those that pass do.
GROUP = ['rows', 'kept_x_aggregates', 'kept_strings']

JOINS = {
    # class: (filter on samples, feature names)
    'collect_left_join': (lambda s: s['op'] == 'join' and s['mode'] == 'collect_left',
                          ['probe', 'kept_build', 'out']),
    'partitioned_join': (lambda s: s['op'] == 'join' and s['mode'] == 'partitioned',
                         ['probe', 'kept_build', 'out']),
    # It outputs its probe rows and few others, so `out` tells nothing new.
    'collect_left_outer_join': (lambda s: s['op'] == 'outer' and s['mode'] == 'collect_left',
                                ['probe', 'kept_build', 'far']),
    'partitioned_outer_join': (lambda s: s['op'] == 'outer' and s['mode'] == 'partitioned',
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
    'star': (lambda s: s['op'] == 'star', ['looked', 'kept_x_aggregates', 'rows_read']),
}
# DataFusion's outer joins of these sizes are rarely partitioned: with fewer
# samples than MIN_SAMPLES, a class takes the coefficients of another.
MIN_SAMPLES = 8
LIKE = {'partitioned_outer_join': 'partitioned_join'}
# Classes with the sides of `ScanSides` in src/datafusion/cost.rs.
SCANS = {'snapshot_global', 'star'}
SIDES = ('device', 'resident', 'cpu', 'narrow')
CPU = ('cpu', 'narrow')


# `NEAR_ROWS` in src/datafusion/cost.rs.
NEAR_ROWS = 1 << 18


def feature(s, name, side):
    if name == 'far':
        return s['probe'] * max(0.0, math.log2(max(1, s['kept_build']) / NEAR_ROWS))
    if name == 'rows_x_aggregates':
        return s['rows'] * s['aggregates' if side in CPU else 'device_aggregates']
    if name == 'rows_x_third':
        return s['rows'] * s['operations' if side in CPU else 'columns']
    if name == 'rows_read':
        return s['rows'] * s['filtered' if side in CPU else 'columns']
    if name == 'kept_strings':
        return s['kept'] * (s['strings'] if side in CPU else 1)
    if name == 'kept_x_aggregates':
        return s['kept'] * s['aggregates' if side in CPU else 'device_aggregates']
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
    # A feature that no sample has cannot be told, and would leave no solution.
    active = [c for c in range(len(rows[0])) if any(x[c] for x in rows)]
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


def measured(samples, name):
    """The side to fit for `name`, and its samples."""
    if name == 'narrow' and not any('narrow_ms' in s for s in samples):
        name = 'cpu'
    return name, [s for s in samples if f'{name}_ms' in s]


def fit_all(samples):
    """GROUP BY per-row cost depends on the groups far from linearly: one
    fit per calibrated groups count (the model interpolates in log2 groups)
    over rows, kept rows x aggregates and `kept_strings`. Joins: one linear fit
    per mode."""
    model = {'group': []}
    groups = sorted({s['groups'] for s in samples if s['op'] == 'group'})
    for g in groups:
        chosen = [s for s in samples if s['op'] == 'group' and s['groups'] == g]
        point = dict(groups=g, samples=len(chosen))
        for name in SIDES:
            side_of, own = measured(chosen, name)
            x = [[1.0] + [feature(s, f, side_of) / 1e6 for f in GROUP] for s in own]
            y = [s[f'{side_of}_ms'] for s in own]
            if len({s['rows'] for s in own}) == 1:
                # One size only: no fixed part to separate.
                coef = fit([xi[1:] for xi in x], y)
                point[name] = dict(fixed_ms=0.0, per_million=[round(c, 3) for c in coef],
                                   mean_relative_error=None)
            else:
                point[name] = side(x, y, len(GROUP))
        model['group'].append(point)
    for name, (keep, features) in JOINS.items():
        chosen = [s for s in samples if keep(s)]
        if len(chosen) < MIN_SAMPLES and name in LIKE:
            model[name] = dict(model[LIKE[name]], samples=len(chosen), like=LIKE[name])
            continue
        if not chosen:
            sys.exit(f'no samples for {name}')
        model[name] = dict(features=features, samples=len(chosen))
        for n in SIDES if name in SCANS else ('device', 'cpu'):
            side_of, own = measured(chosen, n)
            x = [[1.0] + [feature(s, f, side_of) / 1e6 for f in features] for s in own]
            model[name][n] = side(x, [s[f'{side_of}_ms'] for s in own], len(features))
    return model


def rust(model, partitions):
    def linear(s):
        per = ', '.join(f'{c:.3f}' for c in s['per_million'])
        return f"Linear {{ fixed_ms: {s['fixed_ms']:.3f}, per_million: [{per}] }}"
    out = ['// Generated by benchmarks/compare/calibrate.py; do not edit.', 'CostModel {',
           '    group: vec![']
    for p in model['group']:
        out.append(f"        GroupPoint {{ groups: {p['groups']}, sides: ScanSides {{")
        for n in SIDES:
            out.append(f"            {n}: {linear(p[n])},")
        out.append('        } },')
    out.append('    ],')
    for name in JOINS:
        out.append(f"    {name}: {'ScanSides' if name in SCANS else 'Sides'} {{")
        for n in SIDES if name in SCANS else ('device', 'cpu'):
            out.append(f"        {n}: {linear(model[name][n])},")
        out.append('    },')
    out.append(f"    device_margin: {MARGIN},")
    out.append(f"    device_gain_ms: {GAIN_MS},")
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
    r.add_argument('--ops', default='group,join,outer,semi,global,snapshot,star')
    r.add_argument('--groups', help='numbers of groups to run `group` with (default: all)')
    r.add_argument('--rust')
    f = sub.add_parser('fit')
    f.add_argument('out')
    f.add_argument('--rust')
    a = p.parse_args()
    if a.cmd == 'run':
        started = time.ctime()
        ops = a.ops.split(',')
        groups = a.groups.split(',') if a.groups else None
        text = subprocess.run([a.binary, 'metal', str(a.partitions), str(a.samples), a.ops]
                              + ([a.groups] if groups else []),
                              check=True, stdout=subprocess.PIPE, text=True).stdout
        samples = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
        run = dict(started=started, ops=ops, partitions=a.partitions, samples_per_case=a.samples)
        if Path(a.out).exists():
            doc = json.loads(Path(a.out).read_text())
            if doc['partitions'] != a.partitions:
                sys.exit(f"{a.out} was calibrated with {doc['partitions']} partitions")
            def kept(s):
                if s['op'] != 'group':
                    return s['op'] not in ops
                ran = 'group' in ops or ('strings' in ops and s['strings'])
                return not ran or (groups and str(s['groups']) not in groups)
            doc['samples'] = [s for s in doc['samples'] if kept(s)] + samples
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
