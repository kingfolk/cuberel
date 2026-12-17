"""Compare Cuberel's changed-literal first runs between two `bench.py run` outputs.

    python3 -I benchmarks/compare/screen.py BASE/raw.jsonl CAND/raw.jsonl [CAND2/raw.jsonl ...]

Per query and round, the score is the sum of the first runs of variants 1
and 2 (the "changed first" scenario). Each query prints the median over
rounds with the min-max range, and whether the candidate's range lies
entirely below ("faster") or above ("slower") the baseline's. With several
candidate files, the first one holding a query is used. A query with an
incorrect or failed sample prints "error". Q13 is skipped, as in the
comparison report.

Run the baseline and the candidate interleaved (one round of each in turn,
with `--resume`), so that drift between runs does not pass for an effect.
"""
import json
import statistics
import sys
from collections import defaultdict


def load(path):
    runs, bad = defaultdict(list), set()
    for line in open(path):
        r = json.loads(line)
        if r.get('kind') == 'process' or r.get('engine') != 'cuberel':
            continue
        if r.get('variant') in (1, 2) and r.get('run') == 1:
            if not r.get('correct') or r.get('ms') is None:
                bad.add(r['q'])
            else:
                runs[(r['q'], r['round'])].append(r['ms'])
    scores = defaultdict(list)
    for (q, _), ms in runs.items():
        if len(ms) == 2:
            scores[q].append(sum(ms))
    return scores, bad


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    base, _ = load(sys.argv[1])
    cands = [load(p) for p in sys.argv[2:]]
    queries = sorted(set().union(*(set(s) | bad for s, bad in cands)) - {13})
    total_base = total_cand = 0.0
    print('query  baseline median (range)   candidate median (range)   change')
    for q in queries:
        scores, bad = next(((s, b) for s, b in cands if q in s or q in b), ({}, set()))
        if q in bad:
            print(f'Q{q:<3}  error')
            continue
        b, c = base.get(q), scores[q]
        if not b:
            print(f'Q{q:<3}  no baseline')
            continue
        bm, cm = statistics.median(b), statistics.median(c)
        total_base += bm
        total_cand += cm
        verdict = ('faster' if max(c) < min(b) else 'slower' if min(c) > max(b) else 'overlap')
        print(f'Q{q:<3}  {bm:7.0f} ({min(b):.0f}-{max(b):.0f})'.ljust(33)
              + f'{cm:7.0f} ({min(c):.0f}-{max(c):.0f})'.ljust(27)
              + f'{100 * (cm / bm - 1):+6.1f}% {verdict}')
    if total_base:
        print(f'total  {total_base:.0f} -> {total_cand:.0f} ({100 * (total_cand / total_base - 1):+.1f}%)')


if __name__ == '__main__':
    main()
