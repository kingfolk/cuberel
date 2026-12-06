#!/usr/bin/env python3
"""Sequential same-binary timeline On/Off diagnostic; preserve every sample."""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path


def nearest(values, quantile):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * quantile) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backend', choices=['cpu', 'metal'], default='metal')
    parser.add_argument('--rows', type=int, default=1048576)
    parser.add_argument('--warm', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--batch', type=int, default=262144)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10 or not 1 <= args.warm <= 100:
        parser.error('repeats must be 1..10, warm 1..100')
    binary = args.binary.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    identity = {
        'binary': str(binary), 'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'platform': platform.platform(), 'machine': platform.machine(),
        'source_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_status': subprocess.check_output(['git', 'status', '--short'], text=True),
        'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('src').rglob('*.rs'))},
        'cargo_lock_sha256': hashlib.sha256(Path('Cargo.lock').read_bytes()).hexdigest(),
        'rustc': subprocess.check_output(['rustc', '-Vv'], text=True),
        'protocol': 'separate processes, rotating mode order; one binary; first + all warm samples retained; no pooling',
        'commands': [],
    }
    (args.out / 'identity.json').write_text(json.dumps(identity, indent=2) + '\n')
    samples, medians, p95s, firsts = [], {'on': [], 'off': []}, {'on': [], 'off': []}, {'on': [], 'off': []}
    metadata = None
    expected_work = None
    representatives = []
    for repeat in range(args.repeats):
        for mode in (['off', 'on'] if repeat % 2 == 0 else ['on', 'off']):
            dest = args.out / f'r{repeat}-{mode}.json'
            command = [str(binary), args.backend, mode, str(dest.resolve()), str(args.rows), str(args.warm), '1', str(args.batch)]
            identity['commands'].append(command)
            (args.out / 'identity.json').write_text(json.dumps(identity, indent=2) + '\n')
            with (args.out / f'r{repeat}-{mode}.stdout.log').open('w') as out, (args.out / f'r{repeat}-{mode}.stderr.log').open('w') as err:
                result = subprocess.run(command, stdout=out, stderr=err, check=False)
            (args.out / f'r{repeat}-{mode}.exit.json').write_text(json.dumps({'exit_code': result.returncode, 'command': command}) + '\n')
            if result.returncode:
                raise RuntimeError(f'failed process retained: r{repeat}-{mode}, exit {result.returncode}')
            document = json.loads(dest.read_text())
            metadata = document['metadata']
            process_samples = document['samples']
            assert len(process_samples) == args.warm + 1
            for sample in process_samples:
                if expected_work is None:
                    expected_work = sample['work']
                assert sample['work'] == expected_work, 'work mismatch across samples/modes'
                sample['id'] = f'r{repeat}-' + sample['id']
                sample['repeat'] = repeat
                sample['source_file'] = dest.name
            warm = [s for s in process_samples if s['phase'] == 'warm']
            selected = sorted(warm, key=lambda s: s['wall_ns'])[math.ceil(len(warm) * .5) - 1]
            medians[mode].append(selected['wall_ns'])
            p95s[mode].append(nearest([s['wall_ns'] for s in warm], .95))
            firsts[mode].append(process_samples[0]['wall_ns'])
            if mode == 'on':
                representatives.append(selected)
            samples.extend(process_samples)
    selected = sorted(representatives, key=lambda s: s['wall_ns'])[math.ceil(len(representatives) * .5) - 1]
    changes = [(on / off - 1) * 100 for on, off in zip(medians['on'], medians['off'])]
    summary = {
        'process_warm_p50_ns': medians, 'process_warm_p95_ns': p95s, 'first_query_ns': firsts,
        'paired_p50_percent_change': changes,
        'paired_p50_percent_change_median': nearest(changes, .5),
        'default_sample_id': selected['id'], 'checked_work': expected_work,
        'limits': 'diagnostic perturbation only, no speedup claim; desktop load/clocks uncontrolled; first does not imply cold OS/driver caches',
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    metadata.update({
        'default_sample_id': selected['id'],
        'selection': 'actual on warm sample at median of per-process nearest-rank warm p50s; no stitched scopes or pooled processes',
        'study': summary, 'source_revision': identity['source_revision'], 'binary_sha256': identity['binary_sha256'],
    })
    (args.out / 'timeline.json').write_text(json.dumps({'format': 'cuberel-timeline-v1', 'metadata': metadata, 'samples': samples}, ensure_ascii=False) + '\n')
    hashes = '\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}' for p in sorted(args.out.iterdir()) if p.is_file())
    (args.out / 'SHA256SUMS').write_text(hashes + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, AssertionError, RuntimeError) as error:
        sys.exit(str(error))
