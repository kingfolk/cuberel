#!/usr/bin/env python3
"""Independent numerical audit of a finished F7 run (stdlib only).

Recomputes everything from the raw per-job *.stdout.csv files and compares
against the runner's process-summary.csv and analysis.json.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys

FIXTURES = ["primary", "scale8m", "batch64k", "no-null", "project-output"]
VARIANTS = ["cpu", "parent", "candidate"]
GATED = ["primary", "scale8m"]
PARITY = ["launches", "readback_calls", "readback_bytes", "allocation_calls",
          "allocation_bytes", "upload_bytes", "peak_host_bytes",
          "peak_device_bytes", "output_rows"]
NAME_RE = re.compile(r"^(.+)-r(\d+)-(cpu|parent|candidate)\.stdout\.csv$")


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures = []

    def ok(self, cond, msg):
        self.checks += 1
        if not cond:
            self.failures.append(msg)
        return cond

    def num(self, label, got, want):
        self.checks += 1
        if got is None or want is None:
            if not (got is None and want is None):
                self.failures.append(f"{label}: recomputed={got!r} runner={want!r}")
            return
        try:
            g, w = float(got), float(want)
        except (TypeError, ValueError):
            self.failures.append(f"{label}: non-numeric recomputed={got!r} runner={want!r}")
            return
        if not math.isclose(g, w, rel_tol=1e-9, abs_tol=0.0):
            self.failures.append(f"{label}: recomputed={g!r} runner={w!r}")

    def boolean(self, label, got, want):
        self.checks += 1
        if not (isinstance(want, bool) and got is want):
            self.failures.append(f"{label}: recomputed={got!r} runner={want!r}")


def nearest_rank(values, q):
    s = sorted(values)
    n = len(s)
    return s[max(1, math.ceil(q * n)) - 1]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = os.path.abspath(args.run_dir)
    out = args.out or os.path.join(run, "independent-audit.json")
    if os.path.exists(out):
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2

    A = Audit()

    # 1. discover jobs
    found = {}
    for name in sorted(os.listdir(run)):
        m = NAME_RE.match(name)
        if m:
            found[(m.group(1), int(m.group(2)), m.group(3))] = name
    unexpected = sorted({k[0] for k in found} - set(FIXTURES))
    A.ok(not unexpected, f"unexpected fixtures: {unexpected}")
    repeats_set = sorted({k[1] for k in found})
    R = max(repeats_set) if repeats_set else 0
    A.ok(R > 0 and repeats_set == list(range(1, R + 1)), f"repeat numbering not 1..R: {repeats_set}")

    jobs = {}
    candidate_argvs = []
    warm_counts = set()
    for fx in FIXTURES:
        for r in range(1, R + 1):
            for v in VARIANTS:
                key = (fx, r, v)
                tag = f"{fx}-r{r}-{v}"
                if not A.ok(key in found, f"missing job {tag}"):
                    continue
                base = found[key][: -len(".stdout.csv")]
                cmd_path = os.path.join(run, base + ".command.json")
                if not A.ok(os.path.exists(cmd_path), f"{tag}: missing command.json"):
                    continue
                cmd = load_json(cmd_path)
                if v == "candidate":
                    candidate_argvs.append(cmd.get("argv") or [])
                A.ok(cmd.get("exit_code") == 0, f"{tag}: exit_code={cmd.get('exit_code')!r}")
                planned = cmd.get("sha256")
                A.ok(isinstance(planned, str) and planned != "", f"{tag}: no planned sha256")
                A.ok(cmd.get("sha256_before") == planned, f"{tag}: sha256_before != planned")
                A.ok(cmd.get("sha256_after") == planned, f"{tag}: sha256_after != planned")
                with open(os.path.join(run, found[key]), newline="") as f:
                    rows = list(csv.DictReader(f))
                A.ok(len(rows) >= 2, f"{tag}: only {len(rows)} rows")
                if len(rows) < 2:
                    continue
                warm_counts.add(len(rows) - 1)
                total = [float(x["total_ms"]) for x in rows]
                warm = total[1:]
                jobs[key] = {
                    "rows": rows,
                    "first": total[0],
                    "p50": nearest_rank(warm, 0.5),
                    "p95": nearest_rank(warm, 0.95),
                    "n_warm": len(warm),
                }
    A.ok(len(warm_counts) == 1, f"inconsistent warm counts: {sorted(warm_counts)}")
    W = next(iter(warm_counts)) if len(warm_counts) == 1 else None

    # 3. per fixture/variant
    fv = {}
    for fx in FIXTURES:
        for v in VARIANTS:
            ps = [jobs[(fx, r, v)] for r in range(1, R + 1) if (fx, r, v) in jobs]
            if not ps:
                continue
            p50 = [p["p50"] for p in ps]
            fv[(fx, v)] = {
                "processes": len(ps),
                "median_of_p50_ms": statistics.median(p50),
                "min_p50_ms": min(p50),
                "max_p50_ms": max(p50),
                "median_of_p95_ms": statistics.median(p["p95"] for p in ps),
                "median_first_ms": statistics.median(p["first"] for p in ps),
            }

    # 4. paired ratios
    paired = {}
    for fx in FIXTURES:
        for name, den in (("candidate_over_cpu", "cpu"), ("candidate_over_parent", "parent")):
            per = {}
            for r in range(1, R + 1):
                c, d = jobs.get((fx, r, "candidate")), jobs.get((fx, r, den))
                if c and d:
                    per[r] = c["p50"] / d["p50"]
            if per:
                vals = list(per.values())
                paired[(fx, name)] = {"per_repeat": per, "median": statistics.median(vals),
                                      "min": min(vals), "max": max(vals)}

    # 5. gate
    gate = {}
    for fx in GATED:
        cand = fv.get((fx, "candidate"))
        cpu = fv.get((fx, "cpu"))
        pr = paired.get((fx, "candidate_over_cpu"))
        if cand and cpu and pr:
            a = all(x <= 0.90 for x in pr["per_repeat"].values())
            b = cand["max_p50_ms"] < cpu["min_p50_ms"]
            gate[fx] = {"every_repeat_candidate_le_0_90_cpu": a,
                        "max_candidate_p50_lt_min_cpu_p50": b}
        else:
            gate[fx] = {"every_repeat_candidate_le_0_90_cpu": False,
                        "max_candidate_p50_lt_min_cpu_p50": False}
            A.ok(False, f"gate inputs missing for {fx}")
    gate_passed = all(g["every_repeat_candidate_le_0_90_cpu"] and
                      g["max_candidate_p50_lt_min_cpu_p50"] for g in gate.values())

    # 6a. process-summary.csv
    ps_path = os.path.join(run, "process-summary.csv")
    if A.ok(os.path.exists(ps_path), "process-summary.csv missing"):
        with open(ps_path, newline="") as f:
            prow = list(csv.DictReader(f))
        A.ok(len(prow) == len(jobs), f"process-summary rows={len(prow)} jobs={len(jobs)}")
        seen = set()
        for row in prow:
            key = (row["fixture"], int(row["repeat"]), row["variant"])
            seen.add(key)
            tag = "process-summary %s-r%d-%s" % key
            j = jobs.get(key)
            if not A.ok(j is not None, f"{tag}: no raw job"):
                continue
            A.num(tag + " first_ms", j["first"], row["first_ms"])
            A.num(tag + " warm_p50_ms", j["p50"], row["warm_p50_ms"])
            A.num(tag + " warm_p95_ms", j["p95"], row["warm_p95_ms"])
            A.num(tag + " n_warm", j["n_warm"], row["n_warm"])
        A.ok(seen == set(jobs), "process-summary job set differs from raw jobs")

    # 6b. analysis.json
    an_path = os.path.join(run, "analysis.json")
    if A.ok(os.path.exists(an_path), "analysis.json missing"):
        an = load_json(an_path)
        A.num("analysis repeats", R, an.get("repeats"))
        A.boolean("analysis complete", True, an.get("complete"))
        for fx in FIXTURES:
            fa = an.get("fixtures", {}).get(fx)
            if not A.ok(fa is not None, f"analysis: fixture {fx} missing"):
                continue
            for v in VARIANTS:
                got, want = fv.get((fx, v)), fa.get("variants", {}).get(v)
                if not A.ok(got is not None and want is not None, f"analysis {fx}/{v} missing"):
                    continue
                for k, val in got.items():
                    A.num(f"analysis {fx}/{v} {k}", val, want.get(k))
            for name in ("candidate_over_cpu", "candidate_over_parent"):
                got = paired.get((fx, name))
                want = fa.get("paired", {}).get(name)
                if not A.ok(got is not None and want is not None, f"analysis {fx}/{name} missing"):
                    continue
                A.ok(set(str(k) for k in got["per_repeat"]) == set(want.get("per_repeat", {})),
                     f"analysis {fx}/{name} repeat keys differ")
                for r, val in got["per_repeat"].items():
                    A.num(f"analysis {fx}/{name} repeat {r}", val, want.get("per_repeat", {}).get(str(r)))
                for k in ("median", "min", "max"):
                    A.num(f"analysis {fx}/{name} {k}", got[k], want.get(k))
        for fx in GATED:
            for k, val in gate[fx].items():
                A.boolean(f"analysis gate {fx}/{k}", val, an.get("gate", {}).get(fx, {}).get(k))
        A.boolean("analysis gate_passed", gate_passed, an.get("gate_passed"))

    # 7. parent/candidate counter parity. A candidate run with the harness
    # preset executes differently from the parent by design (larger window,
    # row fragments on CPU), so parity is skipped only when every candidate
    # argv carries --preset and the runner recorded the same decision.
    presets = {argv[argv.index("--preset") + 1] if "--preset" in argv[:-1] else None
               for argv in candidate_argvs}
    A.ok(len(presets) <= 1, f"candidate argvs disagree on --preset: {sorted(map(str, presets))}")
    preset = next(iter(presets)) if len(presets) == 1 else None
    runner = load_json(os.path.join(run, "run.json"))
    A.ok(runner.get("counter_parity", True) == (preset is None),
         f"runner counter_parity={runner.get('counter_parity')!r} but candidate preset={preset!r}")
    parity_skipped = 0
    for fx in FIXTURES:
        for r in range(1, R + 1):
            p, c = jobs.get((fx, r, "parent")), jobs.get((fx, r, "candidate"))
            if not (p and c):
                continue
            A.ok(len(p["rows"]) == len(c["rows"]), f"parity {fx}-r{r}: row count differs")
            if preset is not None:
                parity_skipped += len(c["rows"]) * len(PARITY)
                continue
            for i, (rp, rc) in enumerate(zip(p["rows"], c["rows"])):
                for col in PARITY:
                    A.ok(col in rp and col in rc and rp[col] == rc[col],
                         f"parity {fx}-r{r} sample {i} {col}: parent={rp.get(col)!r} candidate={rc.get(col)!r}")

    # 8. output
    def ser(d):
        return {f"{k[0]}/{k[1]}": v for k, v in d.items()}

    result = {
        "run_dir": run,
        "repeats": R,
        "warm": W,
        "checks": A.checks,
        "candidate_preset": preset,
        "parity_checks_skipped": parity_skipped,
        "failures": A.failures,
        "tables": {
            "per_process": {f"{k[0]}-r{k[1]}-{k[2]}": {x: v[x] for x in ("first", "p50", "p95", "n_warm")}
                            for k, v in jobs.items()},
            "per_fixture_variant": ser(fv),
            "paired": ser(paired),
        },
        "gate": {"per_fixture": gate, "gate_passed": gate_passed},
    }
    with open(out, "x") as f:
        json.dump(result, f, indent=2)
    print(f"checks={A.checks} failures={len(A.failures)} gate_passed={gate_passed}"
          + (f" candidate_preset={preset} parity_checks_skipped={parity_skipped}" if preset else ""))
    for m in A.failures[:20]:
        print("FAIL:", m, file=sys.stderr)
    return 1 if A.failures else 0


if __name__ == "__main__":
    sys.exit(main())
