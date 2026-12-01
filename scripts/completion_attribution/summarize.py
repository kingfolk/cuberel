#!/usr/bin/env python3
"""Regenerate process-level tables without pooling runs or subtracting medians."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from study import TRACE_NAMES, VARIANTS, percentile

HOST_METRICS = ("profile_validity_expand_ns", "profile_value_encode_ns",
                "profile_validity_encode_ns", "profile_runtime_upload_ns",
                "profile_completion_sync_ns")
DERIVED = ("sync_queue_union", "write_wait_union", "sync_queue_overlap_write_wait",
           "sync_queue_overlap_metal_launch", "sync_queue_overlap_metal_initialize",
           "sync_queue_overlap_metal_write_copy")


def distribution(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("missing or nonfinite observations")
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "process_values": values}


def hierarchy(process_samples):
    """Nearest-rank p50 inside each process, then median across processes."""
    return distribution([percentile(process_samples[k], .5) for k in sorted(process_samples)])


def paired(base, candidate):
    if set(base) != set(candidate) or not base or any(v <= 0 for v in base.values()):
        raise ValueError("missing paired process or nonpositive baseline")
    return distribution([100 * (candidate[k] / base[k] - 1) for k in sorted(base)])


def combined(left, right):
    if set(left) != set(right):
        raise ValueError("missing paired query component")
    # The two client clone scopes are distinct, sequential calls in this protocol.
    return {k: left[k] + right[k] for k in left}


def load_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(out):
    if not (out / "COMPLETE").is_file():
        raise ValueError("strict study validation must complete first")
    metadata = json.loads((out / "environment.json").read_text())
    manifest = json.loads((out / "workload-manifest.json").read_text())
    cases = [case["id"] for case in manifest["cases"]]
    repeats, warm = metadata["repeats"], metadata["warm_samples"]
    process = load_csv(out / "summary.csv")
    samples = load_csv(out / "samples.csv")
    traces = load_csv(out / "trace-summary.csv")
    expected_processes = {(c, r, v) for c in cases for r in range(1, repeats+1) for v in VARIANTS}
    proc = {(r["case_id"], int(r["repeat"]), r["variant"]): r for r in process}
    if len(proc) != len(process) or set(proc) != expected_processes:
        raise ValueError("missing or duplicate process summary")
    expected_samples = {(c, r, v, s) for c, r, v in expected_processes for s in range(warm+1)}
    sample = {(r["case_id"], int(r["repeat"]), r["variant"], int(r["sample"])): r for r in samples}
    if len(sample) != len(samples) or set(sample) != expected_samples:
        raise ValueError("missing or duplicate sample")
    events = (*TRACE_NAMES, *DERIVED)
    expected_trace = {(c, r, s, name) for c in cases for r in range(1,repeats+1)
                      for s in range(warm+1) for name in events}
    trace = {(r["case_id"], int(r["repeat"]), int(r["sample"]), r["event"]): r for r in traces}
    if len(trace) != len(traces) or set(trace) != expected_trace:
        raise ValueError("missing, extra or duplicate trace metric")
    tables = {"method": "Per-process nearest-rank warm p50, then median across processes; no pooling. Trace scopes may nest/overlap. Combined client scopes are summed within each query before quantiles.",
              "study_sha256": metadata["study_sha256"], "summarize_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "repeats": repeats, "warm_samples": warm, "cases": {}}
    for case in cases:
        q = {}
        for variant in VARIANTS:
            rs = [proc[(case,r,variant)] for r in range(1,repeats+1)]
            q[variant] = {key: distribution([float(row[field]) for row in rs])
                          for key,field in (("warm_p50_ms","warm_p50_total_ms"),
                                            ("warm_p95_ms","warm_p95_total_ms"),
                                            ("first_ms","first_total_ms"))}
        deltas = {}
        for left,right in (("stock-off","stock-host"),("stock-host","probe-disabled"),("probe-disabled","probe-enabled")):
            deltas[f"{right}_versus_{left}_percent"] = paired(
                {r:float(proc[(case,r,left)]["warm_p50_total_ms"]) for r in range(1,repeats+1)},
                {r:float(proc[(case,r,right)]["warm_p50_total_ms"]) for r in range(1,repeats+1)})
        timing = {}
        for name in events:
            groups = {r:[int(trace[(case,r,s,name)]["total_ns"])/1e6 for s in range(1,warm+1)] for r in range(1,repeats+1)}
            counts = [int(trace[(case,r,s,name)]["count"]) for r in range(1,repeats+1) for s in range(1,warm+1)]
            timing[name] = {**hierarchy(groups), "warm_count_min":min(counts), "warm_count_max":max(counts)}
        clone_groups, shares = {}, {}
        for r in range(1,repeats+1):
            first = {s:int(trace[(case,r,s,"client_clone1")]["total_ns"])/1e6 for s in range(1,warm+1)}
            second = {s:int(trace[(case,r,s,"client_clone2")]["total_ns"])/1e6 for s in range(1,warm+1)}
            clone_groups[r] = list(combined(first, second).values())
            shares[r] = []
            for s in range(1,warm+1):
                overlap = int(trace[(case,r,s,"sync_queue_overlap_write_wait")]["total_ns"])
                queue = int(trace[(case,r,s,"sync_queue_union")]["total_ns"])
                if overlap > queue or (queue == 0 and overlap != 0):
                    raise ValueError("invalid queue intersection")
                shares[r].append(100*overlap/queue if queue else 0.)
        # Legacy clone scopes remain zero in the owned-input path.
        timing["combined_client_scopes_ms"] = hierarchy(clone_groups)
        host = {variant:{name:hierarchy({r:[int(sample[(case,r,variant,s)][name])/1e6 for s in range(1,warm+1)] for r in range(1,repeats+1)}) for name in HOST_METRICS} for variant in ("stock-host","probe-disabled","probe-enabled")}
        tables["cases"][case] = {"query":q, "paired_deltas":deltas, "trace_ms":timing,
                                "sync_queue_write_wait_share_percent":hierarchy(shares), "host_ms":host}
    native = load_csv(out / "native-summary.csv")
    expected_native = {(c,r,s) for c in cases for r in range(1,repeats+1) for s in range(warm+1)}
    native_map = {(r['case_id'],int(r['repeat']),int(r['sample'])):r for r in native}
    if len(native_map)!=len(native) or set(native_map)!=expected_native:
        raise ValueError('missing or duplicate native summary')
    for case in cases:
        metrics={}
        for field in native[0]:
            if field in ('case_id','repeat','sample','phase'):continue
            values=[native_map[(case,r,s)][field] for r in range(1,repeats+1) for s in range(1,warm+1)]
            if any(v=='' for v in values):
                metrics[field]=None
                continue
            scale=1e6 if field.endswith('_ns') else 1
            metrics[field]=hierarchy({r:[int(native_map[(case,r,s)][field])/scale for s in range(1,warm+1)] for r in range(1,repeats+1)})
        tables['cases'][case]['native'] = metrics
    tables['native_time_units']='Fields ending _ns are summarized in ms; counts stay counts. GPU intervals are command-buffer durations, not shader busy time. Native/host clock domains are not mixed.'
    (out / "tables.json").write_text(json.dumps(tables,indent=2,allow_nan=False)+"\n")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    summarize(args.out)
    print(args.out / "tables.json")
