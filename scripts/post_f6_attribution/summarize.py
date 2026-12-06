#!/usr/bin/env python3
"""Summarize an R0 post-F6 run directory: scope unions, per-window phases, native buffers.

Host journal and native completion handlers share the process-local host clock
(`registered_ns`/`callback_ns`); GPU start/end use a separate clock and are only
used as durations. Nested scopes overlap and must not be summed.
"""
import argparse
import collections
import json
from pathlib import Path
import statistics


def union(intervals):
    total, start, end = 0, None, None
    for s, e in sorted(intervals):
        if start is None or s > end:
            if start is not None:
                total += end - start
            start, end = s, e
        else:
            end = max(end, e)
    return total + (end - start if start is not None else 0)


def span(e):
    return e["end_ns"] - e["start_ns"]


def summarize_sample(host, native):
    events = host["events"]
    execute = [e for e in events if e["name"] == "sql_execute"]
    windows = [e for e in events if e["name"] == "window_run"]
    by_name = collections.defaultdict(list)
    for e in events:
        by_name[e["name"]].append(e)
    scopes = {name: {"count": len(items), "sum_ns": sum(map(span, items)),
                     "union_ns": union([(e["start_ns"], e["end_ns"]) for e in items]),
                     "bytes": sum(e["bytes"] for e in items),
                     "threads": sorted({e["thread"] for e in items})}
              for name, items in by_name.items()}

    def per_window(name):
        return [sum(span(e) for e in by_name[name] if w["start_ns"] <= e["start_ns"] < w["end_ns"])
                for w in windows]

    phases = {name: {"median_ns": statistics.median(values), "total_ns": sum(values)}
              for name in ("window_submit", "metal_write_wait", "client_sync_await",
                           "client_read_dispatch", "metal_write_copy", "value_owned_copy",
                           "validity_encode")
              for values in [per_window(name)]}
    buffers = native["buffers"]
    work = [b for b in buffers if b["ops"] > 0]
    signal = [b for b in buffers if b["ops"] == 0]
    waits = collections.Counter()
    for e in by_name["metal_event_wait"]:
        waits[e["thread"]] += span(e)
    return {
        "sample": host["sample"], "dropped_host_events": host["dropped"],
        "sql_execute_ns": span(execute[0]) if execute else None,
        "windows": len(windows),
        "window_gap_ns": sum(b["start_ns"] - a["end_ns"] for a, b in zip(windows, windows[1:])),
        "scopes": scopes, "per_window": phases,
        "event_wait_ns_by_thread": dict(waits),
        "native": {
            "dropped": native["dropped"], "pending": native["pending"],
            "work_buffers": len(work), "signal_buffers": len(signal),
            "dispatch_ops": sum(b["ops"] for b in buffers),
            "work_gpu_union_ns": union([(b["gpu_start_ns"], b["gpu_end_ns"]) for b in work]),
            "work_gpu_span_ns": max(b["gpu_end_ns"] for b in work) - min(b["gpu_start_ns"] for b in work),
            "work_gpu_interval_median_ns": statistics.median(b["gpu_end_ns"] - b["gpu_start_ns"] for b in work),
            "work_commit_to_callback_median_ns": statistics.median(b["callback_ns"] - b["registered_ns"] for b in work),
            "signal_commit_to_callback_median_ns": statistics.median(b["callback_ns"] - b["registered_ns"] for b in signal),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    host = [json.loads(line) for line in (args.run / "runtime.jsonl").read_text().splitlines()]
    native = {n["sample"]: n for n in map(json.loads, (args.run / "runtime.native.jsonl").read_text().splitlines())}
    run = json.loads((args.run / "run.json").read_text())
    latency = collections.defaultdict(list)
    for row in run["rows"]:
        latency[row["job"]].append(float(row["total_ms"]))
    data = {"format": "post-f6-summary-v1", "complete": run["complete"], "latency_total_ms": latency,
            "samples": [summarize_sample(h, native[h["sample"]]) for h in host]}
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
