"""Strict offline validation and interval summaries for native completion traces."""
import json
from pathlib import Path


TOP_KEYS = {"sample", "dropped", "pending", "drain_ns", "buffers"}
BUFFER_KEYS = {"id", "ops", "registered_ns", "callback_ns", "completed",
               "gpu_start_ns", "gpu_end_ns", "kernel_start_ns", "kernel_end_ns"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _int(value, label, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"{label} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


def _counter(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError(f"CSV {key} must be a decimal string")
    return int(value)


def _union(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0
    for next_start, next_end in ordered[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def parse_native(path, warm, rows, host_records):
    """Validate JSONL trace against runtime CSV/host spans and summarize samples."""
    if type(warm) is not int or warm < 0:
        raise ValueError("warm must be a nonnegative integer")
    if len(rows) != warm + 1 or len(host_records) != warm + 1:
        raise ValueError("rows and host_records must each contain warm + 1 samples")
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as error:
        raise ValueError(f"missing native trace: {path}") from error
    if len(lines) != warm + 1:
        raise ValueError(f"native trace must contain exactly {warm + 1} records")
    summaries = []
    for sample, (line, row, host_record) in enumerate(zip(lines, rows, host_records)):
        try:
            obj = json.loads(line, object_pairs_hook=_unique_object,
                             parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"invalid constant {token}")))
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"invalid native JSON at sample {sample}: {error}") from error
        if not isinstance(obj, dict) or set(obj) != TOP_KEYS:
            raise ValueError(f"sample {sample} must contain exactly {', '.join(sorted(TOP_KEYS))}")
        if type(obj["sample"]) is not int or obj["sample"] != sample:
            raise ValueError(f"native sample sequence mismatch at {sample}")
        if _int(obj["dropped"], "dropped") != 0 or _int(obj["pending"], "pending") != 0:
            raise ValueError(f"sample {sample} has dropped or pending callbacks")
        drain = _int(obj["drain_ns"], "drain_ns")
        buffers = obj["buffers"]
        if not isinstance(buffers, list):
            raise ValueError(f"sample {sample} buffers must be an array")
        ids, gpu_work, gpu_signal, gpu_all, cpu_intervals = set(), [], [], [], []
        work = signal = dispatches = unavailable = 0
        for entry in buffers:
            if not isinstance(entry, dict) or set(entry) != BUFFER_KEYS:
                raise ValueError(f"sample {sample} buffer must contain exactly {', '.join(sorted(BUFFER_KEYS))}")
            ident = _int(entry["id"], "buffer id", positive=True)
            if ident in ids:
                raise ValueError(f"sample {sample} duplicate buffer id {ident}")
            ids.add(ident)
            ops = _int(entry["ops"], "buffer ops")
            registered = _int(entry["registered_ns"], "registered_ns")
            callback = _int(entry["callback_ns"], "callback_ns")
            if registered > callback or entry["completed"] is not True:
                raise ValueError(f"sample {sample} invalid callback/completion state")
            gs = _int(entry["gpu_start_ns"], "gpu_start_ns", positive=True)
            ge = _int(entry["gpu_end_ns"], "gpu_end_ns", positive=True)
            if ge < gs:
                raise ValueError(f"sample {sample} GPU end precedes start")
            pair = (entry["kernel_start_ns"], entry["kernel_end_ns"])
            if pair == (None, None):
                unavailable += 1
            else:
                cs = _int(pair[0], "kernel_start_ns", positive=True)
                ce = _int(pair[1], "kernel_end_ns", positive=True)
                if ce < cs:
                    raise ValueError(f"sample {sample} kernel end precedes start")
                cpu_intervals.append((cs, ce))
            gpu_all.append((gs, ge))
            if ops:
                work += 1
                dispatches += ops
                gpu_work.append((gs, ge))
            else:
                signal += 1
                gpu_signal.append((gs, ge))
        if ids != set(range(1, len(ids) + 1)):
            raise ValueError(f"sample {sample} buffer IDs must be contiguous from 1")
        launches = _counter(row, "launches")
        if dispatches != launches:
            raise ValueError(f"sample {sample} native ops do not match CSV launches")
        host_obj, events = host_record
        counts = {name: sum(1 for event in events if event["name"] == name)
                  for name in ("metal_flush", "metal_flush_work", "metal_flush_signal")}
        if (len(buffers) != counts["metal_flush"] or work != counts["metal_flush_work"]
                or signal != counts["metal_flush_signal"]):
            raise ValueError(f"sample {sample} native buffer counts do not match host flush events")
        all_intervals = gpu_all
        summaries.append({
            "sample": sample, "phase": "first" if sample == 0 else "warm",
            "work_buffers": work, "signal_buffers": signal, "dispatches": dispatches,
            "gpu_work_union_ns": _union(gpu_work), "gpu_signal_union_ns": _union(gpu_signal),
            "gpu_all_union_ns": _union(all_intervals),
            "gpu_work_span_ns": max((b for _, b in gpu_work), default=0) - min((a for a, _ in gpu_work), default=0) if gpu_work else 0,
            "gpu_all_span_ns": max((b for _, b in all_intervals), default=0) - min((a for a, _ in all_intervals), default=0) if all_intervals else 0,
            "cpu_schedule_union_ns": None if unavailable else _union(cpu_intervals),
            "cpu_schedule_unavailable_buffers": unavailable, "callback_drain_ns": drain,
        })
    return summaries
