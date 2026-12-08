#!/usr/bin/env python3
"""Export cuberel-timeline-v1 samples as Chrome Trace Event JSON for Perfetto.

Open the output at https://ui.perfetto.dev (Open trace file) or chrome://tracing.
Perfetto parses the file locally in the browser; nothing is uploaded unless the
user explicitly shares it.

Mapping (no timestamps are invented, shifted or extended):

* One Perfetto process per sample. Application spans and correlated runtime
  events share the sample's query-host clock, so they live in the same process.
* Native GPU command buffers aligned to the query clock (native_clock.alignment
  == "query_host") join the sample's process with a "GPU 忙碌" counter, so GPU
  idle time lines up with host work. Unaligned (older) captures keep a separate
  process whose name says so; do not read host/GPU overlap across the two.
* Slices nest only under their *recorded* parent. Overlapping intervals and
  spans whose parent sits on another track get separate lanes, so Perfetto's
  visual depth never implies an unrecorded parent/child relation.
* Unfinished spans become instant markers instead of being stretched.
* Begin/End events (not X/dur) keep nesting exact after Perfetto's ns rounding.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import query_flamechart as timeline  # noqa: E402  (shared validator)


ROLE_QUERY = "查询流程"
ROLE_REQUEST = "请求执行（主机）"
ROLE_HOST = "主机处理"
ROLE_ORDER = {ROLE_QUERY: 0, ROLE_REQUEST: 1, ROLE_HOST: 2}
GPU_CLOCK_WARNING = "独立 GPU 时钟，未与主机对齐"
GPU_CLOCK_ALIGNED = "已对齐到查询主机时钟"


def _us(ns):
    # Chrome trace timestamps are microseconds; keep ns precision as a fraction.
    return ns / 1000


def _role(span):
    if span["thread"] == "async":
        return ROLE_QUERY
    if span["request_id"] is not None:
        return ROLE_REQUEST
    return ROLE_HOST


class _Lanes:
    """Assign intervals to lanes where each lane is a properly nested stack.

    An interval may only nest under the lane's open top if that top is its
    recorded parent; otherwise it needs a lane whose stack is empty.
    """

    def __init__(self):
        self.stacks = []  # per lane: list of (key, end_ns)
        self.events = []  # per lane: list of (ns, order, phase, item)

    def place(self, key, parent_key, start, end, item):
        for lane, stack in enumerate(self.stacks):
            # Close intervals that ended by `start`, unless it is a zero-length
            # child sitting exactly at its own parent's end.
            while stack and stack[-1][1] <= start and not (stack[-1][0] == parent_key and end <= stack[-1][1]):
                popped = stack.pop()
                self.events[lane].append((popped[1], "E", popped[0]))
            if not stack or (stack[-1][0] == parent_key and end <= stack[-1][1]):
                stack.append((key, end))
                self.events[lane].append((start, "B", item))
                return lane
        self.stacks.append([(key, end)])
        self.events.append([(start, "B", item)])
        return len(self.stacks) - 1

    def finish(self):
        for lane, stack in enumerate(self.stacks):
            while stack:
                popped = stack.pop()
                self.events[lane].append((popped[1], "E", popped[0]))
        return self.events


def _sort_key(start, end, key):
    # Parents first on ties: earlier start, then longer interval, then id.
    return (start, -end, key)


class _Builder:
    def __init__(self):
        self.events = []
        self.next_tid = 1

    def meta(self, pid, tid, name, value):
        event = {"ph": "M", "pid": pid, "name": name, "args": value}
        if tid is not None:
            event["tid"] = tid
        self.events.append(event)

    def counter(self, pid, name, intervals):
        """Number of simultaneously open closed intervals (open ones are skipped)."""
        changes = {}
        for item in intervals:
            if item["end_ns"] is None:
                continue
            changes[item["start_ns"]] = changes.get(item["start_ns"], 0) + 1
            changes[item["end_ns"]] = changes.get(item["end_ns"], 0) - 1
        depth = 0
        for ns in sorted(changes):
            depth += changes[ns]
            self.events.append({"ph": "C", "pid": pid, "ts": _us(ns), "name": name, "args": {"depth": depth}})

    def emit_group(self, pid, track_name, sort_base, items, make_slice):
        """items: (key, parent_key, start, end, payload). Open intervals -> instants."""
        lanes = _Lanes()
        instants = []
        closed = []
        for item in items:
            key, parent_key, start, end, payload = item
            if end is None:
                instants.append(item)
            else:
                closed.append(item)
        closed.sort(key=lambda item: _sort_key(item[2], item[3], item[0]))
        for key, parent_key, start, end, payload in closed:
            lanes.place(key, parent_key, start, end, payload)
        lane_events = lanes.finish()
        if not lane_events and instants:
            lane_events = [[]]
        for lane, sequence in enumerate(lane_events):
            tid = self.next_tid
            self.next_tid += 1
            label = track_name if lane == 0 else f"{track_name} #{lane + 1}"
            self.meta(pid, tid, "thread_name", {"name": label})
            self.meta(pid, tid, "thread_sort_index", {"sort_index": sort_base + lane})
            for ns, phase, payload in sequence:
                if phase == "B":
                    name, cat, args = make_slice(payload)
                    self.events.append({"ph": "B", "pid": pid, "tid": tid, "ts": _us(ns),
                                        "name": name, "cat": cat, "args": args})
                else:
                    self.events.append({"ph": "E", "pid": pid, "tid": tid, "ts": _us(ns)})
            if lane == 0:
                for key, parent_key, start, end, payload in instants:
                    name, cat, args = make_slice(payload)
                    args = dict(args, 未结束="end 未记录；不延长到查询结束")
                    self.events.append({"ph": "i", "s": "t", "pid": pid, "tid": tid, "ts": _us(start),
                                        "name": f"{name}（未结束）", "cat": cat, "args": args})


def _span_args(sample, span, help_catalog):
    args = {"span_id": span["id"], "parent_id": span["parent_id"], "thread": span["thread"]}
    for field in ("partition", "request_id", "fragment"):
        if span[field] is not None:
            args[field] = span[field]
    if span["end_ns"] is not None:
        args["duration_ns"] = span["end_ns"] - span["start_ns"]
    if span.get("cpu_ns") is not None:
        # Thread CPU time: near 100% of wall = computing, low = waiting/blocked.
        args["cpu_ns"] = span["cpu_ns"]
        wall = span["end_ns"] - span["start_ns"]
        if wall > 0:
            args["cpu_pct_of_wall"] = round(100 * span["cpu_ns"] / wall, 1)
    source = span.get("source")
    if source:
        args["function"] = source["function"]
        args["source"] = f"{source['file']}:{source['line']}"
        if source["operation"]:
            args["operation"] = source["operation"]
    help_entry = help_catalog.get(span["name"])
    if help_entry:
        args["说明"] = help_entry["summary"]
    if span["parent_id"] is None:
        args.update({"sample": sample["id"], "phase": sample["phase"], "wall_ns": sample["wall_ns"]})
        if "result" in sample:
            args["result"] = sample["result"]
        for name, value in sorted((sample.get("work") or {}).items()):
            args[f"work.{name}"] = value
    return args


def _event_args(event, app_by_id):
    args = {"event_id": event["id"], "kind": event["kind"], "thread": event["thread"]}
    for field in ("parent_id", "related_event_id", "end_thread", "detail", "request_id", "partition"):
        if event.get(field) is not None:
            args[field] = event[field]
    if event["bytes"]:
        args["bytes"] = event["bytes"]
        if event["end_ns"] is not None and event["end_ns"] > event["start_ns"]:
            args["GB_per_s"] = round(event["bytes"] / (event["end_ns"] - event["start_ns"]), 3)
    if event["end_ns"] is not None:
        args["duration_ns"] = event["end_ns"] - event["start_ns"]
    host = event["host_span_id"]
    if host is not None:
        args["host_span_id"] = host
        args["host_span"] = app_by_id[host]["name"]
    return args


def export_sample(builder, sample, pid, help_catalog, track_mode):
    trace = sample["trace"]
    spans = trace["spans"]
    label = f"{sample['id']} · {sample['phase']} · {sample['wall_ns'] / 1e6:.3f} ms"
    builder.meta(pid, None, "process_name", {"name": label})
    builder.meta(pid, None, "process_sort_index", {"sort_index": pid})
    labels = {"sample": sample["id"], "phase": sample["phase"], "query_id": trace["query_id"],
              "dropped": trace["dropped"], "open_spans": trace["open_spans"], "sealed": trace["sealed"],
              "containment_violations": trace.get("containment_violations", 0)}
    builder.meta(pid, None, "process_labels", {"labels": ", ".join(f"{k}={v}" for k, v in labels.items())})

    groups = {}
    for span in spans:
        group = _role(span) if track_mode == "role" else span["thread"]
        groups.setdefault(group, []).append(span)
    if track_mode == "role":
        ordered = sorted(groups, key=lambda name: ROLE_ORDER[name])
    else:
        ordered = sorted(groups, key=lambda name: (name != "async", name))
    sort_base = 0
    for group in ordered:
        items = [(s["id"], s["parent_id"], s["start_ns"], s["end_ns"], s) for s in groups[group]]
        builder.emit_group(pid, f"应用 · {group}", sort_base, items,
                           lambda s: (s["name"], "application", _span_args(sample, s, help_catalog)))
        sort_base += 100

    runtime = sample.get("runtime")
    if not runtime:
        return 0
    app_by_id = {span["id"]: span for span in spans}
    by_track = {}
    for event in runtime["events"]:
        if event["kind"] == "queue":
            track = f"运行时队列 · {event['thread']} → {event['end_thread'] or '?'}"
        else:
            track = f"运行时 · {event['thread']}"
        by_track.setdefault(track, []).append(event)
    for track in sorted(by_track, key=lambda name: (name.startswith("运行时队列"), name)):
        items = [(("rt", e["id"]), None if e["parent_id"] is None else ("rt", e["parent_id"]),
                  e["start_ns"], e["end_ns"], e) for e in by_track[track]]
        builder.emit_group(pid, track, sort_base, items,
                           lambda e: (e["name"], f"runtime.{e['kind']}", _event_args(e, app_by_id)))
        sort_base += 100
        if track.startswith("运行时队列"):
            builder.counter(pid, track.replace("运行时队列", "队列深度", 1), by_track[track])
    return len(runtime["commands"])


def _aligned(sample):
    clock = (sample.get("runtime") or {}).get("native_clock")
    return clock is not None and clock["alignment"] == "query_host"


def export_gpu(builder, sample, pid):
    runtime = sample["runtime"]
    events = runtime["events"]
    aligned = _aligned(sample)
    clock = GPU_CLOCK_ALIGNED if aligned else GPU_CLOCK_WARNING
    if not aligned:
        builder.meta(pid, None, "process_name", {"name": f"{sample['id']} · GPU 命令缓冲区（{GPU_CLOCK_WARNING}）"})
        builder.meta(pid, None, "process_sort_index", {"sort_index": pid})
        builder.meta(pid, None, "process_labels", {"labels": f"native_origin_ns={runtime['native_clock']['origin_ns']}, "
                                                             "x 轴是相对 native origin 的 GPU 时间，不是查询主机时钟"})
    items = []
    for command in runtime["commands"]:
        if command["gpu_start_ns"] is None:
            continue
        items.append((("cmd", command["id"]), None, command["gpu_start_ns"], command["gpu_end_ns"], command))

    def make(command):
        kernels = [events[d["event_id"]].get("detail") or events[d["event_id"]]["name"] for d in command["dispatches"]]
        args = {"command_id": command["id"], "dispatches": command["ops"],
                "gpu_duration_ns": command["gpu_end_ns"] - command["gpu_start_ns"],
                "completed": command["completed"], "clock": clock}
        if command["cpu_schedule_duration_ns"] is not None:
            args["driver_cpu_schedule_ns"] = command["cpu_schedule_duration_ns"]
        if command["cause"] is not None:
            context = command["cause"]["context"]
            args["host_span_id"] = context["host_span_id"]
            args["request_id"] = context["request_id"]
        if kernels:
            args["kernels"] = kernels
        return f"command buffer #{command['id']} ({command['ops']} dispatch)", "gpu.command_buffer", args

    if not aligned:
        builder.emit_group(pid, "GPU command buffer", 0, items, make)
        return
    track = f"GPU command buffer（{GPU_CLOCK_ALIGNED}，误差 ≤ {runtime['native_clock']['uncertainty_ns']} ns）"
    builder.emit_group(pid, track, 50, items, make)
    builder.counter(pid, "GPU 忙碌（执行中的 command buffer 数）",
                    [{"start_ns": start, "end_ns": end} for _, _, start, end, _ in items])


def convert(data, *, sample_ids=None, include_off=False, track_mode="role", help_catalog=None):
    data = timeline.validate_timeline(data)
    if help_catalog is None:
        help_catalog = timeline.load_help_catalog()
    samples = data["samples"]
    if sample_ids:
        by_id = {s["id"]: s for s in samples}
        missing = [sid for sid in sample_ids if sid not in by_id]
        if missing:
            raise ValueError(f"unknown sample id(s): {', '.join(missing)}")
        samples = [by_id[sid] for sid in sample_ids]
    selected = [s for s in samples if s["trace"] is not None or include_off]
    if not any(s["trace"] is not None for s in selected):
        raise ValueError("no traced (mode on) samples selected")
    builder = _Builder()
    pid = 1
    skipped_off = []
    for sample in selected:
        if sample["trace"] is None:
            skipped_off.append(sample["id"])
            continue
        commands = export_sample(builder, sample, pid, help_catalog, track_mode)
        if commands and _aligned(sample):
            export_gpu(builder, sample, pid)
        pid += 1
        if commands and sample["runtime"]["native_clock"] is not None and not _aligned(sample):
            export_gpu(builder, sample, pid)
            pid += 1
    metadata = {"source_format": timeline.FORMAT, "clock": "query host monotonic ns per sample; samples overlap from their own origin",
                "gpu_clock": {s["id"]: (GPU_CLOCK_ALIGNED if _aligned(s) else GPU_CLOCK_WARNING)
                              for s in selected if s.get("runtime") and s["runtime"]["native_clock"]},
                "untraced_samples": skipped_off}
    for key in ("backend", "sql", "rows", "source_revision", "default_sample_id"):
        if key in data["metadata"]:
            metadata[key] = data["metadata"][key]
    return {"traceEvents": builder.events, "displayTimeUnit": "ns", "metadata": metadata}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="cuberel-timeline-v1 JSON file")
    parser.add_argument("--out", required=True, help="new Chrome trace JSON path (must not exist)")
    parser.add_argument("--sample", action="append", dest="samples", metavar="ID",
                        help="export only this sample (repeatable; default: every traced sample)")
    parser.add_argument("--default-only", action="store_true",
                        help="export only metadata.default_sample_id")
    parser.add_argument("--tracks", choices=("role", "threads"), default="role",
                        help="group application spans by execution role (default) or original thread")
    args = parser.parse_args(argv)
    try:
        data = timeline.load_timeline(args.input)
        samples = args.samples
        if args.default_only:
            default = data["metadata"].get("default_sample_id")
            if default is None:
                raise ValueError("--default-only needs metadata.default_sample_id")
            samples = [default]
        trace = convert(data, sample_ids=samples, track_mode=args.tracks)
        output = Path(args.out)
        with output.open("x", encoding="utf-8") as target:
            json.dump(trace, target, ensure_ascii=False, separators=(",", ":"))
    except (OSError, ValueError) as error:
        print(f"timeline_perfetto: {error}", file=sys.stderr)
        return 2
    print(f"Wrote Perfetto trace: {output} ({len(trace['traceEvents'])} events); open it at https://ui.perfetto.dev")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
