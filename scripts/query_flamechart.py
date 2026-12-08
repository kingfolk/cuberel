#!/usr/bin/env python3
"""Build a self-contained offline viewer for cuberel-timeline-v1 samples."""

import argparse
import json
import re
import sys
from pathlib import Path


FORMAT = "cuberel-timeline-v1"
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TEXT = 1024 * 1024
MAX_SAMPLES = 2000
MAX_SPANS = 12000
MAX_TOTAL_SPANS = 30000
MAX_INT = 2**53 - 1
TEMPLATE = Path(__file__).with_name("query_flamechart.html")
HELP_CATALOG = Path(__file__).with_name("query_flamechart_help.json")
MAX_HELP_ENTRIES = 1000
MAX_HELP_NAME = 256
MAX_HELP_TEXT = 8000


def _obj(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{where} must be an object with exactly: {', '.join(keys)}")
    return value


def _str(value, where, *, nonempty=False):
    if not isinstance(value, str):
        raise ValueError(f"{where} must be a string")
    if len(value) > MAX_TEXT:
        raise ValueError(f"{where} exceeds text limit")
    if nonempty and not value.strip():
        raise ValueError(f"{where} must not be empty")
    return value


def _uint(value, where):
    if type(value) is not int or not 0 <= value <= MAX_INT:
        raise ValueError(f"{where} must be a safe nonnegative integer")
    return value


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate_help_catalog(data):
    """Validate the locally maintained, plain-text span explanations."""
    if not isinstance(data, dict):
        raise ValueError("span help catalog must be an object")
    if len(data) > MAX_HELP_ENTRIES:
        raise ValueError(f"span help catalog exceeds {MAX_HELP_ENTRIES} entries")
    for name, entry in data.items():
        if not isinstance(name, str) or not name.strip() or len(name) > MAX_HELP_NAME:
            raise ValueError("span help catalog keys must be nonempty span names within the text limit")
        _obj(entry, ("summary", "includes", "meaning"), f"span help catalog[{name!r}]")
        for field in ("summary", "includes", "meaning"):
            value = entry[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"span help catalog[{name!r}].{field} must be a nonempty string")
            if len(value) > MAX_HELP_TEXT:
                raise ValueError(f"span help catalog[{name!r}].{field} exceeds text limit of {MAX_HELP_TEXT}")
    return data


def load_help_catalog(path=None):
    if path is None:
        path = HELP_CATALOG
    try:
        with Path(path).open("rb") as source:
            raw = source.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError as error:
        raise ValueError(f"span help catalog is missing: {path}") from error
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"span help catalog exceeds size limit of {MAX_FILE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid number: {value}")))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid span help catalog JSON: {error}") from error
    return validate_help_catalog(data)


def _safe_json_block(data):
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (encoded.replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


def validate_timeline(data):
    """Validate the input schema and its span tree invariants."""
    _obj(data, ("format", "metadata", "samples"), "timeline")
    if data["format"] != FORMAT:
        raise ValueError(f"format must be {FORMAT!r}")
    if not isinstance(data["metadata"], dict):
        raise ValueError("metadata must be an object")
    # Round-trip validates metadata recursively and prevents unserializable values.
    _str(json.dumps(data["metadata"], ensure_ascii=False), "metadata")
    if "default_sample_id" in data["metadata"] and not isinstance(data["metadata"]["default_sample_id"], str):
        raise ValueError("metadata.default_sample_id must be a string")
    if "selection" in data["metadata"]:
        _str(data["metadata"]["selection"], "metadata.selection")
    samples = data["samples"]
    if not isinstance(samples, list) or len(samples) > MAX_SAMPLES:
        raise ValueError(f"samples must be an array with at most {MAX_SAMPLES} entries")
    ids = set()
    total_spans = 0
    total_runtime_records = 0
    for index, raw in enumerate(samples):
        where = f"samples[{index}]"
        required_sample_keys = {"id", "phase", "mode", "wall_ns", "trace"}
        optional_sample_keys = {"work", "result", "repeat", "source_file", "runtime"}
        if (not isinstance(raw, dict) or not required_sample_keys.issubset(raw)
                or set(raw) - required_sample_keys - optional_sample_keys):
            raise ValueError(f"{where} must contain required fields and only supported optional fields")
        sample = raw
        sample_id = _str(sample["id"], f"{where}.id", nonempty=True)
        if sample_id in ids:
            raise ValueError(f"duplicate sample id: {sample_id}")
        ids.add(sample_id)
        if sample["phase"] not in ("first", "warm"):
            raise ValueError(f"{where}.phase must be 'first' or 'warm'")
        if sample["mode"] not in ("off", "on"):
            raise ValueError(f"{where}.mode must be 'off' or 'on'")
        _uint(sample["wall_ns"], f"{where}.wall_ns")
        if "work" in sample and not isinstance(sample["work"], dict):
            raise ValueError(f"{where}.work must be an object")
        if "result" in sample:
            _str(sample["result"], f"{where}.result")
        if "repeat" in sample:
            _uint(sample["repeat"], f"{where}.repeat")
        if "source_file" in sample:
            _str(sample["source_file"], f"{where}.source_file")
        trace = sample["trace"]
        if sample["mode"] == "off" and trace is not None:
            raise ValueError(f"{where} mode off must have trace null")
        if sample["mode"] == "on" and trace is None:
            raise ValueError(f"{where} mode on must include trace")
        if trace is None:
            if sample.get("runtime") is not None:
                raise ValueError(f"{where}.runtime requires an application trace")
            continue
        if not isinstance(trace, dict):
            raise ValueError(f"{where}.trace must be an object")
        trace_keys = {"query_id", "clock", "spans", "dropped", "open_spans", "sealed"}
        if "containment_violations" in trace:
            trace_keys.add("containment_violations")
        _obj(trace, trace_keys, f"{where}.trace")
        _uint(trace["query_id"], f"{where}.trace.query_id")
        if trace["clock"] != "monotonic_host_ns":
            raise ValueError(f"{where}.trace.clock must be 'monotonic_host_ns'")
        _uint(trace["dropped"], f"{where}.trace.dropped")
        _uint(trace["open_spans"], f"{where}.trace.open_spans")
        violations = _uint(trace.get("containment_violations", 0), f"{where}.trace.containment_violations")
        if type(trace["sealed"]) is not bool:
            raise ValueError(f"{where}.trace.sealed must be boolean")
        spans = trace["spans"]
        if not isinstance(spans, list) or len(spans) > MAX_SPANS:
            raise ValueError(f"{where}.trace.spans must have at most {MAX_SPANS} entries")
        total_spans += len(spans)
        if total_spans > MAX_TOTAL_SPANS:
            raise ValueError(f"total spans exceed {MAX_TOTAL_SPANS}")
        complete = trace["sealed"] and trace["dropped"] == 0 and trace["open_spans"] == 0
        roots = []
        children = {}
        open_count = 0
        for span_index, raw_span in enumerate(spans):
            sw = f"{where}.trace.spans[{span_index}]"
            span_keys = ("id", "parent_id", "name", "start_ns", "end_ns", "thread", "partition", "request_id", "fragment")
            if isinstance(raw_span, dict) and "cpu_ns" in raw_span:
                # Optional thread CPU time (QueryTrace::with_thread_cpu_time).
                span_keys = (*span_keys, "cpu_ns")
                cpu_ns = raw_span["cpu_ns"]
                if cpu_ns is not None:
                    _uint(cpu_ns, f"{sw}.cpu_ns")
                    if raw_span.get("thread") == "async":
                        raise ValueError(f"{sw}.cpu_ns must be null for async spans")
                    if raw_span.get("end_ns") is None:
                        raise ValueError(f"{sw}.cpu_ns requires a finished span")
            if isinstance(raw_span, dict) and "source" in raw_span:
                span = _obj(raw_span, (*span_keys, "source"), sw)
                source = span["source"]
                if source is not None:
                    source_where = f"{sw}.source"
                    _obj(source, ("function", "file", "line", "operation"), source_where)
                    _str(source["function"], f"{source_where}.function")
                    _str(source["file"], f"{source_where}.file")
                    if _uint(source["line"], f"{source_where}.line") == 0:
                        raise ValueError(f"{source_where}.line must be a positive safe integer")
                    if source["operation"] is not None:
                        _str(source["operation"], f"{source_where}.operation")
            else:
                span = _obj(raw_span, span_keys, sw)
            if _uint(span["id"], f"{sw}.id") != span_index:
                raise ValueError(f"{sw}.id must equal its zero-based index")
            parent = span["parent_id"]
            if parent is None:
                roots.append(span_index)
            else:
                parent = _uint(parent, f"{sw}.parent_id")
                if parent >= span_index:
                    raise ValueError(f"{sw}.parent_id must reference an earlier span")
                children.setdefault(parent, []).append(span_index)
            _str(span["name"], f"{sw}.name", nonempty=True)
            start = _uint(span["start_ns"], f"{sw}.start_ns")
            end = span["end_ns"]
            if end is not None:
                end = _uint(end, f"{sw}.end_ns")
                if end < start:
                    raise ValueError(f"{sw}.end_ns must not precede start_ns")
            else:
                open_count += 1
            if complete and end is None:
                raise ValueError(f"complete trace cannot contain unfinished span {span_index}")
            _str(span["thread"], f"{sw}.thread", nonempty=True)
            for field in ("partition", "request_id"):
                value = span[field]
                if value is not None:
                    _uint(value, f"{sw}.{field}")
            request_id = span["request_id"]
            if request_id is not None:
                if request_id > span_index:
                    raise ValueError(f"{sw}.request_id must reference an earlier request span or itself")
                request_span = spans[request_id]
                if (request_span["id"] != request_id or request_span["request_id"] != request_id
                        or request_span["name"] != "请求（含排队）"
                        or request_span["partition"] != span["partition"]
                        or request_span["fragment"] != span["fragment"]):
                    raise ValueError(f"{sw}.request_id must identify a consistent request span with matching partition/fragment")
            if span["fragment"] is not None:
                _str(span["fragment"], f"{sw}.fragment")
        if open_count != trace["open_spans"]:
            raise ValueError(f"{where}.trace.open_spans does not match unfinished spans")
        computed_violations = 0
        for child_span in spans:
            parent_id = child_span["parent_id"]
            if parent_id is None:
                continue
            parent_span = spans[parent_id]
            if (child_span["start_ns"] < parent_span["start_ns"] or
                    (parent_span["end_ns"] is not None and
                     (child_span["end_ns"] is None or child_span["end_ns"] > parent_span["end_ns"]))):
                computed_violations += 1
        if computed_violations != violations:
            raise ValueError(f"{where}.trace.containment_violations does not match observed parent/child intervals")
        if spans and len(roots) != 1:
            raise ValueError(f"{where}.trace must have exactly one root span")
        if spans:
            if roots[0] != 0 or spans[0]["name"] != "完整查询：准备＋执行":
                raise ValueError(f"{where}.trace root must be span 0 named '完整查询：准备＋执行'")
        if complete and violations == 0:
            for parent_id, child_ids in children.items():
                parent_span = spans[parent_id]
                for child_id in child_ids:
                    child_span = spans[child_id]
                    if not (parent_span["start_ns"] <= child_span["start_ns"] <= child_span["end_ns"] <= parent_span["end_ns"]):
                        raise ValueError(f"parent span {parent_id} must contain child span {child_id}")
        if "runtime" in sample:
            total_runtime_records += _validate_runtime(sample["runtime"], trace, spans, where)
            if total_spans + total_runtime_records > MAX_TOTAL_SPANS:
                raise ValueError(f"total application spans, runtime events, and commands exceed {MAX_TOTAL_SPANS}")
    default_id = data["metadata"].get("default_sample_id")
    if default_id is not None and default_id not in ids:
        raise ValueError("metadata.default_sample_id must identify a sample")
    return data


def _optional_uint(value, where):
    return None if value is None else _uint(value, where)


def _validate_runtime(runtime, trace, app_spans, where):
    """Validate the normalized runtime observation contract without coercion."""
    if runtime is None:
        return 0
    rw = f"{where}.runtime"
    _obj(runtime, ("version", "sample", "query_id", "clock", "dropped", "active", "pending",
                  "callback_drain_ns", "native_clock", "events", "commands"), rw)
    if _uint(runtime["version"], f"{rw}.version") != 1:
        raise ValueError(f"{rw}.version must be 1")
    _uint(runtime["sample"], f"{rw}.sample")
    query_id = _uint(runtime["query_id"], f"{rw}.query_id")
    if query_id != trace["query_id"]:
        raise ValueError(f"{rw}.query_id must match trace.query_id")
    if runtime["clock"] != "query_host_ns":
        raise ValueError(f"{rw}.clock must be 'query_host_ns'")
    for field in ("dropped", "active", "pending", "callback_drain_ns"):
        _uint(runtime[field], f"{rw}.{field}")
    native = runtime["native_clock"]
    if native is not None:
        # "unavailable": GPU times are relative to the earliest native timestamp.
        # "query_host": GPU times are on this sample's query host clock.
        aligned = isinstance(native, dict) and native.get("alignment") == "query_host"
        keys = ("origin_ns", "alignment", "uncertainty_ns") if aligned else ("origin_ns", "alignment")
        _obj(native, keys, f"{rw}.native_clock")
        origin = _str(native["origin_ns"], f"{rw}.native_clock.origin_ns", nonempty=True)
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)", origin):
            raise ValueError(f"{rw}.native_clock.origin_ns must be a decimal nonnegative integer string")
        if native["alignment"] not in ("unavailable", "query_host"):
            raise ValueError(f"{rw}.native_clock.alignment must be 'unavailable' or 'query_host'")
        if aligned:
            _uint(native["uncertainty_ns"], f"{rw}.native_clock.uncertainty_ns")
    events = runtime["events"]
    commands = runtime["commands"]
    if not isinstance(events, list) or len(events) > MAX_SPANS:
        raise ValueError(f"{rw}.events must be an array with at most {MAX_SPANS} entries")
    if not isinstance(commands, list) or len(commands) > MAX_SPANS:
        raise ValueError(f"{rw}.commands must be an array with at most {MAX_SPANS} entries")
    app_by_id = {span["id"]: span for span in app_spans}

    def context_ok(context, cw):
        _obj(context, ("query_id", "request_id", "host_span_id", "partition"), cw)
        if _uint(context["query_id"], f"{cw}.query_id") != query_id:
            raise ValueError(f"{cw}.query_id must match runtime.query_id")
        for field in ("request_id", "host_span_id", "partition"):
            _optional_uint(context[field], f"{cw}.{field}")
        host_id, req_id, partition = context["host_span_id"], context["request_id"], context["partition"]
        for ref_id, field in ((host_id, "host_span_id"), (req_id, "request_id")):
            if ref_id is not None and ref_id not in app_by_id:
                raise ValueError(f"{cw}.{field} must reference an application span")
        if host_id is not None:
            host = app_by_id[host_id]
            if host["partition"] != partition or host["request_id"] != req_id:
                raise ValueError(f"{cw}.host_span_id context must match application span query/request/partition")
        if req_id is not None:
            request = app_by_id[req_id]
            if request["request_id"] != req_id or request["partition"] != partition:
                raise ValueError(f"{cw}.request_id must identify a matching application request span")

    def link_ok(link, lw):
        _obj(link, ("context", "event_id"), lw)
        context_ok(link["context"], f"{lw}.context")
        event_id = _optional_uint(link["event_id"], f"{lw}.event_id")
        if event_id is not None:
            if event_id >= len(events):
                raise ValueError(f"{lw}.event_id must reference a runtime event")
            event = events[event_id]
            for field in ("query_id", "request_id", "host_span_id", "partition"):
                if link["context"][field] != event[field]:
                    raise ValueError(f"{lw}.context.{field} must match referenced runtime event")
        return event_id

    for index, event in enumerate(events):
        ew = f"{rw}.events[{index}]"
        event_fields = ("id", "parent_id", "related_event_id", "name", "kind", "start_ns", "end_ns", "thread",
                        "end_thread", "bytes", "query_id", "request_id", "host_span_id", "partition")
        if isinstance(event, dict) and "detail" in event:
            _obj(event, (*event_fields, "detail"), ew)
            if event["detail"] is not None:
                _str(event["detail"], f"{ew}.detail")
                if len(event["detail"]) > 1024:
                    raise ValueError(f"{ew}.detail exceeds 1024 characters")
        else:
            _obj(event, event_fields, ew)
        if _uint(event["id"], f"{ew}.id") != index:
            raise ValueError(f"{ew}.id must equal its zero-based index")
        parent = _optional_uint(event["parent_id"], f"{ew}.parent_id")
        related = _optional_uint(event["related_event_id"], f"{ew}.related_event_id")
        for field, ref in (("parent_id", parent), ("related_event_id", related)):
            if ref is not None and ref >= index:
                raise ValueError(f"{ew}.{field} must reference an earlier event")
        _str(event["name"], f"{ew}.name", nonempty=True)
        if event["kind"] not in ("scope", "queue"):
            raise ValueError(f"{ew}.kind must be 'scope' or 'queue'")
        start = _uint(event["start_ns"], f"{ew}.start_ns")
        end = _optional_uint(event["end_ns"], f"{ew}.end_ns")
        if end is not None and end < start:
            raise ValueError(f"{ew}.end_ns must not precede start_ns")
        _str(event["thread"], f"{ew}.thread", nonempty=True)
        if event["end_thread"] is not None:
            _str(event["end_thread"], f"{ew}.end_thread", nonempty=True)
        _uint(event["bytes"], f"{ew}.bytes")
        if _uint(event["query_id"], f"{ew}.query_id") != query_id:
            raise ValueError(f"{ew}.query_id must match runtime.query_id")
        for field in ("request_id", "host_span_id", "partition"):
            _optional_uint(event[field], f"{ew}.{field}")
        context_ok({"query_id": event["query_id"], "request_id": event["request_id"],
                    "host_span_id": event["host_span_id"], "partition": event["partition"]}, ew)
        if parent is not None and events[parent]["thread"] != event["thread"]:
            raise ValueError(f"{ew}.parent_id must identify a same-thread synchronous parent")
        if parent is not None and events[parent]["kind"] != "scope":
            raise ValueError(f"{ew}.parent_id must identify a synchronous scope event")
        if event["kind"] == "queue" and parent is not None:
            raise ValueError(f"{ew}.kind queue must have parent_id null")
        if parent is not None:
            parent_event = events[parent]
            for field in ("query_id", "request_id", "host_span_id", "partition"):
                if event[field] != parent_event[field]:
                    raise ValueError(f"{ew}.{field} must match its synchronous parent")
            if (parent_event["end_ns"] is not None and end is not None and
                    (start < parent_event["start_ns"] or end > parent_event["end_ns"])):
                raise ValueError(f"{ew} completed scope must fit within its parent interval")

    command_ids = set()
    dispatch_event_ids = set()
    for index, command in enumerate(commands):
        cw = f"{rw}.commands[{index}]"
        _obj(command, ("id", "ops", "cause", "dispatches", "registered_ns", "callback_ns", "completed",
                       "gpu_start_ns", "gpu_end_ns", "cpu_schedule_duration_ns"), cw)
        command_id = _uint(command["id"], f"{cw}.id")
        if command_id in command_ids:
            raise ValueError(f"{cw}.id must be unique")
        command_ids.add(command_id)
        ops = _uint(command["ops"], f"{cw}.ops")
        cause = None if command["cause"] is None else link_ok(command["cause"], f"{cw}.cause")
        dispatches = command["dispatches"]
        if not isinstance(dispatches, list) or len(dispatches) != ops:
            raise ValueError(f"{cw}.dispatches length must equal ops")
        for dispatch_index, dispatch in enumerate(dispatches):
            event_id = link_ok(dispatch, f"{cw}.dispatches[{dispatch_index}]")
            if event_id is None:
                raise ValueError(f"{cw}.dispatches[{dispatch_index}].event_id must reference a runtime event")
            event = events[event_id]
            if event["name"] != "metal_launch" or event["kind"] != "scope" or event["query_id"] != query_id:
                raise ValueError(f"{cw}.dispatches[{dispatch_index}] must reference an actual metal_launch event in this query")
            if event_id in dispatch_event_ids:
                raise ValueError(f"{cw}.dispatches[{dispatch_index}] duplicates a dispatch event reference")
            dispatch_event_ids.add(event_id)
        _uint(command["registered_ns"], f"{cw}.registered_ns")
        callback = _optional_uint(command["callback_ns"], f"{cw}.callback_ns")
        if callback is not None and callback < command["registered_ns"]:
            raise ValueError(f"{cw}.callback_ns must not precede registered_ns")
        if type(command["completed"]) is not bool:
            raise ValueError(f"{cw}.completed must be boolean")
        gpu_start = _optional_uint(command["gpu_start_ns"], f"{cw}.gpu_start_ns")
        gpu_end = _optional_uint(command["gpu_end_ns"], f"{cw}.gpu_end_ns")
        if (gpu_start is None) != (gpu_end is None):
            raise ValueError(f"{cw}.gpu_start_ns and gpu_end_ns must be present together")
        if gpu_start is not None and native is None:
            raise ValueError(f"{cw} GPU timestamps require runtime.native_clock")
        if gpu_start is not None and gpu_end is not None and gpu_end < gpu_start:
            raise ValueError(f"{cw}.gpu_end_ns must not precede gpu_start_ns")
        _optional_uint(command["cpu_schedule_duration_ns"], f"{cw}.cpu_schedule_duration_ns")
    if runtime['active'] != sum(e['end_ns'] is None for e in events):
        raise ValueError(f"{rw}.active must match unfinished events")
    if runtime['pending'] != sum(c['callback_ns'] is None for c in commands):
        raise ValueError(f"{rw}.pending must match missing callbacks")
    return len(events) + len(commands)


def load_timeline(path):
    with Path(path).open("rb") as source:
        raw = source.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"input exceeds size limit of {MAX_FILE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid number: {value}")))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid timeline JSON: {error}") from error
    return validate_timeline(data)


def render_html(data, help_catalog=None):
    if help_catalog is None:
        help_catalog = load_help_catalog()
    else:
        help_catalog = validate_help_catalog(help_catalog)
    template = TEMPLATE.read_text(encoding="utf-8")
    blocks = {"__TIMELINE_JSON__": _safe_json_block(data),
              "__SPAN_HELP_JSON__": _safe_json_block(help_catalog)}
    if any(template.count(token) != 1 for token in blocks):
        raise ValueError("flamechart template must contain each JSON placeholder exactly once")
    # Substitute the template once: input strings may themselves contain tokens.
    return re.sub(r"__(?:TIMELINE|SPAN_HELP)_JSON__", lambda match: blocks[match.group()], template)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="cuberel-timeline-v1 JSON file")
    parser.add_argument("--out", required=True, help="new HTML output path (must not exist)")
    args = parser.parse_args(argv)
    try:
        data = load_timeline(args.input)
        html = render_html(data)
        output = Path(args.out)
        # Exclusive creation prevents overwriting even if another process races us.
        with output.open("x", encoding="utf-8") as target:
            target.write(html)
    except (OSError, ValueError) as error:
        print(f"query_flamechart: {error}", file=sys.stderr)
        return 2
    print(f"Wrote offline flamechart: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
