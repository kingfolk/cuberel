#!/usr/bin/env python3
"""Build an offline HTML viewer for a Cuberel SQL execution snapshot."""

import argparse
import json
import sys
from pathlib import Path


FORMAT = "cuberel-execution-v1"
MAX_FILE_BYTES = 12 * 1024 * 1024
MAX_TEXT = 2 * 1024 * 1024
MAX_NODES = 2000
MAX_FRAGMENTS = 2000
MAX_CAPTURES = 10000
MAX_STAGES = 4096
MAX_TOTAL_STAGES = 262144
MAX_METRICS = 20000
MAX_INT = 2**53 - 1


def _obj(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{where} must be an object with exactly: {', '.join(keys)}")
    return value


def _list(value, where, limit):
    if not isinstance(value, list):
        raise ValueError(f"{where} must be an array")
    if len(value) > limit:
        raise ValueError(f"{where} exceeds limit of {limit}")
    return value


def _str(value, where, *, nonempty=False):
    if not isinstance(value, str):
        raise ValueError(f"{where} must be a string")
    if len(value) > MAX_TEXT:
        raise ValueError(f"{where} exceeds text limit of {MAX_TEXT} characters")
    if nonempty and not value.strip():
        raise ValueError(f"{where} must not be empty")
    return value


def _uint(value, where):
    if type(value) is not int or not 0 <= value <= MAX_INT:
        raise ValueError(f"{where} must be an integer from 0 through {MAX_INT}")
    return value


def _unique_json_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def validate_snapshot(data):
    """Validate a v1 snapshot and return it unchanged, or raise ValueError."""
    root_keys = ("format", "backend", "sql", "logical_plan", "original_plan",
                 "executed_plan", "result", "query_wall_ns", "nodes", "fragments")
    _obj(data, root_keys, "snapshot")
    if data["format"] != FORMAT:
        raise ValueError(f"format must be {FORMAT!r}")
    for field in ("backend", "sql", "logical_plan", "original_plan", "executed_plan", "result"):
        _str(data[field], field)
    _str(data["backend"], "backend", nonempty=True)
    _uint(data["query_wall_ns"], "query_wall_ns")

    nodes = _list(data["nodes"], "nodes", MAX_NODES)
    if not nodes:
        raise ValueError("nodes must contain the physical-plan root")
    node_by_id = {}
    child_refs = []
    total_metrics = 0
    for index, raw in enumerate(nodes):
        where = f"nodes[{index}]"
        node = _obj(raw, ("id", "name", "description", "children", "metrics"), where)
        node_id = _str(node["id"], f"{where}.id", nonempty=True)
        if node_id != "root" and (not node_id.startswith("root.") or
                                   any(not part.isdecimal() for part in node_id[5:].split("."))):
            raise ValueError(f"{where}.id must use root, root.0, root.1.0 style IDs")
        if node_id in node_by_id:
            raise ValueError(f"duplicate node id: {node_id}")
        node_by_id[node_id] = node
        _str(node["name"], f"{where}.name", nonempty=True)
        _str(node["description"], f"{where}.description")
        children = _list(node["children"], f"{where}.children", MAX_NODES)
        seen_children = set()
        for child_index, child in enumerate(children):
            child = _str(child, f"{where}.children[{child_index}]", nonempty=True)
            if child in seen_children:
                raise ValueError(f"duplicate child reference {child!r} in {node_id}")
            seen_children.add(child)
            child_refs.append((node_id, child))
        metrics = _list(node["metrics"], f"{where}.metrics", MAX_METRICS)
        total_metrics += len(metrics)
        if total_metrics > MAX_METRICS:
            raise ValueError(f"metrics exceed limit of {MAX_METRICS}")
        for m_index, metric_raw in enumerate(metrics):
            metric_where = f"{where}.metrics[{m_index}]"
            metric = _obj(metric_raw, ("name", "value", "unit"), metric_where)
            _str(metric["name"], f"{metric_where}.name", nonempty=True)
            _uint(metric["value"], f"{metric_where}.value")
            _str(metric["unit"], f"{metric_where}.unit")

    if "root" not in node_by_id:
        raise ValueError("nodes must include id 'root'")
    parents = {}
    for parent, child in child_refs:
        if child not in node_by_id:
            raise ValueError(f"node {parent!r} references missing child {child!r}")
        if child == "root":
            raise ValueError("root cannot be a child")
        if child in parents:
            raise ValueError(f"node {child!r} has more than one parent")
        parents[child] = parent
        expected_parent = child.rsplit(".", 1)[0]
        if expected_parent != parent:
            raise ValueError(f"node {child!r} must be listed under parent {expected_parent!r}")
    for node_id in node_by_id:
        if node_id != "root" and node_id not in parents:
            raise ValueError(f"node {node_id!r} is not connected to root")

    fragments = _list(data["fragments"], "fragments", MAX_FRAGMENTS)
    fragment_nodes = set()
    captures_count = 0
    stages_count = 0
    for f_index, raw in enumerate(fragments):
        where = f"fragments[{f_index}]"
        fragment = _obj(raw, ("node_id", "source_plan", "captures"), where)
        node_id = _str(fragment["node_id"], f"{where}.node_id", nonempty=True)
        if node_id not in node_by_id:
            raise ValueError(f"{where}.node_id references missing node {node_id!r}")
        if node_id in fragment_nodes:
            raise ValueError(f"duplicate fragment for node {node_id!r}")
        fragment_nodes.add(node_id)
        _str(fragment["source_plan"], f"{where}.source_plan")
        captures = _list(fragment["captures"], f"{where}.captures", MAX_CAPTURES)
        captures_count += len(captures)
        if captures_count > MAX_CAPTURES:
            raise ValueError(f"captures exceed limit of {MAX_CAPTURES}")
        partitions = set()
        for c_index, capture_raw in enumerate(captures):
            capture_where = f"{where}.captures[{c_index}]"
            capture = _obj(capture_raw, ("partition", "dropped", "requests"), capture_where)
            partition = _uint(capture["partition"], f"{capture_where}.partition")
            if partition in partitions:
                raise ValueError(f"duplicate partition {partition} in fragment {node_id!r}")
            partitions.add(partition)
            _uint(capture["dropped"], f"{capture_where}.dropped")
            requests = _list(capture["requests"], f"{capture_where}.requests", MAX_CAPTURES)
            for r_index, request_raw in enumerate(requests):
                request_where = f"{capture_where}.requests[{r_index}]"
                request = _obj(request_raw, ("input_rows", "fused", "fusion_reason",
                                             "kernel_launches", "stages"), request_where)
                _uint(request["input_rows"], f"{request_where}.input_rows")
                _uint(request["kernel_launches"], f"{request_where}.kernel_launches")
                if type(request["fused"]) is not bool:
                    raise ValueError(f"{request_where}.fused must be a boolean")
                reason = request["fusion_reason"]
                if reason is not None:
                    _str(reason, f"{request_where}.fusion_reason")
                stages = _list(request["stages"], f"{request_where}.stages", MAX_STAGES)
                stages_count += len(stages)
                if stages_count > MAX_TOTAL_STAGES:
                    raise ValueError(f"stages exceed limit of {MAX_TOTAL_STAGES}")
                stage_ids = set()
                dependencies = {}
                for s_index, stage_raw in enumerate(stages):
                    stage_where = f"{request_where}.stages[{s_index}]"
                    stage = _obj(stage_raw, ("id", "kind", "dependencies"), stage_where)
                    stage_id = _uint(stage["id"], f"{stage_where}.id")
                    if stage_id in stage_ids:
                        raise ValueError(f"duplicate stage id {stage_id} in {request_where}")
                    stage_ids.add(stage_id)
                    _str(stage["kind"], f"{stage_where}.kind", nonempty=True)
                    deps = _list(stage["dependencies"], f"{stage_where}.dependencies", MAX_STAGES)
                    dep_set = set()
                    for d_index, dependency in enumerate(deps):
                        dependency = _uint(dependency, f"{stage_where}.dependencies[{d_index}]")
                        if dependency == stage_id:
                            raise ValueError(f"stage {stage_id} cannot depend on itself")
                        if dependency in dep_set:
                            raise ValueError(f"duplicate dependency {dependency} for stage {stage_id}")
                        dep_set.add(dependency)
                    dependencies[stage_id] = dep_set
                for stage_id, deps in dependencies.items():
                    missing = deps - stage_ids
                    if missing:
                        raise ValueError(f"stage {stage_id} references missing dependency {min(missing)}")
                dependents = {stage_id: [] for stage_id in stage_ids}
                remaining = {stage_id: len(deps) for stage_id, deps in dependencies.items()}
                for stage_id, deps in dependencies.items():
                    for dep in deps:
                        dependents[dep].append(stage_id)
                ready = [stage_id for stage_id, count in remaining.items() if count == 0]
                visited_count = 0
                while ready:
                    stage_id = ready.pop()
                    visited_count += 1
                    for dependent in dependents[stage_id]:
                        remaining[dependent] -= 1
                        if remaining[dependent] == 0:
                            ready.append(dependent)
                if visited_count != len(stage_ids):
                    raise ValueError(f"stage dependency cycle in {request_where}")
                kinds = {"ResidentInput", "Upload", "Predicate", "Scan", "AddOffsets", "Scatter",
                         "Projection", "AggregatePartial", "AggregateMerge", "FusedAggregatePartial", "Materialize"}
                if any(stage["kind"] not in kinds for stage in stages):
                    raise ValueError(f"unknown stage kind in {request_where}")
                launches = sum(stage["kind"] not in {"ResidentInput", "Upload", "Materialize"} for stage in stages)
                if launches != request["kernel_launches"]:
                    raise ValueError(f"kernel launch count mismatch in {request_where}")
                if request["fused"] != any(stage["kind"] == "FusedAggregatePartial" for stage in stages):
                    raise ValueError(f"fusion flag mismatch in {request_where}")
    return data


def load_snapshot(path):
    with Path(path).open("rb") as source:
        raw = source.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"input exceeds size limit of {MAX_FILE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid snapshot JSON: {error}") from error
    return validate_snapshot(data)


def render_html(data):
    # A script-data element is parsed as JSON by the page; escape HTML-sensitive
    # characters so user content cannot close the element or alter JS parsing.
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    encoded = (encoded.replace("<", "\\u003c").replace(">", "\\u003e")
               .replace("&", "\\u0026").replace("\u2028", "\\u2028")
               .replace("\u2029", "\\u2029"))
    template_path = Path(__file__).with_name("execution_viewer.html")
    template = template_path.read_text(encoding="utf-8")
    return template.replace("__DATA__", encoded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="execution snapshot JSON")
    parser.add_argument("--out", required=True, help="output standalone HTML path")
    args = parser.parse_args(argv)
    try:
        data = load_snapshot(args.input)
        rendered = render_html(data)
        with Path(args.out).open("x", encoding="utf-8") as output:
            output.write(rendered)
    except (OSError, ValueError) as error:
        print(f"execution_viewer: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
