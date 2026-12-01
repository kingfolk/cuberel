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


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cuberel execution viewer</title><style>
:root{color-scheme:dark;--bg:#11151a;--panel:#191f26;--panel2:#202832;--line:#303a45;--text:#e8edf2;--muted:#9daab6;--cyan:#69d5d0;--blue:#87aef6;--amber:#f1bc69;--red:#ec8e82}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 20% -20%,#253340 0,transparent 50%),var(--bg);color:var(--text);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1500px;margin:auto;padding:32px 28px 64px}.top{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;margin-bottom:22px}.eyebrow,.label{color:var(--muted);font-size:11px;letter-spacing:.12em;text-transform:uppercase}.title{font-size:26px;margin:4px 0 0}.backend{border:1px solid var(--line);background:var(--panel);padding:8px 12px;border-radius:999px;color:var(--cyan);font-weight:650}.hero{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:20px;background:linear-gradient(120deg,#1c2932,#192129 62%);border:1px solid #34434e;border-radius:16px;padding:20px;margin-bottom:20px}.sql{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;color:#dce9ee;margin:8px 0 0}.wall{min-width:180px;text-align:right}.wall strong{display:block;font-size:24px;color:var(--cyan);font-variant-numeric:tabular-nums}.wall span{font-size:12px;color:var(--muted)}.grid{display:grid;grid-template-columns:minmax(280px,.8fr) minmax(400px,1.5fr);gap:18px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;min-width:0}.panel h2{font-size:16px;margin:0 0 14px}.tree{list-style:none;padding:0;margin:0}.tree ul{list-style:none;padding-left:19px;margin:7px 0 0;border-left:1px solid #35424e}.tree li{margin:8px 0}.node{display:flex;align-items:flex-start;gap:8px;width:100%;text-align:left;border:1px solid transparent;border-radius:9px;padding:9px 10px;color:var(--text);background:transparent;cursor:pointer}.node:hover{background:var(--panel2)}.node.active{background:#253b43;border-color:#3d8c8a}.node-name{font-weight:650}.node-id{color:var(--muted);font:11px ui-monospace,monospace;margin-left:auto;white-space:nowrap}.desc{color:var(--muted);font-size:12px;margin:2px 0 0 10px;overflow-wrap:anywhere}.subgrid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:18px}#metrics{max-height:260px;overflow:auto;margin-bottom:16px}.metric-table{width:100%;border-collapse:collapse}.metric-table th,.metric-table td{padding:9px 6px;border-bottom:1px solid var(--line);text-align:left}.metric-table th{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}.metric-table td:last-child{text-align:right;font-variant-numeric:tabular-nums}.empty{color:var(--muted);padding:12px;background:#151b21;border-radius:9px}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:12px 0}.controls label{display:grid;gap:5px;color:var(--muted);font-size:12px}.controls select{background:#11171c;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px;min-width:150px}.badge{display:inline-flex;border-radius:999px;padding:4px 9px;background:#27332c;border:1px solid #4b6551;color:#b5e2b2;font-size:12px;font-weight:650}.badge.off{background:#322a25;border-color:#69533c;color:#f1c28a}.stats{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.stat{padding:7px 10px;background:#151b21;border:1px solid var(--line);border-radius:8px;color:var(--muted);font-size:12px}.stat b{color:var(--text);font-variant-numeric:tabular-nums}.dag-wrap{overflow:auto;border:1px solid var(--line);background:#13191f;border-radius:10px;padding:12px}.dag{min-width:620px;width:100%;height:auto}.edge{stroke:#788796;stroke-width:1.7;fill:none;marker-end:url(#arrow)}.stage rect{fill:#23303a;stroke:#526777;stroke-width:1.3}.stage.kernel rect{fill:#263c49;stroke:#4b98ad}.stage.boundary rect{fill:#433525;stroke:#c28a45}.stage text{fill:#edf2f5;font:12px ui-sans-serif,system-ui}.stage .sub{fill:#aebbc5;font-size:10px}.dag-legend{display:flex;gap:14px;color:var(--muted);font-size:12px;margin-top:9px}.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;background:#263c49;border:1px solid #4b98ad}.swatch.boundary{background:#433525;border-color:#c28a45}.note{color:var(--muted);font-size:12px;margin:10px 0}.details{margin-top:18px}.details details{border:1px solid var(--line);background:var(--panel);border-radius:10px;margin:9px 0;padding:12px 14px}.details summary{cursor:pointer;font-weight:650}.details pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:500px;overflow:auto;background:#12171c;padding:13px;border-radius:8px;color:#d0dbe2;font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace}.result{white-space:pre-wrap;overflow-wrap:anywhere}.foot{color:var(--muted);font-size:12px;line-height:1.65;margin-top:18px;padding:14px;border-left:2px solid #718595;background:#171d23;border-radius:0 9px 9px 0}@media(max-width:850px){main{padding:20px 14px 40px}.grid{grid-template-columns:1fr}.hero{grid-template-columns:1fr}.wall{text-align:left}.subgrid{grid-template-columns:1fr}.top{align-items:center}}
</style></head><body><main>
<div class="top"><div><div class="eyebrow">Cuberel · captured SQL execution</div><h1 class="title">Execution snapshot</h1></div><div class="backend" id="backend"></div></div>
<section class="hero"><div><div class="label">SQL</div><pre class="sql" id="sql"></pre></div><div class="wall"><div class="label">Query wall time</div><strong id="wall"></strong><span>host aggregate; not stage GPU time</span></div></section>
<div class="grid"><section class="panel"><h2>Physical plan nodes</h2><div class="note">Select a node to inspect its aggregate metrics and any captured Cube request.</div><ul class="tree" id="tree"></ul></section>
<section class="panel"><h2 id="selected-title">Selected node</h2><div class="label">Node aggregate metrics</div><div id="metrics"></div><div class="label" style="margin-top:18px">Captured request · separate observation</div><div id="fragment-empty" class="empty">No captured fragment is linked to this node.</div><div id="fragment-view" hidden><div class="controls"><label>Partition<select id="partition"></select></label><label>Request<select id="request"></select></label></div><div id="request-summary"></div><div class="label" style="margin:13px 0 8px">Submission dependency graph</div><div id="dag"></div><div class="dag-legend"><span><i class="swatch"></i>Kernel stage</span><span><i class="swatch boundary"></i>Upload / resident input / materialize boundary</span></div><p class="note">Edges show submission dependencies, not a timestamp timeline. No stage timing or node-total attribution is available.</p><details><summary>Source DataFusion region</summary><pre id="source-plan"></pre></details></div></section></div>
<section class="details"><details><summary>Logical plan</summary><pre id="logical-plan"></pre></details><details><summary>Original physical plan</summary><pre id="original-plan"></pre></details><details><summary>Executed physical plan</summary><pre id="executed-plan"></pre></details><details><summary>Query result</summary><pre class="result" id="result"></pre></details></section>
<div class="foot">Interpretation notes: per-stage GPU time is unavailable. Host aggregate timings can overlap and are not additive. The request graph was captured after submission and before checked completion. A dropped count reports capture truncation. The CPU backend is the CubeCL CPU device executor. Selected node metrics are aggregates for that physical-plan node; they are not attributed to any one captured request or stage.</div>
</main><script type="application/json" id="snapshot">__DATA__</script><script>
(()=>{'use strict';const d=JSON.parse(document.getElementById('snapshot').textContent);const byId=new Map(d.nodes.map(n=>[n.id,n]));const fragments=new Map(d.fragments.map(f=>[f.node_id,f]));let selected=d.fragments.length?d.fragments[0].node_id:'root';
const el=id=>document.getElementById(id);const put=(id,value)=>{el(id).textContent=value==null?'':String(value)};const emptyBox=message=>{const box=document.createElement('div');box.className='empty';box.textContent=message;return box};
put('backend',d.backend);put('sql',d.sql);put('wall',`${d.query_wall_ns.toLocaleString()} ns`);put('logical-plan',d.logical_plan);put('original-plan',d.original_plan);put('executed-plan',d.executed_plan);put('result',d.result);
function treeNode(id){const n=byId.get(id),li=document.createElement('li'),b=document.createElement('button');b.type='button';b.className='node';b.dataset.node=id;const name=document.createElement('span');name.className='node-name';name.textContent=n.name;const nid=document.createElement('span');nid.className='node-id';nid.textContent=id;b.append(name,nid);b.addEventListener('click',()=>selectNode(id));li.append(b);if(n.description){const desc=document.createElement('div');desc.className='desc';desc.textContent=n.description;li.append(desc)}if(n.children.length){const ul=document.createElement('ul');n.children.forEach(c=>ul.append(treeNode(c)));li.append(ul)}return li}
el('tree').append(treeNode('root'));
function selectNode(id){selected=id;document.querySelectorAll('.node').forEach(b=>b.classList.toggle('active',b.dataset.node===id));const n=byId.get(id);put('selected-title',`${n.name} · ${id}`);const box=el('metrics');box.replaceChildren();if(!n.metrics.length){box.append(emptyBox('No aggregate metrics recorded for this node.'))}else{const table=document.createElement('table');table.className='metric-table';const head=document.createElement('tr');['Metric','Value','Unit'].forEach(t=>{const th=document.createElement('th');th.textContent=t;head.append(th)});const thead=document.createElement('thead');thead.append(head);const tbody=document.createElement('tbody');n.metrics.forEach(m=>{const tr=document.createElement('tr');[m.name,m.value.toLocaleString(),m.unit].forEach((v,i)=>{const td=document.createElement('td');td.textContent=String(v);tr.append(td)});tbody.append(tr)});table.append(thead,tbody);box.append(table)}showFragment(fragments.get(id))}
function showFragment(f){el('fragment-view').hidden=!f;el('fragment-empty').hidden=!!f;if(!f)return;put('source-plan',f.source_plan);const p=el('partition'),r=el('request');p.replaceChildren();f.captures.forEach((c,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=`Partition ${c.partition}`;p.append(o)});function draw(){const summary=el('request-summary');summary.replaceChildren();r.replaceChildren();if(!f.captures.length){summary.append(emptyBox('No request captures were recorded for this fragment.'));el('dag').replaceChildren();return}const c=f.captures[Number(p.value)];c.requests.forEach((q,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=`Request ${i+1}`;r.append(o)});function request(){const q=c.requests[Number(r.value)];summary.replaceChildren();if(!q){summary.append(emptyBox(`No retained requests in this partition; ${c.dropped} omitted.`));el('dag').replaceChildren();return}const badge=document.createElement('span');badge.className='badge'+(q.fused?'':' off');badge.textContent=q.fused?'Fused':'Unfused';summary.append(badge);if(q.fusion_reason){const reason=document.createElement('span');reason.className='stat';reason.textContent=`Fusion reason: ${q.fusion_reason}`;summary.append(reason)}[['Input rows',q.input_rows],['Kernel launches',q.kernel_launches],['Stages',q.stages.length],['Capture dropped',c.dropped]].forEach(([label,value])=>{const s=document.createElement('span');s.className='stat';const b=document.createElement('b');b.textContent=Number(value).toLocaleString();s.append(document.createTextNode(label+': '),b);summary.append(s)});renderDag(q.stages)}r.onchange=request;request()}p.onchange=draw;draw()}
function renderDag(stages){const host=el('dag');host.replaceChildren();if(!stages.length){const empty=document.createElement('div');empty.className='empty';empty.textContent='No stages were captured for this request.';host.append(empty);return}const ids=stages.map(s=>s.id),idx=new Map(ids.map((id,i)=>[id,i])),level=new Map();function depth(id,seen=new Set()){if(level.has(id))return level.get(id);if(seen.has(id))return 0;const s=stages[idx.get(id)],next=new Set(seen);next.add(id);const value=s.dependencies.length?1+Math.max(...s.dependencies.map(dep=>depth(dep,next))):0;level.set(id,value);return value}ids.forEach(id=>depth(id));const groups=new Map();ids.forEach(id=>{const l=level.get(id);if(!groups.has(l))groups.set(l,[]);groups.get(l).push(id)});const maxLevel=Math.max(...level.values()),width=Math.max(620,(maxLevel+1)*210+30),height=Math.max(160,...[...groups.values()].map(g=>g.length*92+30));const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.setAttribute('class','dag');svg.style.width=width+'px';svg.style.height=height+'px';const defs=document.createElementNS(ns,'defs'),marker=document.createElementNS(ns,'marker');marker.setAttribute('id','arrow');marker.setAttribute('markerWidth','8');marker.setAttribute('markerHeight','8');marker.setAttribute('refX','7');marker.setAttribute('refY','4');marker.setAttribute('orient','auto');const arrow=document.createElementNS(ns,'path');arrow.setAttribute('d','M0,0 L8,4 L0,8 z');arrow.setAttribute('fill','#788796');marker.append(arrow);defs.append(marker);svg.append(defs);const pos=new Map();groups.forEach((g,l)=>g.forEach((id,i)=>pos.set(id,{x:24+l*210,y:24+i*92})));stages.forEach(s=>s.dependencies.forEach(dep=>{const a=pos.get(dep),b=pos.get(s.id),line=document.createElementNS(ns,'path');line.setAttribute('class','edge');line.setAttribute('d',`M ${a.x+160} ${a.y+30} C ${a.x+185} ${a.y+30}, ${b.x-25} ${b.y+30}, ${b.x} ${b.y+30}`);svg.append(line)}));stages.forEach(s=>{const p=pos.get(s.id),g=document.createElementNS(ns,'g'),boundary=/^(upload|residentinput|materialize)$/i.test(s.kind);g.setAttribute('class',`stage ${boundary?'boundary':'kernel'}`);const rect=document.createElementNS(ns,'rect');rect.setAttribute('x',p.x);rect.setAttribute('y',p.y);rect.setAttribute('width','160');rect.setAttribute('height','60');rect.setAttribute('rx','9');g.append(rect);const title=document.createElementNS(ns,'title');title.textContent=({Scan:'Prefix sum for stable compaction, not a SQL table scan',AddOffsets:'Propagate scan block offsets',Scatter:'Write stable selected-row indices',Predicate:'Evaluate the WHERE predicate',Projection:'Evaluate a projection or aggregate argument',FusedAggregatePartial:'Fused predicate/argument evaluation and partial aggregation',AggregatePartial:'Compute partial aggregate states',AggregateMerge:'Merge partial aggregate states',Upload:'Host input upload boundary',ResidentInput:'Already resident input boundary',Materialize:'Checked completion/export boundary'})[s.kind]||s.kind;g.append(title);const label=document.createElementNS(ns,'text');label.setAttribute('x',p.x+10);label.setAttribute('y',p.y+23);label.textContent=s.kind;g.append(label);const sub=document.createElementNS(ns,'text');sub.setAttribute('class','sub');sub.setAttribute('x',p.x+10);sub.setAttribute('y',p.y+44);sub.textContent=`Stage ${s.id} · ${s.dependencies.length} dependencies`;g.append(sub);svg.append(g)});host.append(svg)}
selectNode(selected);
})();
</script></body></html>'''


def render_html(data):
    # A script-data element is parsed as JSON by the page; escape HTML-sensitive
    # characters so user content cannot close the element or alter JS parsing.
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    encoded = (encoded.replace("<", "\\u003c").replace(">", "\\u003e")
               .replace("&", "\\u0026").replace("\u2028", "\\u2028")
               .replace("\u2029", "\\u2029"))
    return HTML.replace("__DATA__", encoded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="execution snapshot JSON")
    parser.add_argument("--out", required=True, help="output standalone HTML path")
    args = parser.parse_args(argv)
    try:
        data = load_snapshot(args.input)
        with Path(args.out).open("x", encoding="utf-8") as output:
            output.write(render_html(data))
    except (OSError, ValueError) as error:
        print(f"execution_viewer: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
