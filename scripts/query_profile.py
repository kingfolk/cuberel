#!/usr/bin/env python3
"""Render a Cuberel query profile and optional baseline as offline HTML."""

import argparse
import json
from html import escape
from pathlib import Path


def load(path):
    with path.open(encoding="utf8") as stream:
        doc = json.load(stream)
    if doc.get("format") != "cuberel-query-v1":
        raise ValueError("expected cuberel-query-v1")
    return doc


def text(value):
    return "—" if value is None else escape(str(value))


def ms(ns):
    return "—" if ns is None else f"{ns / 1e6:,.3f} ms"


def dump(value):
    return f"<pre>{escape(json.dumps(value, ensure_ascii=False, indent=2))}</pre>"


def total(node, name):
    # Only additive counters. A missing metric is distinct from zero.
    values = [m["value"] for m in node["metrics"] if m["name"] == name]
    return f"{sum(values):,}" if values else "—"


def operator(node):
    depth = node["id"].count(".")
    placement = node["placement"]
    color = "device" if placement == "device" else "cpu"
    label = f'{text(node["id"])} · {text(node["name"])}'
    metrics = node["metrics"]
    details = (f'<p>{text(node["description"])}</p>'
               + (dump(node["detail"]) if node["detail"] is not None else ""))
    if metrics:
        rows = "".join(
            f'<tr><td>{text(m["partition"])}</td><td>{text(m["name"])}</td>'
            f'<td>{text(m["value"])} {text(m["unit"])}</td><td>{text(m["labels"])}</td></tr>'
            for m in metrics if m["value"] != 0)
        details += f"<h3>Nonzero metrics by partition</h3><table>{rows}</table>"
    return f"""<details><summary class="grid">
      <span style="padding-left:{depth * 12}px">▸ {label}</span>
      <b class="{color}">{text(placement)}</b><span>{text(node['reason'])}</span>
      <span>{total(node,'output_rows')}</span><span>{total(node,'observed_launches')}</span>
      <span>{total(node,'observed_upload_bytes')}</span><span>{total(node,'observed_readback_bytes')}</span>
      </summary><div class="body">{details}</div></details>"""


def compare(old, new):
    def by_path(doc):
        return {n["id"]: [n[k] for k in ("name", "placement", "reason", "detail", "description")]
                for n in doc["nodes"]}
    a, b = by_path(old), by_path(new)
    result = ["<h2>Plan changes</h2><p>Compared by physical tree path. "
              "An inserted node can shift its descendants.</p>"]
    for path in dict.fromkeys([*a, *b]):
        if a.get(path) != b.get(path):
            result.append(f"<details><summary>{text(path)} · "
                          f"{text(a[path][0] if path in a else None)} → "
                          f"{text(b[path][0] if path in b else None)}</summary>"
                          f"<div class=pair>{dump(a.get(path))}{dump(b.get(path))}</div></details>")
    if len(result) == 1:
        result.append("<p>No placement or plan changes.</p>")
    keys = ("output_rows", "observed_launches", "observed_upload_bytes",
            "observed_readback_bytes", "result_cache_hit_partitions")
    def counters(doc):
        return {node["id"]: [total(node, k) for k in keys] for node in doc["nodes"]}
    left, right = counters(old), counters(new)
    rows = []
    for path in dict.fromkeys([*left, *right]):
        before, after = left.get(path, ["—"] * len(keys)), right.get(path, ["—"] * len(keys))
        if before != after:
            cells = "".join(f"<td>{a} → {b}</td>" if a != b else f"<td>{a}</td>"
                            for a, b in zip(before, after))
            rows.append(f"<tr><td>{text(path)}</td>{cells}</tr>")
    if rows:
        result.append("<h3>Counter changes · baseline → current</h3><div class=sheet>"
                      "<table><tr><th>Path</th><th>Rows out</th><th>Launches</th>"
                      "<th>Upload B</th><th>Read B</th><th>Cache hit partitions</th></tr>"
                      + "".join(rows) + "</table></div>")
    result.append("<h3>Shared state at completion · baseline / current</h3>"
                  f'<div class=pair>{dump(old["shared_after"])}{dump(new["shared_after"])}</div>')
    return "".join(result)


def timeline(trace):
    spans = [s for s in trace["spans"] if s["end_ns"] is not None]
    end = max([1] + [s["end_ns"] for s in spans])
    result = [f'<h2>Host timeline</h2><p>First {min(len(spans), 300)} of {len(spans)} closed spans · '
              f'{text(trace["dropped"])} dropped · {text(trace["open_spans"])} open. '
              'Overlapping intervals share the same clock.</p>']
    for s in spans[:300]:
        start = s["start_ns"]
        length = s["end_ns"] - start
        result.append(f"""<div class="lane">
            <span>{text(s['fragment'])} · {text(s['name'])}</span>
            <div title="{ms(start)} → {ms(s['end_ns'])}">
            <i style="margin-left:{100*start/end:.5f}%;width:{100*length/end:.5f}%"></i></div>
            <span>{ms(length)}</span></div>""")
    return "".join(result)


def render(doc, baseline=None):
    trace = doc["trace"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>Cuberel · Query {text(trace["query_id"])}</title>
    <style>
    body{{font:14px system-ui;color:#162941;background:#f6f8fb;margin:3vw auto;padding:0 3vw;max-width:1420px}}
    h1,h2{{letter-spacing:-.04em}}h2{{margin-top:2em}}p{{color:#4d6278}}
    header{{border-top:4px solid #126f68;padding:12px 0}}small{{letter-spacing:.15em;color:#126f68}}
    .sheet,details,pre{{background:white;border-radius:6px}}.sheet,pre{{overflow:auto}}
    summary,.grid,.body,pre{{padding:12px}}summary{{cursor:pointer}}summary:hover{{background:#e5f2f1}}
    details{{border-bottom:1px solid #e0e8ee}}details[open]>summary{{background:#dcefed}}
    .grid{{display:grid;grid-template-columns:minmax(260px,3fr) 70px 1.8fr repeat(4,1fr);min-width:940px;gap:10px}}
    .grid span,.lane span,td{{overflow-wrap:anywhere;font:12px ui-monospace,monospace}}
    .cpu{{color:#556680}}.device{{color:#007767}}.body{{overflow:auto;max-height:400px}}
    td{{padding:4px 12px}}.pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
    .lane{{display:grid;grid-template-columns:30% 1fr 100px;gap:10px;padding:5px;border-bottom:1px solid #e3e8ed}}
    .lane div{{background:#e6ebf3}}i{{display:block;background:#157d76;min-width:2px;height:100%}}
    </style><header><small>CUBEREL / QUERY {text(trace['query_id'])}</small>
    <h1>{text(doc['backend'] or 'DataFusion')} · {text(doc['mode'])}</h1>
    Planning {ms(doc['planning_ns'])}　 Collect {ms(doc['collect_ns'])}　 Rows {text(doc['output_rows'])}
    　 Profiling {text(doc['profiling'])}</header>
    <h2>Physical plan</h2><p>Expand an operator for its decision and counters.
    Device placement does not imply a launch. A cache hit can bypass a subtree. — means unreported.</p>
    <div class="sheet"><div class="grid"><b>Operator</b><b>Target</b><b>Reason</b><b>Rows out</b>
    <b>Launches</b><b>Upload B</b><b>Read B</b></div>
    {''.join(operator(n) for n in doc['nodes'])}</div>
    <details><summary>Placement decisions before reuse wrappers</summary>{dump(doc['decisions'])}</details>
    {compare(baseline, doc) if baseline else ''}
    <h2>Shared resources and caches</h2><p>Before placement / after capture.
    Counters and peaks cover the shared objects’ lifetimes, including other queries.</p>
    <div class="pair">{dump(doc['shared_before'])}{dump(doc['shared_after'])}</div>
    {timeline(trace)}</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    html = render(load(args.profile), load(args.baseline) if args.baseline else None)
    with args.out.open("x", encoding="utf8") as out:
        out.write(html)


if __name__ == "__main__":
    main()
