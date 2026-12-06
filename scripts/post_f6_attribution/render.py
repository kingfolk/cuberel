#!/usr/bin/env python3
"""Render a self-contained, offline HTML view of a post-F6 attribution report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PAGE = r'''<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F6 后归因报告</title><style>
:root{color-scheme:light;--ink:#17212b;--muted:#586875;--line:#d6dfe5;--panel:#fff;--bg:#f2f5f7;--blue:#3975b7;--purple:#7652a8;--orange:#ca7826;--green:#318467}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.52 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1500px;margin:auto;padding:24px}h1{font-size:30px;margin:4px 0 8px}h2{font-size:21px;margin:0 0 12px}h3{font-size:16px;margin:12px 0 8px}.lead{font-size:17px}.muted,.caption{color:var(--muted)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin:14px 0;box-shadow:0 2px 7px #12202a0a}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}.metric{border:1px solid var(--line);padding:12px;border-radius:8px}.metric strong{display:block;font-size:20px}.callout{border-left:4px solid var(--orange);padding:8px 12px;background:#fff8ed}.caveat{border-left-color:var(--purple);background:#f8f4fc}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.toolbar label{display:flex;gap:7px;align-items:center}select,input,button{font:inherit;padding:7px 9px;border:1px solid #aebbc4;border-radius:6px;background:white;color:var(--ink)}input[type=range]{padding:0}.scroll{overflow:auto;border:1px solid var(--line);border-radius:7px;background:#fff}.timeline{min-width:100%;width:max-content}.lane-label{font-size:12px;fill:var(--muted)}.axis-text{font-size:11px;fill:var(--muted)}.ev{stroke:#fff;stroke-width:1;rx:2}.event-label{font-size:10px;pointer-events:none;fill:#fff}.host{fill:var(--blue)}.gpu-work{fill:var(--green)}.gpu-signal{fill:var(--orange)}.kernel{fill:var(--purple)}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 9px;border-bottom:1px solid #e4eaee;text-align:left;vertical-align:top}th{position:sticky;top:0;background:#f2f6f8;z-index:1}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em;overflow-wrap:anywhere}.table-wrap{max-height:560px;overflow:auto;border:1px solid var(--line);border-radius:7px}.list{margin:6px 0;padding-left:22px}.badge{display:inline-block;border-radius:99px;padding:2px 8px;background:#edf2f6;color:#405360;font-size:12px}.source{font-size:12px;color:var(--muted)}details{margin-top:10px}#tooltip{position:fixed;z-index:10;display:none;max-width:520px;padding:9px 11px;background:#16212b;color:white;border-radius:6px;white-space:pre-wrap;pointer-events:none;font:12px/1.45 ui-monospace,monospace;box-shadow:0 3px 15px #0004}.warn{color:#75410c}.footer{font-size:12px;color:var(--muted);margin:24px 2px}
</style></head><body><main>
<h1>F6 后归因报告</h1><p class="lead">基于三个独立进程、九个样本的诊断性记录。请结合所选样本查看区间与计数。</p>
<div class="panel callout"><strong>解读边界</strong><div>此跟踪会扰动被测路径，展示的成本用于诊断，不等同于无跟踪生产成本。样本选择器默认选择预先指定的 sample 1（首次执行与 warm 样本），不会挑选最快样本。不能据此推断 CPU 胜出，也不构成 p95 稳定性结论。</div></div>
<section class="panel"><h2>运行与延迟</h2><div id="runs"></div><p class="caption">每个运行包含 first 与两个 warm 观测；表中原样呈现输入数据。进程数与总样本数按报告上下文固定为 3 / 9。</p></section>
<section class="panel"><h2>样本选择与摘要</h2><div class="toolbar"><label>样本<select id="sample"></select></label><span id="sampleSummary" class="badge"></span></div><div id="findings"></div></section>
<section class="panel"><h2>Scope 统计</h2><p class="caption">sum 是区间时长之和；union 是区间并集长度。不同 scope 可能重叠，禁止把重叠区间解释为额外墙钟耗时。</p><div id="scopes" class="table-wrap"></div></section>
<section class="panel"><h2>Host 时间线</h2><p class="caption">使用 Host 事件时间戳；按实际 thread 分组，重叠事件使用独立泳道。横轴显示完整时间跨度。事件不代表请求归属；无显式归属数据时不推断窗口/请求成员关系。</p><div class="toolbar"><label>缩放 <input id="hostZoom" type="range" min="0.5" max="8" step="0.25" value="1.5"><span id="hostZoomText"></span></label><span class="badge">悬停区间查看精确值</span></div><div id="hostTimeline" class="scroll"></div></section>
<section class="panel"><h2>Native GPU command-buffer 时间线</h2><p class="caption">GPU 使用独立时钟，横轴以该样本首个 GPU 时间戳为 0 ns。此图绝不与 Host 时钟对齐。区间表示 command-buffer GPU start/end 和可用的 kernel 时间戳；不得解释为 shader 忙碌时间。</p><p id="gpuWarning" class="callout caveat"></p><div class="toolbar"><label>缩放 <input id="gpuZoom" type="range" min="0.5" max="8" step="0.25" value="1.5"><span id="gpuZoomText"></span></label><span class="badge">绿色：ops &gt; 0；橙色：ops = 0（signal-only）</span></div><div id="gpuTimeline" class="scroll"></div></section>
<section class="panel"><h2>原始 Host events</h2><p class="caption">精确保留报告中的事件值；过滤仅影响表格显示，不改变上方时间线。时间窗成员信息未在输入中定义，因此不生成。</p><div class="toolbar"><label>过滤 <input id="eventFilter" type="search" placeholder="名称、线程、detail 或数值"></label><span id="eventCount" class="badge"></span></div><div id="events" class="table-wrap"></div></section>
<section class="panel"><h2>限制与检查</h2><div class="grid"><div><h3>限制</h3><ul id="limits" class="list"></ul></div><div><h3>Checks</h3><pre id="checks" class="mono"></pre></div></div></section>
<p class="footer">本地单文件报告，无外部库、CDN 或网络请求。<button id="download">下载原始 JSON</button></p></main><div id="tooltip"></div>
<script id="report-data" type="application/json">__DATA__</script><script>
'use strict';
const DATA=JSON.parse(document.getElementById('report-data').textContent);
const $=id=>document.getElementById(id), escText=v=>String(v===null?'null':v===undefined?'':v);
const nfmt=n=>Number.isFinite(Number(n))?Number(n).toLocaleString('zh-CN'):escText(n);
const fmtMs=n=>Number.isFinite(Number(n))?`${Number(n).toLocaleString('zh-CN')} ms`:escText(n);
const fmtNs=n=>Number.isFinite(Number(n))?`${Number(n).toLocaleString('zh-CN')} ns`:escText(n);
function cell(tag,text,cls){const e=document.createElement(tag);e.textContent=escText(text);if(cls)e.className=cls;return e}
function table(headers,rows){const t=document.createElement('table'),thead=t.createTHead().insertRow();headers.forEach(h=>thead.appendChild(cell('th',h)));const tb=t.createTBody();rows.forEach(row=>{const tr=tb.insertRow();row.forEach((v,i)=>tr.appendChild(cell('td',v,typeof v==='number'?'num':'')))});return t}
const sampleSel=$('sample');[0,1,2].forEach(i=>{const o=document.createElement('option');o.value=i;o.textContent=`Sample ${i}`;if(i===1)o.selected=true;sampleSel.appendChild(o)});
function runTable(){const rows=(DATA.runs||[]).map(r=>[r.name,fmtMs(r.first_ms),(r.warm_ms||[]).map(fmtMs).join(' / '),fmtMs(r.median_warm_ms)]);$('runs').replaceChildren(table(['运行','First','Warm 样本（顺序）','Warm 中位数'],rows))}
function scopeTable(s){const src=DATA.scope_sources||{},rows=(s.scope_stats||[]).map(x=>{const q=src[x.name]||{};return [x.name,nfmt(x.count),fmtNs(x.sum_ns),fmtNs(x.union_ns),`${q.label||''}${q.path?` — ${q.path}`:''}${q.function?` · ${q.function}`:''}`]});$('scopes').replaceChildren(table(['Scope','Count','Sum','Union','来源文件 / 函数'],rows))}
function listInto(id,items){const ul=$(id);ul.replaceChildren();(items||[]).forEach(x=>ul.appendChild(cell('li',x)))}
function selected(){const i=Number(sampleSel.value),s=DATA.trace_samples.find(x=>x.sample===i);return s||DATA.trace_samples[0]||{sample:i,phase:'unknown',events:[],scope_stats:[],native:{buffers:[]}}}
function summary(s){$('sampleSummary').textContent=`Sample ${s.sample} · ${s.phase} · ${(s.events||[]).length} host events · native buffers ${(s.native&&s.native.buffers||[]).length}`;scopeTable(s);listInto('findings',DATA.findings||[]);$('checks').textContent=JSON.stringify(DATA.checks||{},null,2);listInto('limits',DATA.limits||[]);renderEvents(s);renderHost(s);renderGpu(s)}
function assignLanes(items){const sorted=[...items].sort((a,b)=>Number(a.start_ns)-Number(b.start_ns)||Number(a.end_ns)-Number(b.end_ns));const ends=[];sorted.forEach(e=>{let lane=ends.findIndex(end=>end<=Number(e.start_ns));if(lane<0)lane=ends.length;ends[lane]=Math.max(Number(e.end_ns),Number(e.start_ns));e._lane=lane});return {items:sorted,count:Math.max(1,ends.length)}}
function drawTimeline(target,groups,start,end,zoom,labelPrefix,kind){const span=Math.max(1,end-start),pxPerMs=zoom;const width=Math.max(1000,Math.min(300000,span/1e6*pxPerMs));const laneH=24,headH=26,gap=8,totalH=groups.reduce((a,g)=>a+headH+g.lanes*laneH+gap,8);const nsPerPx=span/width;const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('width',width);svg.setAttribute('height',totalH);svg.setAttribute('class','timeline');svg.setAttribute('viewBox',`0 0 ${width} ${totalH}`);const add=(tag,attrs,parent=svg)=>{const el=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,String(v)));parent.appendChild(el);return el};
let y=8;const ticks=10;for(let i=0;i<=ticks;i++){const x=i*width/ticks;add('line',{x1:x,y1:0,x2:x,y2:totalH,stroke:'#e8edf0'});add('text',{x:x+3,y:13,class:'axis-text'})}
// Replace tick labels with explicit relative milliseconds; retain absolute start/end in hover details.
Array.from(svg.querySelectorAll('.axis-text')).forEach((t,i)=>{t.textContent=`${(i*span/ticks/1e6).toFixed(2)} ms`});
groups.forEach(g=>{const title=add('text',{x:5,y:y+15,class:'lane-label'});title.textContent=`${labelPrefix} ${g.name}`;y+=headH;g.items.forEach(e=>{const evStart=Number(kind==='host'?e.start_ns:e.gpu_start_ns),evEnd=Number(kind==='host'?e.end_ns:e.gpu_end_ns),yy=y+e._lane*laneH+4,x=(evStart-start)/span*width,w=Math.max(1,(evEnd-evStart)/span*width);const rect=add('rect',{x,y:yy,width:w,height:15,class:kind==='host'?'ev host':(Number(e.ops)>0?'ev gpu-work':'ev gpu-signal')});let tip;if(kind==='host')tip=`${e.name}\nstart_ns: ${e.start_ns}\nend_ns: ${e.end_ns}\nduration_ns: ${Number(e.end_ns)-Number(e.start_ns)}\nthread: ${e.thread}\nbytes: ${e.bytes}\ndetail: ${e.detail===null?'null':e.detail}`;else tip=`buffer ${e.id}\nGPU start relative: ${Number(e.gpu_start_ns)-start} ns\nGPU end relative: ${Number(e.gpu_end_ns)-start} ns\nduration: ${Number(e.gpu_end_ns)-Number(e.gpu_start_ns)} ns\nops: ${e.ops}\nregistered_ns (host clock): ${e.registered_ns}\ncallback_ns (host clock): ${e.callback_ns}\ncompleted: ${e.completed}\nkernel_start_ns: ${e.kernel_start_ns}\nkernel_end_ns: ${e.kernel_end_ns}`;const title=add('title',{},rect);title.textContent=tip;if(w>100&&!(kind==='host'&&/^inputprep/i.test(String(e.name)))){const txt=add('text',{x:x+4,y:yy+11,class:'event-label'},svg);txt.textContent=String(kind==='host'?e.name:`CB ${e.id}`)}});y+=g.lanes*laneH+gap});return svg}
function renderHost(s){const events=(s.events||[]).filter(e=>Number.isFinite(Number(e.start_ns))&&Number.isFinite(Number(e.end_ns)));const by=new Map();events.forEach(e=>{const k=escText(e.thread);if(!by.has(k))by.set(k,[]);by.get(k).push({...e})});let groups=[...by].map(([name,a])=>{const x=assignLanes(a);return {name,items:x.items,lanes:x.count}});const start=events.length?Math.min(...events.map(e=>Number(e.start_ns))):0,end=events.length?Math.max(...events.map(e=>Number(e.end_ns))):1;const z=Number($('hostZoom').value);$('hostZoomText').textContent=`${z} px/ms`;const svg=drawTimeline('hostTimeline',groups,start,end,z,'Thread','host');$('hostTimeline').replaceChildren(svg)}
function renderGpu(s){const native=s.native||{},buffers=(native.buffers||[]).filter(b=>b.gpu_start_ns!==null&&b.gpu_start_ns!==undefined&&b.gpu_end_ns!==null&&b.gpu_end_ns!==undefined).map(b=>({...b}));const stamps=buffers.flatMap(b=>[Number(b.gpu_start_ns),Number(b.gpu_end_ns)]).filter(Number.isFinite);const start=stamps.length?Math.min(...stamps):0,end=stamps.length?Math.max(...stamps):1;const warning=`GPU timestamp span: ${fmtNs(end-start)} across ${buffers.length} command buffers. The axis preserves gaps between buffers; cumulative span is not active execution time. Native: sample ${escText(native.sample)}, dropped ${escText(native.dropped)}, pending ${escText(native.pending)}, drain ${fmtNs(native.drain_ns)}.`;$('gpuWarning').textContent=warning;const by=new Map();buffers.forEach(b=>{const k=`Buffer ${b.id}`;if(!by.has(k))by.set(k,[]);by.get(k).push(b)});const groups=[...by].map(([name,a])=>({name,items:a.map((e,i)=>({...e,_lane:0})),lanes:1}));const z=Number($('gpuZoom').value);$('gpuZoomText').textContent=`${z} px/ms`;const svg=drawTimeline('gpuTimeline',groups,start,end,z,'Native','gpu');groups.forEach(g=>g.items.forEach(b=>{if(b.kernel_start_ns!==null&&b.kernel_end_ns!==null&&Number.isFinite(Number(b.kernel_start_ns))&&Number.isFinite(Number(b.kernel_end_ns))){const rects=svg.querySelectorAll('rect.ev');const target=[...rects].find(r=>r.querySelector('title')?.textContent.startsWith(`buffer ${b.id}\n`));if(target){const kx=(Number(b.kernel_start_ns)-start)/(end-start)*Number(svg.getAttribute('width')),kw=Math.max(1,(Number(b.kernel_end_ns)-Number(b.kernel_start_ns))/(end-start)*Number(svg.getAttribute('width')));const k=document.createElementNS('http://www.w3.org/2000/svg','rect');k.setAttribute('x',kx);k.setAttribute('y',Number(target.getAttribute('y'))+10);k.setAttribute('width',kw);k.setAttribute('height',4);k.setAttribute('class','kernel');svg.appendChild(k);const tt=document.createElementNS('http://www.w3.org/2000/svg','title');tt.textContent=`buffer ${b.id} kernel timestamps; not a shader-busy measurement`;k.appendChild(tt)}}}));$('gpuTimeline').replaceChildren(svg)}
function renderEvents(s){const all=s.events||[],q=$('eventFilter').value.toLocaleLowerCase();const visible=all.filter(e=>JSON.stringify(e).toLocaleLowerCase().includes(q));$('eventCount').textContent=`${visible.length} / ${all.length} events`;const rows=visible.map(e=>[e.name,e.start_ns,e.end_ns,Number(e.end_ns)-Number(e.start_ns),e.bytes,e.thread,e.detail===null?'null':e.detail]);$('events').replaceChildren(table(['Name','start_ns','end_ns','Duration ns','bytes','thread','detail'],rows))}
runTable();sampleSel.addEventListener('change',()=>summary(selected()));$('eventFilter').addEventListener('input',()=>renderEvents(selected()));$('hostZoom').addEventListener('input',()=>renderHost(selected()));$('gpuZoom').addEventListener('input',()=>renderGpu(selected()));
$('download').addEventListener('click',()=>{const blob=new Blob([JSON.stringify(DATA,null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='report-data.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)});
summary(selected());
</script></body></html>'''


def load_report(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("format") != "post-f6-report-v1":
        raise ValueError("input must be a post-f6-report-v1 JSON object")
    if not isinstance(data.get("trace_samples"), list):
        raise ValueError("report must contain trace_samples list")
    return data


def render(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return PAGE.replace("__DATA__", payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="report-data.json")
    parser.add_argument("--out", required=True, type=Path, help="new HTML output path")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"refusing to overwrite existing output: {args.out}")
    try:
        data = load_report(args.input)
        page = render(data)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            f.write(page)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"render.py: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
