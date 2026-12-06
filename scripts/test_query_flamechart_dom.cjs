"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const { JSDOM, VirtualConsole } = require("jsdom");

function page(path, transformData) {
  const errors = [];
  let html=fs.readFileSync(path,"utf8");
  if(transformData){
    const opening='<script type="application/json" id="timeline">';
    const start=html.indexOf(opening)+opening.length,end=html.indexOf('</script>',start);
    const data=JSON.parse(html.slice(start,end));transformData(data);
    html=html.slice(0,start)+JSON.stringify(data).replace(/</g,'\\u003c')+html.slice(end);
  }
  const dom = new JSDOM(html, {
    runScripts: "dangerously", pretendToBeVisual: true,
    virtualConsole: new VirtualConsole().on("jsdomError", error => errors.push(error.message)),
  });
  assert.deepEqual(errors, [], `script errors in ${path}`);
  return {dom, document: dom.window.document};
}

function key(el, window, keyName) {
  el.dispatchEvent(new window.KeyboardEvent("keydown", {key:keyName, bubbles:true, cancelable:true}));
}

function checkNormal(path) {
  const {dom, document} = page(path);
  assert.equal(document.getElementById("sample").value, "warm-1", "nearest-rank warm on p50 selected");
  assert.equal(document.querySelectorAll(".bar").length, 8);
  const root=document.querySelector('[data-span-id="0"]');
  assert.equal(root.textContent, "完整查询：准备＋执行");
  assert.ok(root.classList.contains("expanded"));
  assert.equal(root.getAttribute("aria-expanded"),"true");
  assert.ok(document.getElementById("selection-rule").textContent.includes("nearest-rank p50"));
  assert.ok(document.getElementById("context").textContent.includes('"backend": "metal"'));
  assert.ok([...document.querySelectorAll(".tick")].some(x=>x.textContent==="100.000 ms"),"axis retains the recorded query-origin offset");
  const sibA=document.querySelector('[data-span-id="5"]'),sibB=document.querySelector('[data-span-id="6"]');
  assert.notEqual(sibA.parentElement.parentElement,sibB.parentElement.parentElement,"overlapping role intervals from different workers occupy separate lanes");
  assert.equal(sibA.style.width,"31.25%");
  assert.equal(sibB.style.width,"25%");
  assert.equal(document.querySelector('[data-span-id="5"]').textContent,"编码 NULL");
  assert.equal(document.querySelector('[data-span-id="6"]').textContent,"编码 NULL");
  assert.equal(document.querySelector('[data-span-id="4"]').textContent,"runtime 上传 API（host）");
  assert.ok(document.querySelector('[data-span-id="4"]').title.includes("profile_runtime_upload_ns"));
  assert.ok(document.querySelector('[data-span-id="5"]').title.includes("cuberel::encode::ValidityEncoder::encode"),"tooltip includes recorded function");
  const zero=document.querySelector('[data-span-id="7"]');
  assert.ok(zero.classList.contains("zero"));
  assert.equal(zero.style.width,"","zero-duration span gets no duration width");
  key(root,dom.window,"Enter");
  assert.equal(document.querySelectorAll(".bar").length,1,"root collapse hides all children");
  assert.equal(document.querySelectorAll(".row").length,1,"empty rows are removed after collapse");
  assert.equal(document.activeElement.dataset.spanId,"0","focus stays on the toggled span");
  assert.equal(document.activeElement.getAttribute("aria-expanded"),"false");
  const collapsed=document.querySelector('[data-span-id="0"]');
  key(collapsed,dom.window," ");
  assert.equal(document.querySelectorAll(".bar").length,8,"space expands the tree");
  const prep=document.querySelector('[data-span-id="1"]'); prep.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("detail-name").textContent,"准备");
  assert.equal(document.getElementById("detail-function").textContent,"未记录（旧 trace）","legacy spans report missing source without guessing from the phase name");
  assert.match(document.getElementById("detail-duration").textContent,/80,000,000 ns/);
  assert.equal(document.getElementById("detail-request").textContent,"—");
  assert.equal(document.getElementById("detail-fragment").textContent,"prepare");
  assert.notEqual(document.getElementById("help-summary").textContent,"—","selecting a span shows its help");
  const encode=document.querySelector('[data-span-id="5"]'),expand=document.querySelector('[data-span-id="6"]');
  encode.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("detail-function").textContent,"cuberel::encode::ValidityEncoder::encode");
  assert.equal(document.getElementById("detail-operation").textContent,"Bitmap::from_iter");
  assert.equal(document.getElementById("detail-source-location").textContent,"src/encode/validity.rs:87");
  expand.focus();
  assert.equal(document.getElementById("detail-name").textContent,"编码 NULL","same phase label remains the same for both spans");
  assert.equal(document.getElementById("detail-function").textContent,"cuberel::expand::ValidityExpander::expand","source follows the focused span, not its shared phase label");
  assert.equal(document.getElementById("detail-operation").textContent,"—","null operation is shown as unavailable");
  assert.equal(document.getElementById("detail-source-location").textContent,"src/expand/validity.rs:142");
  const unavailable=document.querySelector('[data-span-id="4"]'); unavailable.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("detail-function").textContent,"—","explicit null source is unavailable rather than a legacy trace");
  assert.equal(document.getElementById("detail-operation").textContent,"—");
  assert.equal(document.getElementById("detail-source-location").textContent,"—");
  const hostile=document.querySelector('[data-span-id="7"]'); hostile.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("detail-function").textContent,"</code><img src=x>");
  assert.equal(document.getElementById("detail-source-location").textContent,"<svg onload=alert(1)>:7");
  assert.equal(document.getElementById("detail-operation").textContent,"<script>bad()</script>");
  assert.equal(document.querySelectorAll("#detail-function img, #detail-source-location svg, #detail-operation script").length,0,"source strings are rendered as text");
  assert.equal(document.getElementById("track-mode").value,"role");
  assert.ok([...document.querySelectorAll('.row .track-label')].some(x=>x.textContent.includes("查询流程")));
  assert.ok([...document.querySelectorAll('.row .track-label')].some(x=>x.textContent.includes("请求执行（主机）")));
  assert.ok([...document.querySelectorAll('.row .track-label')].every(x=>!x.textContent.includes("ThreadId")));
  assert.ok([...document.querySelectorAll('.bar')].every(x=>!x.title.includes("ThreadId")));
  const mode=document.getElementById("track-mode"),initialCount=document.querySelectorAll('.bar').length;
  mode.value="threads";mode.dispatchEvent(new dom.window.Event("change"));
  assert.equal(document.getElementById("detail-thread-label").textContent,"原始线程");
  assert.equal(document.getElementById("detail-thread").textContent,"ThreadId(42)");
  assert.ok([...document.querySelectorAll('.row .track-label')].some(x=>x.textContent.includes("ThreadId(43)")));
  assert.equal(document.querySelectorAll('.bar').length,initialCount);
  mode.value="role";mode.dispatchEvent(new dom.window.Event("change"));
  assert.equal(document.getElementById("detail-thread-label").textContent,"执行角色");
  assert.equal(document.getElementById("detail-thread").textContent,"请求执行（主机）");
  const before=Number.parseFloat(document.getElementById("chart").style.width);
  document.getElementById("zoom-in").click();
  assert.ok(Number.parseFloat(document.getElementById("chart").style.width)>before);
  key(document,dom.window,"ArrowLeft");
  document.getElementById("fit").click();
  assert.equal(document.getElementById("zoom-label").textContent,"适配");
  const selector=document.getElementById("sample"); selector.value="trace-off"; selector.dispatchEvent(new dom.window.Event("change",{bubbles:true}));
  assert.match(document.querySelector(".empty").textContent,/关闭了 trace/);
  assert.match(document.getElementById("notice").textContent,/不能从中推断/);
  assert.equal(document.getElementById("detail-name").textContent,"选择一个区间");
  assert.equal(document.getElementById("help-summary").textContent,"—","empty sample clears span help");
  assert.equal(document.getElementById("detail-function").textContent,"—","off sample clears source details");
  assert.equal(document.getElementById("detail-operation").textContent,"—");
  assert.equal(document.getElementById("detail-source-location").textContent,"—");
  assert.equal(document.getElementById("detail-request").textContent,"—");
  assert.equal(document.getElementById("help-summary").textContent,"—","off sample clears span help");
  assert.equal(document.getElementById("help-includes").textContent,"—");
  assert.equal(document.getElementById("help-meaning").textContent,"—");
  assert.equal(document.getElementById("fit").disabled,true);
  selector.value="empty"; selector.dispatchEvent(new dom.window.Event("change",{bubbles:true}));
  assert.match(document.querySelector(".empty").textContent,/没有采集到 span/);
  assert.equal(document.getElementById("detail-name").textContent,"选择一个区间");
  assert.equal(document.getElementById("zoom-in").disabled,true);
  assert.match(document.querySelector(".legend").textContent,/不是 GPU 时间/);
  dom.window.close();
}

function checkHelp(path) {
  const {dom,document}=page(path);
  const catalog=JSON.parse(document.getElementById("span-help").textContent);
  const cases=[
    [8,"profile_pipeline_submit_ns"],
    [9,"profile_completion_sync_ns"],
    [10,"profile_readback_api_ns"],
  ];
  const rendered=[];
  for(const [id,name] of cases){
    const bar=document.querySelector(`[data-span-id="${id}"]`);
    assert.equal(bar.title.includes(catalog[name].summary),true,"tooltip may surface catalog summary");
    bar.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
    const value={
      summary:document.getElementById("help-summary").textContent,
      includes:document.getElementById("help-includes").textContent,
      meaning:document.getElementById("help-meaning").textContent,
    };
    assert.deepEqual(value,catalog[name],`${name} renders its own catalog entry`);
    rendered.push(value);
  }
  for(const field of ["summary","includes","meaning"]){
    assert.equal(new Set(rendered.map(entry=>entry[field])).size,3,`${field} explanations differ for all three phases`);
  }
  const unknown=document.querySelector('[data-span-id="11"]');
  unknown.focus();
  assert.equal(document.getElementById("help-summary").textContent,"尚无专门说明，请结合记录的函数和源码位置确认边界");
  assert.match(document.getElementById("help-includes").textContent,/源码位置/);
  assert.equal(document.getElementById("detail-function").textContent,"test::recorded_function","source function remains available for unknown spans");
  assert.equal(document.getElementById("detail-name").textContent,"constructor","prototype names use the unknown-span fallback");
  const mode=document.getElementById("track-mode");mode.value="threads";mode.dispatchEvent(new dom.window.Event("change"));
  assert.equal(document.getElementById("help-summary").textContent,"尚无专门说明，请结合记录的函数和源码位置确认边界","track switching preserves selected help");
  const caveat=document.querySelector(".span-help").textContent;
  assert.match(caveat,/不能相加/);
  assert.match(caveat,/当前版本的打点边界/);
  assert.match(caveat,/不是运行时额外测量/);
  dom.window.close();
}

function checkSerialGrouping(path) {
  const {dom,document}=page(path,data=>{
    for(const sample of data.samples){
      if(!sample.trace?.spans?.length)continue;
      // Same role/depth, successive work, but different worker IDs.
      sample.trace.spans[5].end_ns=350_000_000;
      sample.trace.spans[6].thread="ThreadId(43)";
    }
  });
  const row=id=>document.querySelector(`[data-span-id="${id}"]`).parentElement.parentElement;
  assert.equal(row(5),row(6),"successive intervals share one role lane despite thread migration");
  const mode=document.getElementById("track-mode");mode.value="threads";mode.dispatchEvent(new dom.window.Event("change"));
  assert.notEqual(row(5),row(6),"raw mode restores physical thread separation");
  document.querySelector('[data-span-id="2"]').click();
  const folded=document.querySelectorAll('.bar').length;
  mode.value="role";mode.dispatchEvent(new dom.window.Event("change"));
  assert.equal(document.querySelectorAll('.bar').length,folded,"grouping toggle preserves folding");
  assert.equal(document.querySelector('[data-span-id="2"]').getAttribute("aria-expanded"),"false");
  dom.window.close();
}

function checkWarnings(path) {
  const {dom,document}=page(path);
  assert.match(document.getElementById("notice").textContent,/已丢弃 1 个 span/);
  assert.match(document.getElementById("notice").textContent,/仍未结束/);
  assert.match(document.getElementById("notice").textContent,/parent ended before child; cancellation\/early close/);
  assert.equal(document.querySelector('[data-span-id="4"]').title.includes("未结束"),true);
  const selector=document.getElementById("sample"); selector.value="off"; selector.dispatchEvent(new dom.window.Event("change",{bubbles:true}));
  assert.match(document.querySelector(".empty").textContent,/关闭了 trace/);
  assert.equal(document.getElementById("observation-layer").querySelector('[value="runtime"]').disabled,true,"deep capture layers are disabled when runtime is absent");
  assert.match(document.getElementById("notice").textContent,/Deep capture 未启用/);
  dom.window.close();
}

function checkRuntime(path) {
  const {dom,document}=page(path,data=>{
    const runtime=data.samples.find(s=>s.runtime)?.runtime;
    runtime.dropped=1;runtime.active=2;runtime.pending=3;
  });
  const layer=document.getElementById("observation-layer");
  assert.equal(layer.value,"application","application remains default layer");
  const appExtentBar=document.querySelector('[data-span-id="0"]');
  assert.equal(appExtentBar.style.left,"0%","shared host extent starts at earliest app/runtime endpoint");
  layer.value="runtime";layer.dispatchEvent(new dom.window.Event("change"));
  const queue=document.querySelector('[data-span-id="0"]');
  assert.ok(queue,"runtime events are drawn without a synthetic query root");
  assert.equal(queue.textContent,"metal_queue_wait");
  assert.match(queue.parentElement.parentElement.querySelector(".track-label").textContent,/队列等待/);
  assert.equal(queue.style.left,"87.8049%","runtime endpoint uses shared app/runtime host extent");
  queue.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("detail-event").textContent,"0");
  assert.equal(document.getElementById("detail-related").textContent,"—");
  assert.equal(document.getElementById("detail-callback-drain").textContent.includes("700 ns"),true);
  assert.match(document.getElementById("notice").textContent,/dropped=1，active=2，pending=3/,"partial active/pending runtime data is called out");
  assert.equal(document.getElementById("detail-function").textContent,"运行时事件不记录应用源码","runtime events explain that application source is not captured");
  const launch=document.querySelector('[data-span-id="1"]');launch.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("detail-detail-label").hidden,false);
  assert.equal(document.getElementById("detail-event-detail").textContent,"sum_kernel#42","kernel identity is plain runtime annotation, not a source function");
  assert.equal(document.getElementById("detail-function").textContent,"运行时事件不记录应用源码");
  assert.equal(document.getElementById("show-application").disabled,false);
  document.getElementById("track-mode").value="threads";
  document.getElementById("track-mode").dispatchEvent(new dom.window.Event("change"));
  assert.ok([...document.querySelectorAll(".row .track-label")].some(x=>x.textContent.includes("ThreadId(90)")),"raw thread IDs can be restored");
  document.getElementById("show-application").click();
  assert.equal(layer.value,"application");
  assert.equal(document.activeElement.dataset.spanId,"4","linked application span is selected");
  layer.value="gpu";layer.dispatchEvent(new dom.window.Event("change"));
  const gpu=document.querySelector('[data-span-id="0"]');
  assert.ok(gpu,"command buffer uses actual independent GPU timestamps");
  assert.equal(gpu.style.left,"0%","GPU timestamp zero is valid on its own axis");
  assert.equal(gpu.textContent,"CB#42 · 1 dispatches");
  assert.match(document.querySelector(".axis .track-label").textContent,/GPU 相对时间起点/);
  assert.match(document.getElementById("layer-legend").textContent,/未与 host 校准/);
  gpu.dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.match(document.getElementById("detail-cpu-schedule").textContent,/55,000 ns/);
  assert.match(document.getElementById("detail-ops").textContent,/1/);
  assert.equal(document.getElementById("detail-command").textContent,"CB#42");
  assert.equal(document.getElementById("detail-dispatches").textContent,"event#1 · sum_kernel#42","GPU command shows its actual dispatch event and kernel identity");
  assert.match(document.getElementById("detail-registered").textContent,/901,000,000 ns/);
  assert.match(document.getElementById("detail-callback").textContent,/930,000,000 ns/);
  assert.match(document.getElementById("detail-start-label").textContent,/native 相对/);
  const trackMode=document.getElementById("track-mode");trackMode.value="role";trackMode.dispatchEvent(new dom.window.Event("change"));
  assert.equal(document.getElementById("detail-command").textContent,"CB#42","sparse command ID remains selected across track redraw");
  dom.window.close();
}

function checkRuntimeMissing(path) {
  const {dom,document}=page(path);
  const layer=document.getElementById("observation-layer");
  layer.value="gpu";layer.dispatchEvent(new dom.window.Event("change"));
  assert.equal(document.querySelectorAll(".bar").length,0,"missing GPU timestamps never create a fake GPU bar");
  assert.match(document.querySelector(".empty").textContent,/缺失或未完成/);
  assert.match(document.getElementById("notice").textContent,/不能从 CPU 注册\/回调时间推算 GPU 时间/);
  assert.equal(document.getElementById("detail-name").textContent,"选择一个区间");
  dom.window.close();
}

function checkGPUHelp(path) {
  const {dom,document}=page(path);
  const layer=document.getElementById("observation-layer");
  layer.value="gpu";layer.dispatchEvent(new dom.window.Event("change"));
  document.querySelector('[data-span-id="0"]').dispatchEvent(new dom.window.MouseEvent("mouseenter"));
  assert.equal(document.getElementById("help-summary").textContent,"GPU command summary","GPU command inspector uses gpu_command_buffer catalog entry");
  assert.equal(document.getElementById("detail-function").textContent,"命令缓冲区不记录应用源码");
  dom.window.close();
}

function checkMetadataDefault(path) {
  const {dom,document}=page(path);
  assert.equal(document.getElementById("sample").value,"warm-2","metadata.default_sample_id overrides the fallback median choice");
  dom.window.close();
}

function checkReal(path) {
  const {dom,document}=page(path);
  const data=JSON.parse(document.getElementById("timeline").textContent);
  const expected=data.metadata.default_sample_id;
  if(expected) assert.equal(document.getElementById("sample").value,expected,"metadata default sample is selected");
  const sample=data.samples.find(s=>s.id===document.getElementById("sample").value);
  assert(sample && sample.trace && sample.trace.spans.length,"real on sample selected");
  const spans=sample.trace.spans,bars=[...document.querySelectorAll(".bar")];
  assert.equal(bars.length,spans.length,"every real span is drawn");
  const origin=Math.min(...spans.map(s=>s.start_ns));
  const terminal=Math.max(...spans.map(s=>s.end_ns??s.start_ns));
  const range=terminal-origin||1;
  const depth=new Array(spans.length).fill(0);
  for(const s of spans)if(s.parent_id!=null)depth[s.id]=depth[s.parent_id]+1;
  for(const span of spans){
    const bar=document.querySelector(`[data-span-id="${span.id}"]`);
    assert(bar,`span ${span.id} present`);
    const left=Number.parseFloat(bar.style.left);
    assert.ok(Math.abs(left-(span.start_ns-origin)/range*100)<1e-4,`span ${span.id} true horizontal position`);
    if(span.end_ns!=null&&span.end_ns>span.start_ns){
      const width=Number.parseFloat(bar.style.width);
      assert.ok(Math.abs(width-(span.end_ns-span.start_ns)/range*100)<1e-4,`span ${span.id} true duration width`);
    }else assert.ok(bar.classList.contains(span.end_ns==null?"open":"zero"));
  }
  for(let i=0;i<spans.length;i++)for(let j=i+1;j<spans.length;j++){
    const a=spans[i],b=spans[j];
    if(a.thread!==b.thread||depth[a.id]!==depth[b.id])continue;
    const aEnd=a.end_ns??Number.POSITIVE_INFINITY,bEnd=b.end_ns??Number.POSITIVE_INFINITY;
    if(Math.max(a.start_ns,b.start_ns)<Math.min(aEnd,bEnd)){
      assert.notEqual(document.querySelector(`[data-span-id="${a.id}"]`).parentElement.parentElement,
                      document.querySelector(`[data-span-id="${b.id}"]`).parentElement.parentElement,
                      `overlapping spans ${a.id} and ${b.id} get separate lanes`);
    }
  }
  const recorded=spans.find(s=>s.source?.operation) || spans.find(s=>s.source);
  if(recorded){
    document.querySelector(`[data-span-id="${recorded.id}"]`).dispatchEvent(new dom.window.MouseEvent("mouseenter"));
    assert.equal(document.getElementById("detail-function").textContent,recorded.source.function);
    assert.equal(document.getElementById("detail-operation").textContent,recorded.source.operation??"—");
    assert.equal(document.getElementById("detail-source-location").textContent,`${recorded.source.file}:${recorded.source.line}`);
  }
  const root=document.querySelector('[data-span-id="0"]');
  root.click();
  assert.equal(document.querySelectorAll(".bar").length,1,"real root collapse hides descendants");
  assert.equal(document.querySelectorAll(".row").length,1,"real collapse prunes empty tracks");
  assert.equal(document.activeElement.dataset.spanId,"0");
  root.focus();key(root,dom.window,"Enter");
  assert.equal(document.querySelectorAll(".bar").length,spans.length,"real tree expands");
  const expectedGeometry=spans.map(s=>{
    const bar=document.querySelector(`[data-span-id="${s.id}"]`);
    return [bar.style.left,bar.style.width];
  });
  const nonAsync=spans.find(s=>s.thread!=="async");
  assert.ok([...document.querySelectorAll(".row .track-label")].every(e=>!e.textContent.includes("ThreadId")));
  const mode=document.getElementById("track-mode");mode.value="threads";mode.dispatchEvent(new dom.window.Event("change"));
  if(nonAsync)assert.ok([...document.querySelectorAll(".row .track-label")].some(e=>e.textContent.includes(nonAsync.thread)));
  assert.equal(document.querySelectorAll(".bar").length,spans.length);
  assert.deepEqual(spans.map(s=>{
    const bar=document.querySelector(`[data-span-id="${s.id}"]`);
    return [bar.style.left,bar.style.width];
  }),expectedGeometry,"role/thread switching preserves every true interval position and duration");
  if(sample.runtime){
    const runtime=sample.runtime,layer=document.getElementById("observation-layer");
    mode.value="role";mode.dispatchEvent(new dom.window.Event("change"));
    layer.value="runtime";layer.dispatchEvent(new dom.window.Event("change"));
    assert.equal(document.querySelectorAll(".bar").length,runtime.events.length,"all actual runtime events drawn");
    const points=[...spans,...runtime.events].flatMap(e=>[e.start_ns,e.end_ns].filter(v=>v!=null));
    const first=Math.min(...points),last=Math.max(...points),extent=last-first||1;
    for(const e of runtime.events){
      const bar=document.querySelector(`[data-span-id="${e.id}"]`);
      assert.ok(Math.abs(parseFloat(bar.style.left)-(e.start_ns-first)/extent*100)<1e-4,"runtime start uses exact shared clock");
      if(e.end_ns>e.start_ns)assert.ok(Math.abs(parseFloat(bar.style.width)-(e.end_ns-e.start_ns)/extent*100)<1e-4,"runtime width uses actual endpoints");
    }
    const dispatch=runtime.events.find(e=>e.name==="metal_launch");
    if(dispatch){
      document.querySelector(`[data-span-id="${dispatch.id}"]`).dispatchEvent(new dom.window.MouseEvent("mouseenter"));
      assert.equal(document.getElementById("detail-event-detail").textContent,dispatch.detail);
      document.getElementById("show-application").click();
      assert.equal(document.activeElement.dataset.spanId,String(dispatch.host_span_id),"runtime follows its recorded application owner");
    }
    layer.value="gpu";layer.dispatchEvent(new dom.window.Event("change"));
    const commands=runtime.commands.filter(c=>c.gpu_start_ns!=null&&c.gpu_end_ns!=null);
    assert.equal(document.querySelectorAll(".bar").length,commands.length,"GPU bars require actual endpoints");
    if(commands.length){
      const gpuFirst=Math.min(...commands.map(c=>c.gpu_start_ns)),gpuLast=Math.max(...commands.map(c=>c.gpu_end_ns)),gpuRange=gpuLast-gpuFirst||1;
      for(let index=0;index<commands.length;index++){
        const c=commands[index],bar=document.querySelector(`[data-span-id="${index}"]`);
        assert.ok(Math.abs(parseFloat(bar.style.left)-(c.gpu_start_ns-gpuFirst)/gpuRange*100)<1e-4,"GPU starts use native axis only");
      }
      const index=commands.findIndex(c=>c.ops>0);
      if(index>=0){
        document.querySelector(`[data-span-id="${index}"]`).dispatchEvent(new dom.window.MouseEvent("mouseenter"));
        const c=commands[index];
        assert.equal(document.getElementById("detail-command").textContent,`CB#${c.id}`);
        for(const link of c.dispatches)assert.ok(document.getElementById("detail-dispatches").textContent.includes(`event#${link.event_id} · ${runtime.events[link.event_id].detail}`));
        assert.equal(document.getElementById("detail-thread-label").textContent,"GPU 轨道");
      }
    }
  }
  dom.window.close();
}

const args=process.argv.slice(2);
if(args[0]==="--real"){
  assert(args.length>1,"expected at least one real rendered timeline");
  for(const path of args.slice(1))checkReal(path);
}else{
  const [normal,partial,help,runtime,runtimeMissing,gpuHelp,defaultSample,...realPaths]=args;
  assert(normal && partial && help,"expected generated normal, partial, and help HTML paths");
  checkNormal(normal);checkSerialGrouping(normal);checkWarnings(partial);checkHelp(help);checkRuntime(runtime);checkRuntimeMissing(runtimeMissing);checkGPUHelp(gpuHelp);checkMetadataDefault(defaultSample);
  for(const path of realPaths)checkReal(path);
}
console.log("DOM query flamechart checks passed");
