# Query host flamechart

The query flamechart expands **完整查询：准备＋执行** into measured preparation,
execution, request/queue, worker, Arrow adaptation, resource preflight, encoding,
pipeline preparation/submission, checked completion, read API, host scalar merge
and final Arrow output scopes. Every rectangle uses endpoints from the **same
query's monotonic host clock**. It preserves chronological position rather than
sorting aggregated stacks. Parent scopes overlap their children; concurrent
intervals are not added or made serial. No self-time calculation is presented.

This complements the [execution graph viewer](execution-visualization.md): the
StageGraph describes device submission dependencies and fusion, whereas this
view describes observed host intervals. Neither supplies per-kernel GPU time.

## Capture and reproduce

Run in the isolated feature worktree. The example reuses the acceptance fixture
and independent typed host oracle: default 1,048,576 rows, one partition,
262,144-row source batches, filter threshold 50%, requested NULL density 20%,
integer SUM/COUNT/MIN/MAX, Batched input/readback and Compact validity. The source
also contains an explicit empty batch. Runtime/fixture/oracle construction,
verification, trace serialization and output destruction are outside query time.
Session registration, SQL/logical/physical planning, device placement/lowering,
and completed collect/merge/Arrow construction are timed.

```sh
cargo build --locked --offline --release --all-features \
  --example query_timeline --target-dir target/visualization
mkdir -p artifacts/execution-viewer/query-flamechart
# Single process: first plus ten warm queries. Refuses an existing output file.
target/visualization/release/examples/query_timeline \
  metal on artifacts/execution-viewer/query-flamechart/example.json
python3 -B scripts/query_flamechart.py \
  artifacts/execution-viewer/query-flamechart/example.json \
  --out artifacts/execution-viewer/query-flamechart/example.html
```

Open the HTML directly; it contains all data/style/script and makes no network
requests. No browser extension, server, package or CDN is required. Expand/collapse
with click, Enter or Space. Fit, zoom, horizontal scrolling and arrow keys expose
short stages; hover/focus shows exact endpoints, duration, request, partition,
fragment and display role (or the original thread in thread mode). First/warm
and On/Off samples remain selectable. The default view groups query flow, request
execution and other host processing
without splitting serial work merely because the thread pool chose another
worker. The original-thread view remains selectable. Both views share one clock
and retain separate lanes for overlapping intervals, including overlapping
siblings. Zero/open scopes use markers;
unobserved ends are never extended to query completion.

`cpu` selects the actual CubeCL CPU backend; Metal never falls back to CPU. CLI:
`query_timeline BACKEND on|off OUTPUT [ROWS WARM PARTITIONS BATCH_ROWS]`.
This aggregate benchmark deliberately accepts one partition; separate tests
cover multi-partition filter/project and concurrent query isolation.

A bounded same-binary perturbation check runs sequential fresh processes in
rotating Off/On order, retaining first and every warm sample, commands, logs,
source/lock/binary identities, work counters and failed process exit statuses:

```sh
python3 -B scripts/query_timeline_benchmark.py \
  --binary target/visualization/release/examples/query_timeline \
  --out artifacts/execution-viewer/query-flamechart/metal-study \
  --backend metal --repeats 3 --warm 10
python3 -B scripts/query_flamechart.py \
  artifacts/execution-viewer/query-flamechart/metal-study/timeline.json \
  --out artifacts/execution-viewer/query-flamechart/metal-study/flamechart.html
```

Run after builds/tests, with no other device work. A study output directory must
be new. Per-process nearest-rank warm p50/p95 and paired On/Off p50 changes are
reported without pooling processes. The default graph is the **actual On warm
query** at the median of the process warm p50s; all its scopes come from that
query. First means first query in a fresh process, not cleared driver/disk caches.
Desktop load, CPU/GPU frequency and OS scheduling are uncontrolled. Perturbation
is diagnostic and never evidence of an optimization or a universal overhead.

## Library lifecycle and bounds

The `datafusion` feature exposes `cuberel::trace::{QueryTrace, TraceContext,
TraceSpan}` and `AdapterOptions::with_trace_context(context)`. Existing
`execution_snapshot` v1, graph capture, profiling modes and SQL eligibility remain
unchanged. Trace is independently opt-in; Host/Device profiling is not required,
and no Device window is opened by the timeline. No Cargo dependency/cache/backend
patch, kernel identity, ABI, extra wait/read/launch or device callback is added.

Create a new `QueryTrace` and physical plan per query. Explicit contexts preserve
lineage across async/task boundaries. Start the execution span before binding its
context into adapter options; keep it alive through collect and any worker drain,
then drop parent/root spans, seal and export. The example first prepares the
ordinary DataFusion physical plan, then performs the adapter rewrite **inside
execution setup**, in a measured `设备计划放置与 lowering` span. It does not shift
that work backwards into preparation for visual convenience.

```rust,ignore
let trace = cuberel::trace::QueryTrace::new(20_000);
let query = trace.context().span("完整查询：准备＋执行");
// Use explicit child spans around the caller's preparation work.
let execution = query.context().span("执行");
let options = AdapterOptions::with_executor(executor)
    .with_trace_context(execution.context());
// Rewrite/execute a fresh plan with these options; await collect/drain normally.
drop(execution);
drop(query);
trace.seal();
let raw_json = trace.snapshot();
```

The generic library permits arbitrary root/phase names. The benchmark viewer's
`cuberel-timeline-v1` envelope expects the Chinese query root and preparation /
execution names shown above (partial/error captures can omit unentered phases).
The envelope stores samples plus metadata; each trace stores query identity,
`clock=monotonic_host_ns`, nanosecond endpoints, index-based span/parent IDs,
thread, optional request ID/partition/fragment, dropped count, open count,
containment violations and seal state. Query IDs are unique within a process;
merged studies namespace samples by process/repeat.

The collector clamps to 100,000 spans per query (zero retains none), allocates as
scopes start and bounds names/fragments to 256 characters. It retains scalar/text
metadata only, never device buffers. A rejected scope disables its descendant
subtree; `dropped` counts rejected **enabled scope roots**, not every skipped
low-level hook. Sealing prevents new scopes but does not end or wait for admitted
ones. Snapshot is a read-only copy taken under the query journal's mutex. Export
outside query timers; live snapshots may contain open intervals.

TLS attachment is solely for synchronous worker hooks and restores its predecessor
on error/unwind. Its guard is deliberately not Send and must not cross await.
Async callers must use explicit contexts, not ambient TLS. Engines/plans retain
contexts, so reused plans do not automatically become a new query. Closing a
parent early (e.g. caller cancellation while an admitted worker continues) is
reported as a containment violation with actual endpoints preserved. Keep the
root alive through drain for a complete trace. Missing ends remain null; errors
are not reclassified as successful queries.

The viewer also bounds input size, sample count, per-query/total spans, text and
exact integers; it rejects duplicate keys, malformed lineage/counts, unsafe
numbers and overwriting output. It safely embeds data and uses textContent.
Very large journals may need smaller capture limits/fewer samples to fit the
viewer budget; truncation is visible rather than silently dropping captured data.

## Interpretation limits

- All scopes are **host wall time**. Checked completion/readback can include GPU
  progress, server queue work, driver waits and host scheduling. They are not
  measured shader time or pure bus transfer.
- Pipeline prepare/submit include the existing descriptor/budget/runtime calls.
  They do not isolate per-kernel compilation or individual GPU execution. Fine
  scopes are only those already instrumented; uninstrumented gaps stay gaps.
- This change does not hook the CubeCL server thread. Such work may run during
  a visible submit/sync interval, without its own captured span.
- Native Metal command-buffer timestamps use a separate clock domain. They are
  not imported or fabricated into this common host axis. Per-kernel GPU timing
  remains unavailable.
- The external `wall_ns` includes the tiny root-scope opening/closing boundary;
  the root rectangle uses its own actual endpoints. Neither is adjusted to make
  them numerically identical. Capture allocation/checks/serialization are excluded.
- The prior browser file-URL policy denial is respected. DOM behavior can be
  tested with jsdom, and a static preview can be rendered from raw spans; neither
  constitutes a browser screenshot or validates browser layout.

Focused checks:

```sh
cargo test --locked --all-features --lib trace::tests
cargo test --locked --all-features --test datafusion_trace \
  --test datafusion_profiling --test datafusion_stage_capture \
  --test datafusion_snapshot -- --test-threads=1
python3 -B -m unittest scripts/test_query_flamechart.py -v
```

Native Metal checks require the normal host device permissions. Source, raw runs,
preview, summary and final verification results for this delivery are retained
under `artifacts/execution-viewer/query-flamechart/` in the independent worktree.

## Recorded release example

The [December 6 evidence](../experiments/benchmarks/query-flamechart-2026-12-06/README.md)
contains a directly renderable selected query, static preview and all raw runs.
The actual selected Metal warm query is 5.609 ms (248 spans); across three paired
process p50s, enabling capture adds a median 8.85% (range 5.76–10.08%). This is
observable diagnostic perturbation, not exact uninstrumented phase cost. Native
CPU/Metal results, work counters and drain checks pass.

## Source function inspector

New captures optionally store `source: { function, file, line, operation }` on
each span. The right inspector displays the recorded enclosing Rust function,
its instrumentation file/line and an optional main call covered by the scope.
These are source identities, not sampled stacks or separate function timers.
For example, aggregate `完成同步与导出（host）` is a scope inside
`cuberel::datafusion::global::GlobalPlan::run`, primarily calling
`cuberel::DevicePipeline::materialize`; the projection scope instead calls
`DevicePipeline::materialize_arrow`. Identical phase labels do not select a
guessed function. File/line refers to the captured build's source revision.

The `trace_source!()` macro obtains the enclosing function identity from the
compiler and file/line from the call site. Existing low-level profiling hooks
record their own sites, preserving names through closures and worker boundaries.
Explicit callers can use
`context.span_with_source("phase", cuberel::trace_source!())`. Static references
are retained during capture; source text serialization occurs during export.
Source strings are bounded to 1024 characters. No symbolizer, stack walk or
additional device operation is introduced.

The updated v1 reader still accepts old traces without source fields and labels
them as unrecorded. Null means unavailable. Use the updated viewer for new
source-bearing captures; older strict viewers reject the added optional field.
The execution graph snapshot format remains unchanged. All source strings render
as text, including caller-supplied names.

## Display tracks without thread-pool noise

The default **执行角色（合并线程）** view groups `async` spans as 查询流程,
synchronous spans carrying a request ID as 请求执行（主机）, and remaining
synchronous spans as 主机处理. These are presentation groups derived from the
existing metadata, not additional runtime observations or proof of one CPU core.
Successive intervals at the same depth share a lane despite different ThreadIds;
overlapping intervals still occupy separate lanes. No timestamps, span IDs,
lineage, durations or raw input are changed.

Choose **原始线程** to restore physical thread grouping and original ThreadIds in
the inspector/tooltips. Switching views preserves folding, selected source
details and zoom/scroll state. Default labels/tooltips avoid raw thread numbers,
while request/partition/fragment and source-function details remain available.

## Span explanations

The inspector includes a plain-language summary, included work and timing
interpretation for each known Cuberel span. The versioned source convention is
maintained in `scripts/query_flamechart_help.json`; it is embedded into generated
HTML, requiring no fetch, server or package at view time. Keep this JSON file
beside the Python renderer and HTML template when copying the generation tools.
Unknown/custom names receive an explicit fallback rather than inferred behavior.
The explanation is documentation of instrumentation boundaries, not extra trace
telemetry or a sampled call stack. Existing raw traces and timings are unchanged.

The [Chinese reading guide](query-span-guide.zh-CN.md) explains submission,
completion waits and read APIs in detail. In particular, a host submit is not
complete GPU execution, synchronization can include runtime/queue/scheduling wait,
and a read API duration is not pure copy time. Parent/child intervals overlap and
must not be added. Descriptions should be checked against the captured build's
source when interpreting old or custom traces.

## Thread CPU time per span

Wall time alone cannot tell whether a host span was computing or waiting.
`QueryTrace::with_thread_cpu_time(limit)` (instead of `QueryTrace::new`) also
records `cpu_ns` on every **thread-bound** span: CPU time the thread consumed
between the span's start and end (`CLOCK_THREAD_CPUTIME_ID`, Apple and Linux).

- `cpu_ns ≈ wall`: the thread was computing (encode, decode, Arrow export…).
- `cpu_ns ≪ wall`: the thread was waiting, blocked on a lock/queue/device sync,
  or descheduled. Which of those it was is not distinguished.
- `null`: async spans (they can cross threads), spans dropped on a different
  thread, or a platform without the clock. Default `QueryTrace::new` captures
  omit the field entirely, so older readers keep working.

Each thread-bound span costs two extra clock reads (~0.17 µs each measured on
Apple Silicon), so this mode is opt-in and its perturbation should be reported
alongside results. The CPU start is read right after the wall start and the
CPU end right before the wall end, so the CPU interval lies inside the wall
interval; sub-microsecond spans can still read slightly above 100% from clock
granularity (~42 ns ticks, ~170 ns per read).

The example enables it with `CUBEREL_TRACE_THREAD_CPU=1`:

```sh
CUBEREL_TRACE_THREAD_CPU=1 target/visualization/release/examples/query_timeline \
  metal on artifacts/execution-viewer/query-flamechart/cpu.json
```

The HTML viewer draws a dark strip at the bottom of each application bar whose
width is `cpu_ns / wall` and shows `线程 CPU 时间 · 占 wall N%` in the inspector.
The Perfetto export adds `cpu_ns` and `cpu_pct_of_wall` to slice args, e.g.:

```sql
-- Thread-bound spans that mostly waited
select name, count(*) as n, sum(dur) as wall_ns,
       sum(extract_arg(arg_set_id, 'args.cpu_ns')) as cpu_ns
from slice where extract_arg(arg_set_id, 'args.cpu_ns') is not null
group by name order by wall_ns - cpu_ns desc limit 15;
```

## Perfetto export

`scripts/timeline_perfetto.py` converts the same `cuberel-timeline-v1` file
(application-only or with the correlated runtime extension) into Chrome Trace
Event JSON. Open it at [ui.perfetto.dev](https://ui.perfetto.dev) with **Open
trace file**; Perfetto parses it locally in the browser. This gives SQL queries
over spans (`slice`, `args`), area selection with aggregated durations, search
and pinning without extending the custom viewer.

```sh
python3 -B scripts/timeline_perfetto.py \
  artifacts/execution-viewer/query-flamechart/example.json \
  --out artifacts/execution-viewer/query-flamechart/example.perfetto.json
# --sample ID (repeatable) / --default-only to pick samples;
# --tracks threads for original ThreadIds instead of execution roles.
```

Mapping rules:

- One Perfetto process per traced sample; samples all start at their own
  query-clock origin, so they overlap on the x axis for side-by-side comparison.
  Off samples have no trace and are listed in the output metadata only.
- Application spans and runtime events share the query host clock and live in
  the same process. Runtime queue intervals get their own tracks plus a
  `队列深度` counter (number of simultaneously queued tasks).
- GPU command buffers aligned to the query clock (captures with `host_clock`,
  see [correlated observation](correlated-observation.md#hostgpu-clock-alignment-2026-12-08))
  join the sample's process together with a `GPU 忙碌` counter, so GPU idle
  periods line up directly with host submit/wait spans. Older captures keep a
  separate process labelled `独立 GPU 时钟，未与主机对齐` whose x axis is
  relative to the native origin; do not read host/GPU overlap across the two.
- A slice nests only under its **recorded** parent. Overlapping siblings and
  spans whose parent lives on another track get extra lanes (`#2`, `#3`…), so
  Perfetto depth never invents a parent/child relation. Begin/End events keep
  ns-exact durations after Perfetto's import rounding.
- Unfinished spans become instant markers named `…（未结束）`; they are never
  stretched to the query end.
- Slice args carry span/event IDs, parent IDs, request/partition/fragment, the
  recorded source function and file:line, the help-catalog summary (`说明`),
  bytes and derived `GB_per_s` for runtime copies, and kernel names on GPU
  command buffers. The root slice carries the sample's wall time, result and
  `work.*` counters.

Example queries in Perfetto's Query (SQL) page:

```sql
-- Largest host intervals across the selected samples
select name, dur, extract_arg(arg_set_id, 'args.function') as function
from slice order by dur desc limit 20;
-- Total observed time per runtime operation (overlaps not removed)
select name, count(*) as n, sum(dur) as total_ns
from slice where category like 'runtime.%' group by name order by total_ns desc;
```

Checked with `python3 -B -m unittest scripts/test_timeline_perfetto.py -v`,
including both recorded evidence files. Loading the correlated evidence into
the Perfetto UI imported all 2630 slices with no import errors; every nested
slice's Perfetto parent equalled its recorded parent and every duration matched
the recorded nanoseconds exactly.

## Correlated runtime and Metal layers

The optional [correlated diagnostic probe](correlated-observation.md) adds actual
client/server queues, copies, kernel loading/encoding, synchronization and read
work on the same query-host clock. The GPU layer shows real command-buffer timing
on a separate, explicitly uncalibrated native axis, with actual dispatch links.
Application-only captures remain supported; ordinary builds do not enable this
probe. See the linked guide for reproducible isolated builds, bounds and limits.
