# Correlated runtime observation

The query flamechart can now show three selectable layers: **应用阶段**, **运行时明细**,
and **GPU 命令缓冲区**. Application and runtime intervals share the *exact same*
query `Instant` origin. Runtime tasks carry query, request, partition, originating
application span, causal event and actual dispatch identities across the client →
server boundary. GPU command buffers carry their actual dispatch links. Clicking
**定位应用区间** returns to the originating application span and its recorded function.
The inspector describes each observed operation and shows native command metadata.
Default role tracks reduce thread-pool noise; the original-thread view remains available.

This is an **opt-in isolated diagnostic probe**, not a production CubeCL dependency
change. Ordinary builds still collect only the existing application trace.
`scripts/correlated_observation/prepare.py` archives committed Cuberel and the exact
CubeCL pin into a fresh directory, then patches those copies. It never writes the
Cargo source cache, the user's CubeCL checkout, or the primary Cuberel checkout.
Changed upstream anchors fail closed. The complete generated patches and source,
lock, generator and measured-binary hashes accompany the evidence.

## What becomes observable

| Application interval | Runtime observations | What the observation establishes |
| --- | --- | --- |
| Pipeline submission | client enqueue, cross-thread task queue, server launch, kernel cache/load, MSL lowering and driver compilation when performed, actual Metal dispatch encoding | Distinguishes return from client enqueue from later server work. The recorded kernel identity comes from the actual launch. Encoding time is host wall time. |
| Completion synchronization | client synchronous dispatch/queue, Metal flush, event wait and async future wait | Shows which queued host work overlaps the sync queue and the actual wait boundaries. A wait is inclusive elapsed time, not CPU busy time or purely shader time. |
| Read API | dispatch/queue, server read, existing event wait, `read_pitched` CPU copy and result packing | Separates returned-byte copy from queue/wait/pack costs. Byte totals are checked against executor accounting. |
| GPU command buffer | existing native completion callback reads `GPUStartTime`/`GPUEndTime`; actual dispatch links and counts | Measures the command-buffer execution interval, including all its encoded work. Not an individual shader interval, occupancy or busy-time counter. |

The copy/build/flush scopes are at the actual pinned runtime call sites; consult
`runtime.patch` for their exact boundaries. Kernel loaded-cache-hit covers only
the successful clone/return after lookup. `kernel_load_missing_or_queued` can
include a previously queued job; it does not automatically mean a new compile.
First-query samples retain the actual lowering/library/pipeline build scopes;
warm samples show cache hits when observed. “First” means first query in a fresh
process; driver/disk caches are not cleared.

Runtime hierarchy means synchronous same-thread containment. A causal reference
across threads is **not** a time parent: server work can outlive the application
API that enqueued it. Cross-thread queues record both start and end thread IDs.
Overlapping intervals remain overlapping; category totals use interval unions.
The API coverage report clips related runtime intervals to the API interval and
reports the remaining unobserved portion explicitly. It includes passive waits
and is not exclusive CPU cost. No aggregate durations are placed sequentially to
manufacture a query. No self time or full critical path is claimed.

## Clocks and GPU limits

Apple defines [GPUStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)
and [GPUEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime)
as seconds relative to system mach time, available after command completion.
The probe reads them inside the existing completion handler, after preserving
its existing fault and temporary-storage handling. It installs no extra callback,
GPU wait, read, launch or command buffer. Native timestamps are converted from
seconds to nanoseconds; their f64 source precision is not improved by conversion.

Native timestamps have **not been calibrated to Rust's query Instant**. The viewer
therefore uses a separate native-relative GPU axis, with an explicit warning.
Absolute native integers remain in raw JSONL. Python subtracts the native origin
using integers before sending relative values to JavaScript; the original epoch
is retained as a decimal string, avoiding JS integer precision loss. Do not
subtract the GPU duration from a host wait or infer host/GPU overlap from these
separate axes.

[Metal `kernelStartTime`](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime)
and `kernelEndTime` describe **CPU driver command-buffer scheduling**, not shader
kernels. Only their duration is shown, labeled accordingly. Callback arrival is a
query-host timestamp; it is not the GPU end timestamp. Command-buffer intervals
cannot resolve the GPU duration of the 11 dispatches in a work buffer.
Per-kernel GPU duration remains unavailable.

No OS scheduling/on-CPU events are collected. An observed event wait cannot be
fully decomposed into GPU work, driver latency, wakeup latency and descheduling.
This view makes runtime boundaries deterministic and correlated, while leaving
these unmeasured causes explicit. A stronger critical-path analysis needs
calibrated clocks plus OS scheduling and GPU counter/sample instrumentation.

## Reproduce

Run from the independent Cuberel worktree. CubeCL is read only here.

```sh
python3 -B scripts/correlated_observation/prepare.py --repo . \
  --runtime-repo /Users/devilhill/Codes/cubecl \
  --revision 1b50bb1 --out target/correlated-reproduction
cargo build --offline --release --all-features --example query_timeline \
  --manifest-path target/correlated-reproduction/cuberel/Cargo.toml \
  --target-dir target/correlated-reproduction-build
python3 -B scripts/correlated_observation/study.py \
  --binary target/correlated-reproduction-build/release/examples/query_timeline \
  --prepared target/correlated-reproduction \
  --out artifacts/execution-viewer/correlated-reproduction \
  --backend metal --rows 1048576 --batch 262144 --warm 10 --repeats 3
python3 -B scripts/query_flamechart.py \
  artifacts/execution-viewer/correlated-reproduction/timeline.json \
  --out artifacts/execution-viewer/correlated-reproduction/viewer.html
```

Use a fresh output directory; existing raw files are never overwritten. The runner
uses one binary with application capture **on in both conditions**; only
`CUBEREL_DEEP_TRACE_FILE` is absent (dormant) or present (capture). Three fresh-process
pairs alternate order. It stops on failure, retains logs/exit status and every
first/warm sample, and checks the typed host oracle, drained resources, identical
work counts, trace identity/endpoints and byte/dispatch accounting. Run sequentially
after builds/tests, away from competing device work. This bounded study is not the
full benchmark matrix. CPU validation uses the actual CubeCL CPU backend.

For one capture, set `CUBEREL_DEEP_TRACE_FILE=/absolute/new/runtime.jsonl` and run
the copied `query_timeline BACKEND on new-app.json [ROWS WARM 1 BATCH]` binary.
Attach the raw pair with `scripts/correlated_observation/import_trace.py APP JSONL
--out TIMELINE --summary SUMMARY`. The CLI refuses existing outputs.

`study.py --out STUDY --analyze-only` revalidates raw records without a GPU or the
original binary. Each capture process gets a complete `rN-capture.timeline.json`.
The default `timeline.json` contains the chosen process, including its first and
all warm queries. The default sample is the *actual* warm query whose duration is
the nearest-rank median of the three process warm p50s. Oversized combined pages
are split rather than raising the viewer's bounds. No synthetic median query is
constructed. `preview.py` renders a static evidence image (matplotlib required;
the supplied font default is macOS-specific).

## Bounds and compatibility

The probe supports one explicitly owned query journal at a time in an exclusive
sequential diagnostic process. It is not a production multi-query tracing API.
Query IDs increase monotonically. Copied application contexts propagate lineage
into runtime tasks and compiler jobs; scopes never hold TLS guards across await.
Generation checks reject stale context and callbacks. RAII cleanup preserves
error unwinding; no device ownership or kernel ABI changes are made.

The journal is capped at 100,000 events / 16,384 native commands per query. Open,
dropped and pending observations remain explicit. `finish` runs outside query
wall timers and drains only *already-installed* CPU callbacks through a bounded
10-second Condvar wait, then writes JSONL. It does not call a GPU API. Strict import
rejects incomplete observations rather than completing their timestamps. Partial
records can be inspected with `--allow-partial`; missing endpoints have no bar.

The optional `sample.runtime` extension keeps `cuberel-timeline-v1` application-only
files valid. Older strict readers will need updating for extended files. The viewer
keeps its input/event budgets, text-only rendering and embedded JSON escaping.
Native wait-only command buffers without existing completion handlers (such as
the separate inter-stream path) are not newly instrumented. The supplied fixture
uses one partition/stream; actual concurrent/multi-partition native correlation
has not been established. The standalone collector tests cover cross-thread queue
handoff, nested scopes, stale query isolation, unwinding, bounds, missing endpoints,
duplicate callbacks and generations; they are not real multi-query GPU validation.

## Recorded evidence

See [the 2026-12-06 evidence](benchmarks/2026-12-06-correlated-observation/README.md)
for a directly viewable offline page, raw-data archive, commands, hashes, actual
measurements and validation limits. Production source and lock remain unchanged.
