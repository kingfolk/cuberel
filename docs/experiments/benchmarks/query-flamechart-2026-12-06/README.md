# Query flamechart evidence — 2026-12-06

The new [host flamechart](../../../design/query-flamechart.md) uses actual query-local
monotonic endpoints, not the historical phase CSV. The selected native Metal
warm sample is `r0-metal-on-10`: external whole-query wall **5.608500 ms**,
root span **5.608000 ms**, preparation **0.815791 ms**, execution **4.791750 ms**.
The 248 intervals all belong to that query; no phase medians were stitched.
Small gaps and the outer/root timing boundary are retained as observed.

![Static raw-span preview](preview.svg)

Generate a directly openable standalone interactive view:

```sh
python3 -B scripts/query_flamechart.py \
  docs/experiments/benchmarks/query-flamechart-2026-12-06/selected-query.json \
  --out query-flamechart.html
```

Expand root/preparation/execution/request/worker stages, zoom/pan/fit and hover or
focus individual intervals. The selected sample is the actual warm query at the
median of three per-process nearest-rank p50s (10 warm samples per process).
The archive retains every sample and the complete study for selection of other
first/warm or Off/On observations.

## Workload and measurement

Source/binary baseline: `df740d7`, based on merged PR #66 at `ca94276`.
Exact source/lock/binary hashes, Rust/compiler version, platform, commands and
full plans are in archived `identity.json` and per-process logs. The benchmark's
product Rust/example sources were committed; its recorded working status also
shows the four in-progress viewer files, which do not build into the binary.
This is an all-feature **release** binary, native Metal, Apple M1 / macOS 15.5.

- 1,048,576 acceptance-fixture rows; source batch 262,144; one source chunk and
  one partition; filter threshold 50%; requested NULL density 20%.
- Integer SUM/COUNT/MIN/MAX; Batched input/readback; Compact validity.
- SharedResources defaults: logical host cap 512 MiB, device cap 256 MiB.
  These caps differ from the older archived attribution matrix; no historical
  latency comparison is made.
- 5 actual input requests including one empty; 44 kernel launches, 4 upload calls,
  16 upload descriptors / 8,650,752 bytes; 12 read API calls, 36 descriptors /
  144 bytes. All **66 queries** (6 fresh processes × first + 10 warm) match the
  independent typed host oracle, schema, work counters and reservation drain.
- Timeline independently toggled On/Off; existing ProfilingMode stays Off in both.
  Query wall includes session/SQL/physical-plan preparation, adapter placement /
  lowering, completed collection, merge and Arrow output. Initialization,
  fixture/oracle construction, checking and serialization are excluded.
- Performance runs are sequential after builds and device tests. Desktop load,
  clocks and OS scheduling are uncontrolled. First samples do not prove cold
  OS/driver caches. No sample/outlier is removed.

## Perturbation

Times below are individual **process nearest-rank warm p50**, not pooled samples:

| Repeat | Timeline Off, ms | Timeline On, ms | Paired change |
|---|---:|---:|---:|
| 0 | 5.152333 | 5.608500 | +8.85% |
| 1 | 5.207916 | 5.507750 | +5.76% |
| 2 | 5.173916 | 5.695333 | +10.08% |

Median paired change: **+8.85%**, range **+5.76% to +10.08%**. This exceeds a 5%
diagnostic-overhead goal; use the chart to inspect observed nesting/ordering,
not as exact uninstrumented production cost. No optimization or universal
capture-cost claim follows. Capture defaults to disabled. Off still contains
this implementation's dormant hooks; this is not a comparison to an older
binary without hooks. First queries and process p95s remain in summary/raw data.

A separate real CubeCL CPU smoke uses 4,096 rows / 1,024 batch and one fresh
process per mode, first + 3 warm = **8 queries**. Both modes preserve exact results
and work. Its noisy observed p50 changes from 15.702 to 12.380 ms; that single
small run is **not** evidence that collection accelerates CPU execution, nor a
CPU/Metal comparison (the workloads differ). It only validates capture on CPU.

## Validation and limits

Eleven focused Rust integration tests passed across native CPU/Metal: timeline
isolation/multiple partitions/empty input/error endpoints and unchanged work,
existing profiling, graph capture and snapshot export. Two trace unit tests and
two CPU/Metal cancellation/drain unit tests passed. Cancellation preserves admitted
worker spans until actual completion; closing a parent early is explicitly marked.
Runtime-free DataFusion and no-feature library checks, the runtime-free example,
strict scoped Clippy, rustfmt and whitespace checks passed. The pinned debug
linker's large unwind-table warning remains nonfatal.

Python/schema and jsdom interaction checks validate safe embedding, malformed and
partial data, actual span widths/positions, overlap lanes, folding/keyboard focus,
first/warm selection and Off/empty state. The static preview was visually
inspected. The prior browser file-URL denial was respected: no browser workaround
or browser screenshot was used; browser layout remains unverified.

All intervals are **host wall**, including submit/sync/read API waits. There are
no per-kernel GPU timestamps and no calibrated Metal GPU/host clock correlation.
The unmodified CubeCL server's internal work is not independently traced.
Nested/overlapping durations must not be added; self time is not calculated.

The archive also retains the initial failed `metal-study/r0-off` process: an
example-only validation bug checked only the physical root, while the actual
aggregate sits below a ProjectionExec. The fixed check traverses wrappers;
`metal-study-v2` contains the complete rerun. Failed records are retained rather
than relabeled as successful samples.

`evidence.tar.gz` includes the two studies, the initial failure, build/check logs,
raw preview generator and the acquisition sources at the measured revision.
`SHA256SUMS` binds this directory's files; each study also has its own raw hashes.

## Source-function inspector follow-up

`source-functions-selected-query.json` is a fresh source-bearing Metal sample
captured at `ed8152f` (based on merged PR #67). Render it with the updated viewer:

```sh
python3 -B scripts/query_flamechart.py \
  docs/experiments/benchmarks/query-flamechart-2026-12-06/source-functions-selected-query.json \
  --out source-functions.html
```

Select `完成同步与导出（host）`: the inspector shows the recorded enclosing
`cuberel::datafusion::global::GlobalPlan::run`, its timing site at
`src/datafusion/global.rs:486`, and the main covered call
`cuberel::DevicePipeline::materialize`. These are distinct source roles, not
separate measured timers or a sampled call stack. Other phases keep their own
recorded sites, even when human-readable phase names match.

All 11 fresh Metal queries matched the typed host oracle, schema, stable work
counts and resource drain; all 2,728 spans have source identities. Three trace
unit tests, six CPU/native Metal profiling/trace integration tests, six Python
viewer checks and real Metal DOM source/geometry checks passed, as did strict
scoped Clippy and the no-feature library check. A fresh optional CPU demo process
was interrupted to avoid contending with concurrent external builds; the CPU
regressions already passed. This follow-up validates source mapping and makes
no new timing/perturbation comparison.

`source-functions-evidence.tar.gz` retains raw capture, binary/source identity,
query plans, validation logs and that interrupted CPU attempt. Original earlier
samples and their timings have not been changed or annotated with guessed names.
