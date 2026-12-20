# Current Metal completion attribution: 2026-12-01 UTC

Checked completion is a mixed host/device interval. In the enabled probe,
1M/256K has **3.122 ms** of checked completion, **1.090 ms** in the client sync
queue, **1.979 ms** awaiting its returned future, and a **1.110 ms** native
work-bearing command-buffer interval union. At 8M these are **24.901, 9.015,
14.676 and 8.952 ms**. They overlap or describe different boundaries; they are
not an additive partition. Their differences are not measured driver overhead.

The evidence favors host input copies and serialized submit/completion paths
as the next optimization area. It does not support labeling the whole completion
interval as shader execution or deleting its waits. Production source, policy,
dependencies and SQL capability remain unchanged.

## Exact baseline and protocol

[Tooling PR #52](https://github.com/kingfolk/cuberel/pull/52) provides the
[predeclared contract](../../../scripts/completion_attribution/README.md) and
[four-case manifest](../../../benchmarks/sql-completion-attribution.json).
Product baseline is merged `f9a1b0b`, identical in product Rust, examples and
Cargo files to bitmap implementation `ac6411c`. Stock binary SHA-256:
`4f8c8cfd978bb89e3ac877b141d0968f3fcc520fc9ce3308a2ceccbbbfce074c`.
Probe SHA-256:
`82d7b61a362db7528f3e679f58fcdac20fbae60d38f8019b6b1a281519819505`.
Protocol commit `9b9aa6e3fcb6bc84d130de26c71c7c1436b23a30` was clean at sampling.

The isolated probe uses pinned CubeCL `5037c063`, DataFusion 55.2.0, Arrow 59.2.0,
Rust/Cargo 1.99 all-feature release on Apple M1 / 8-core GPU / 16 GiB / macOS 15.5.
All 21 Git-to-path replacements preserve package versions and registry checksums.
Normal dependencies and Cargo source caches are untouched. The archive binds
60 original stock source hashes and the empty source-equivalence diff. Rust
1.95 minimum was not independently tested.

Five fresh-process repeats, 30 warm queries plus first, rotate stock CPU,
stock Metal Off/Host and probe Host dormant/enabled. Even repeats reverse before
rotation: each comparison is baseline-first three times and candidate-first
twice. Threshold 50%, requested NULL 20% except the control, one source chunk /
partition, Batched readback, host 256 MiB / device 64 MiB logical caps. Every
build/test finished first; processes ran sequentially without other agent device
work. Caches are not cleared. Desktop activity and CPU/GPU clocks are uncontrolled;
thermal reports record no warning but do not establish steady clocks/temperature.

**100 processes / 3,100 samples**, **620 native-traced queries**, **69,440 native
command buffers** and **1,145,818 host intervals** pass exact result/schema/NULL/
placement/cap/drain checks and cross-variant work invariants. Native entries
have completed status, valid GPU endpoints, zero pending/dropped callbacks,
and dispatch/work/signal counts matching logical launches and host flushes.

## Whole query and CPU comparison

Times are medians of five per-process nearest-rank warm p50s, in ms; no pooling
or excluded observations. Query time includes SQL/session/plan preparation,
completed execution/merge and Arrow output construction. Fixture/oracle creation,
runtime initialization, validation and output destruction are excluded.

| Case | CPU | Stock Off | Stock Host | Dormant Host | Enabled Host | Stock Off / CPU |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.466 | 8.008 | 8.062 | 8.103 | 7.981 | 2.31x |
| 8M / 256K | 22.376 | 54.823 | 54.721 | 55.345 | 55.711 | 2.45x |
| 1M / 64K | 3.397 | 13.724 | 13.808 | 13.843 | 13.430 | 4.04x |
| 1M / 256K, no NULL | 2.020 | 6.449 | 6.526 | 6.557 | 6.416 | 3.19x |

The M4 CPU-win gate remains unmet. This stock binary is identical to the bitmap
study's candidate: its historical 9.636/61.720 ms versus this run's 8.008/54.823 ms
must not be credited as another implementation speedup. CPU times change too.

| Case | Stock Off p50 range | Enabled p50 range | Stock / enabled median process p95 | Stock / enabled median first |
|---|---:|---:|---:|---:|
| 1M / 256K | 7.967–8.134 | 7.810–8.064 | 8.897 / 8.682 | 117.848 / 132.459 |
| 8M / 256K | 53.342–56.993 | 55.122–55.891 | 56.284 / 59.072 | 166.693 / 164.459 |
| 1M / 64K | 13.578–13.960 | 13.342–13.475 | 14.365 / 13.783 | 121.991 / 122.122 |
| 1M / 256K, no NULL | 6.389–6.575 | 6.371–6.465 | 6.796 / 6.608 | 115.412 / 115.387 |

First queries retain cold execution work without proving a cold driver/disk
cache. P95 from 30 warm samples is an observation, not a confidence bound.

## Perturbation and callback delivery

Percentages are medians of five **paired per-repeat process-p50 changes**,
with their ranges, not ratios of the displayed medians. Dormant includes optional
token/future wrappers and disabled atomic checks. Enabled adds journal and native
getter work. Negative changes are variation, never optimization claims.

| Case | Host vs Off | Dormant vs stock Host | Enabled vs dormant |
|---|---:|---:|---:|
| 1M / 256K | +0.5% (-0.9…+4.0%) | +0.9% (-2.4…+11.8%) | -1.8% (-10.7…-1.1%) |
| 8M / 256K | +0.5% (-4.4…+5.9%) | +1.4% (-2.0…+3.6%) | -0.3% (-1.7…+1.0%) |
| 1M / 64K | +0.2% (-2.2…+2.8%) | +0.1% (+0.0…+2.1%) | -3.6% (-4.0…-2.7%) |
| 1M / 256K, no NULL | +1.3% (+0.4…+2.2%) | +0.1% (-1.8…+1.5%) | -2.0% (-2.3…-0.1%) |

All median deltas are within the predeclared ±5% diagnostic guard, but primary
has a +11.8% dormant pair and a -10.7% enabled pair. This broad variation prevents
treating every component millisecond as an exact production cost. Faster enabled
samples do not establish a product speedup or a zero-overhead profiler.

The probe appends scalar recording to the runtime's existing completion handler,
after its original temporary release and fault handling. It adds no command
buffer, callback, launch, GPU wait or barrier, and no new unsafe Send. After query
timers end, the journal waits only for delivery from those existing handlers
(bounded ten seconds), then serializes without calling a Metal/runtime API.

Callback-drain process-p50 medians are 0.000125–0.000166 ms; the maximum warm
observation is 0.000500 ms, maximum first 0.000209 ms. Drain and serialization
remain outside timers and can affect the next query. Neither is subtracted from
query time. Pending/dropped callbacks or unavailable GPU endpoints reject data.

## Current completion and input costs

These enabled-Host observations follow per-query totals → per-process warm p50
→ median across processes, in ms. Queue is nested in sync dispatch; GPU intervals
can overlap host waiting. Host and native clock origins are never aligned or
subtracted to infer overlap.

| Case | Checked completion | Client sync dispatch | Its queue interval | Await returned future | Server sync body | Native work-buffer union |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.122 | 1.128 | 1.090 | 1.978 | 0.021 | 1.110 |
| 8M / 256K | 24.901 | 10.093 | 9.015 | 14.676 | 0.667 | 8.952 |
| 1M / 64K | 6.783 | 2.439 | 2.125 | 4.317 | 0.069 | 1.778 |
| 1M / 256K, no NULL | 3.043 | 1.068 | 1.036 | 1.964 | 0.019 | 1.107 |

The client queue includes earlier server work, not only OS scheduler delay.
Backend input copying overlaps it by 0.474 ms at 1M and 3.799 ms at 8M. Launch /
cache handling and initialization also occur while the caller is queued. Existing
write-event waits overlap 10.3% / 14.0% / 25.4% / 10.1% of queue-union time in
table order, calculated per query before quantiles. They do not explain all queue
time. Parent/subscopes overlap; do not add or subtract separate medians.

| Case | Aligned owned Bytes | Backend input copy | Queue overlap with that copy | Write-event wait | Server launch body | Nested kernel load | Server read body |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 0.982 | 0.474 | 0.474 | 0.135 | 0.153 | 0.021 | 0.215 |
| 8M / 256K | 8.029 | 3.799 | 3.799 | 1.440 | 1.135 | 0.156 | 2.077 |
| 1M / 64K | 0.808 | 0.414 | 0.410 | 0.645 | 0.484 | 0.064 | 0.882 |
| 1M / 256K, no NULL | 1.001 | 0.465 | 0.465 | 0.130 | 0.141 | 0.020 | 0.213 |

Owned Bytes construction still allocates/copies for alignment; the backend still
copies into shared Metal storage. Their observed costs make host input creation
a concrete optimization candidate. These are not physical bus/DRAM traffic
counters or a zero-copy claim. Native MTLBuffer allocation has median warm count /
time zero in every case, while 8M retains samples with up to three allocations.
Logical device allocations remain nonzero.

## Native execution, scheduling and gaps

Apple defines [GPU start/end](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime)
as command-buffer execution times in system mach time, valid after GPU completion.
The probe reads them in the existing completed handler. Interval union is observed
command-buffer execution wall time, **not shader busy time, occupancy or arithmetic
throughput**. A span also includes gaps between buffers. Valid equal positive
endpoints may yield a zero-length interval; missing endpoints are never zeroed.

[Kernel start/end](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelendtime)
measure CPU driver scheduling of a command buffer, not a compute shader kernel.
That separate native interval union is not the full server queue or all driver
cost. All such timestamps are available here; missing ones would remain null.

| Case | Work / signal buffers | Dispatches | GPU work union | GPU signal union | Work-buffer span with gaps | All-buffer span | CPU scheduling union |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 4 / 28 | 44 | 1.110333 | 0.000792 | 5.086501 | 5.799501 | 0.242499 |
| 8M / 256K | 32 / 224 | 352 | 8.952495 | 0.006127 | 52.685625 | 53.489499 | 1.665123 |
| 1M / 64K | 16 / 112 | 176 | 1.778042 | 0.002788 | 11.250875 | 11.895833 | 0.818164 |
| 1M / 256K, no NULL | 4 / 28 | 44 | 1.107041 | 0.000834 | 3.992250 | 4.691167 | 0.224374 |

The 1M work buffers span 5.087 ms with an execution union of 1.110 ms; 8M spans
52.686 ms versus an 8.952 ms union. The gaps are consistent with the serialized
host/request pipeline but do not identify the unique cause of every gap. This
is not a GPU-utilization percentage. Signal-only GPU intervals are very short;
their CPU submission/event protocol can still cost time.

## Next experiment and limits

Prioritize constructing owned Bytes with suitable alignment directly, avoiding
the measured intermediate reallocation/copy. First prove the public API's
alignment requirements, native-endian value/NULL bits, dense U32 ABI, admission,
lifetimes and error order. Then use a new matched Off A/B study. No saving or CPU
win is predicted by subtracting these component medians.

Evaluate event/completion reuse separately, with explicit multi-stream ordering,
recycled-memory, sticky-fault and cancellation tests. An empty encoder does not
prove there is no queued inter-stream dependency. Do not remove all waits or
classify the whole returned-future interval as removable driver overhead.

Per-kernel GPU costs, bandwidth/occupancy, exact GPU/CPU-wakeup overlap and each
gap's unique cause remain unknown. Additional shader instrumentation is warranted
for a specific kernel hypothesis, not merely because checked completion is large.
M5 relational/string capability work remains separate.

## Validation and evidence

Every first/warm sample matches upload/read calls/bytes, read descriptors,
allocations, launches, count reads, input/completed/fused/unfused requests, output
rows and Host bytes/stage counts across Metal modes. CPU output rows match and
each binary checks exact values/schema/NULL/placement and cap/reservation drain.
Each aggregate also completes one empty request without upload, launch, native
buffer or checked sync. Host/native counts reconcile in every traced sample.

**51 Python tests**, **2 standalone strict Rust journal tests** and **8 isolated
CPU/native Metal bitmap/profiling/lifecycle tests** pass with no failures or
ignored tests. Final tiny/empty/projection smoke passes 15 processes/30 samples.
Product Rust/examples/Cargo match the previously verified 188-test bitmap
baseline; those broad results are reused, not claimed as a new full run.
The isolated path build retains a pinned unused-import warning and no production
dependency is edited. Luna supplied bounded parser/evidence regressions; actual
token usage is unavailable.

The archive retains commands, safe environments, full plans/stderr, stdout,
exits, host/native JSONL, both diagnostic patches, exact source/build/lock/script
identities, thermal reports and validation logs. After extraction, from its
evidence directory run:

```sh
python3 -B scripts/completion_attribution/study.py --out . --analyze-only
python3 -B scripts/completion_attribution/summarize.py --out .
```

Relocated validation reproduces **592 file hashes** and every derived statistic
exactly. Controlled pending callbacks, missing GPU endpoints, incorrect dispatch
counts, changed environments and failed exits are rejected without COMPLETE.
Original binary paths are not needed for offline validation. CSV mirrors normalize
only line endings while preserving parsed cells. Binaries remain excluded from
Git under ignored `target/performance-baselines/sql-bitmap-validity-2026-11-30/`
and `target/performance-baselines/sql-completion-2026-12-01/`.

See [tables](sql-completion-attribution-2026-12-01/tables.json),
[process summaries](sql-completion-attribution-2026-12-01/summary.csv),
[all samples](sql-completion-attribution-2026-12-01/samples.csv),
[host intervals](sql-completion-attribution-2026-12-01/trace-summary.csv),
[native per-query summaries](sql-completion-attribution-2026-12-01/native-summary.csv),
[raw evidence](sql-completion-attribution-2026-12-01/evidence.tar.gz),
[archive verification](sql-completion-attribution-2026-12-01/archive-verification.json)
and [integrity manifest](sql-completion-attribution-2026-12-01/SHA256SUMS).
