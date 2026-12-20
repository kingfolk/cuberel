# Pinned Metal runtime attribution: 2026-11-29

The clearest actionable costs are **client input allocation/copying and Arrow
NULL expansion**. The broad completion interval also remains large, but it is
now split into queued server work and waiting on the returned Metal event.
The input-write barrier exists on every write; its measured wait is substantially
smaller than the client copy scopes in these fixtures. Removing that barrier is
not the first optimization supported by this evidence.

This report establishes a reproducible diagnostic baseline, not a performance
improvement. Production sources, SQL placement, readback defaults and the pinned
runtime dependency remain unchanged. DataFusion CPU wins every stock Off case.

## Identity and fixed experiment

The [protocol](../../../scripts/runtime_attribution/README.md) and
[manifest](../../../benchmarks/sql-runtime-attribution.json) were fixed before
sampling. Query sources are merged Cuberel `9fb65ef34e51ff46a917e49fb46c690a2bd769dc`
and CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`. Tooling at measurement is
`b9f59860035edd56be030ea68f7c19efbd27e82c`. Isolated git archives receive a
reviewable diagnostic patch; Cargo caches and the separate CubeCL worktree are
not edited. Source digests, exact patches, lockfiles and binary hashes are saved.
Exactly 21 CubeCL packages change from git to local paths with the same versions;
registry versions and checksums remain fixed.

Hardware is Apple M1, 8 CPU cores, 16 GiB RAM, macOS 15.5; Rust/Cargo 1.99,
DataFusion 55.2.0 and Arrow 59.2.0. All builds/tests finished before measurement.
100 sequential fresh processes produced **3,100 verified samples**, including
100 first queries and 3,000 warm queries. The enabled probe recorded 1,180,538
host intervals without dropped events or live spans at sample boundaries.
Each case uses five process repeats, 30 warm queries, and rotates CPU, stock
Metal Off/Host, patched Host disabled/enabled. No other agent device work ran;
OS/driver caches and ordinary desktop activity are not under experimental control.
`pmset` recorded no thermal/performance warning; it did not supply CPU power
status, so this does not establish a fixed power/frequency state.

Four aggregate fixtures use threshold 50%, one source chunk/partition, Batched
readback, and 256 MiB host / 64 MiB device adapter logical limits:

| Case | Rows | Session batch | Requested NULLs |
|---|---:|---:|---:|
| primary | 1,048,576 | 262,144 | 20% |
| scale8m | 8,388,608 | 262,144 | 20% |
| batch64k | 1,048,576 | 65,536 | 20% |
| no-null | 1,048,576 | 262,144 | 0% |

The no-NULL case changes input values/validity and query results; it is a data
control, not a before/after implementation speedup. It still uploads dense
all-ones validity planes. The batching control preserves the fixture/payload
but changes request, launch, and readback counts together.

## Complete-query baseline and perturbation

Times are ms: median of five **per-process nearest-rank warm p50s**. Query time
includes SQL/session/plan preparation and completed execution/output construction;
fixture/oracle creation, runtime initialization, validation, trace serialization
and output destruction are excluded. First queries include execution-time cold
work such as kernel preparation; they do not imply a cold driver/disk cache.

| Case | CPU | Stock Off | Stock Host | Probe disabled | Probe enabled | Off / CPU |
|---|---:|---:|---:|---:|---:|---:|
| primary | 3.745 | 14.616 | 14.392 | 14.472 | 14.073 | 3.90x |
| scale8m | 23.295 | 106.223 | 105.992 | 106.073 | 105.593 | 4.56x |
| batch64k | 3.516 | 18.874 | 19.144 | 18.810 | 18.246 | 5.37x |
| no-null | 2.295 | 9.071 | 9.046 | 9.044 | 8.780 | 3.95x |

| Case | Off process-p50 range | Median process warm p95 | Median first query |
|---|---:|---:|---:|
| primary | 14.200–14.754 | 16.309 | 131.701 |
| scale8m | 105.279–109.642 | 111.923 | 224.960 |
| batch64k | 18.143–19.002 | 20.594 | 129.287 |
| no-null | 8.921–9.886 | 10.341 | 122.070 |

The p95 is an observed nearest-rank statistic from 30 warm queries per process,
not a tail-latency confidence bound. All first queries/outliers are retained,
including the primary CPU first-query range of 4.986–16.681 ms.

Below are **paired process-p50 percentage changes**: median [minimum, maximum].
They are computed per repeat before summarizing, not from ratios of table medians.

| Case | Stock Host / Off | Disabled probe / stock Host | Enabled / disabled probe |
|---|---:|---:|---:|
| primary | -0.3% [-3.5%, +1.1%] | +0.4% [-1.9%, +3.5%] | -2.8% [-4.3%, -1.8%] |
| scale8m | -0.2% [-2.4%, +2.7%] | -0.7% [-2.8%, +1.1%] | -0.7% [-3.0%, +1.3%] |
| batch64k | +5.4% [-0.3%, +9.3%] | -0.6% [-10.1%, +0.4%] | -2.8% [-4.7%, +0.1%] |
| no-null | -1.0% [-2.8%, +7.4%] | +0.3% [-7.2%, +0.8%] | -3.7% [-6.6%, -0.1%] |

A faster enabled probe is **not an optimization or zero-overhead result**. Added
host work can change asynchronous scheduling/cache state, alongside ordinary
variation. Batch64k Host also exceeds the predeclared 5% goal in its paired
median. Diagnostic durations are observations in that mode, not exact production
costs. Use stock Off for future end-to-end comparisons; do not pool modes, remove
unfavorable samples, or infer a fixed profiler overhead from these medians.

## What the runtime boundaries reveal

Each timing below is the median of five process-level warm p50s, computed from
**per-query interval totals**, in ms. This is a different population than the
previous report's last-warm observations. Scopes overlap/nest and their medians
must not be added or subtracted to manufacture a query-time decomposition.

| Enabled-probe boundary | primary | scale8m | batch64k | no-null |
|---|---:|---:|---:|---:|
| First explicit client Vec clone | 0.972 | 8.689 | 0.578 | 0.799 |
| Second Vec clone + aligned Bytes construction | 2.193 | 18.436 | 1.482 | 2.098 |
| Actual new shared MTLBuffer allocation, warm p50 | 0.000 | 0.000 | 0.000 | 0.000 |
| Pool reservation/binding, all initialized buffers | 0.092 | 0.692 | 0.329 | 0.087 |
| Input-write flush/commit | 0.087 | 0.662 | 0.261 | 0.081 |
| Input-write event wait | 0.197 | 2.053 | 0.761 | 0.139 |
| Copy into shared Metal storage | 0.622 | 4.969 | 0.467 | 0.592 |
| Server launch body | 0.166 | 1.209 | 0.501 | 0.150 |
| Cached kernel load within launch | 0.025 | 0.180 | 0.068 | 0.022 |
| Client checked-sync dispatch | 1.505 | 13.058 | 2.876 | 1.319 |
| Queue interval within checked-sync dispatch | 1.411 | 11.157 | 2.402 | 1.284 |
| Await returned checked-sync future | 2.555 | 20.453 | 4.658 | 2.009 |
| Server read body, including its wait | 0.248 | 2.183 | 0.919 | 0.209 |

The two distinct client scopes combined **within each query before quantiles**
are 3.159 / 27.331 / 2.063 / 2.900 ms; these are not sums of their separate
medians.

The corresponding **stock Host** NULL-expansion observations are 2.733 / 21.974 /
2.748 / 0.000 ms. Existing stock Host `runtime_upload` is 3.419 / 27.695 / 2.261 /
2.712 ms; checked completion is 4.263 / 33.752 / 7.861 / 3.659 ms. These contain
mixed runtime work, not pure bus transfer or shader time.

Three distinctions change the next optimization priority:

1. **The client input path performs redundant payload copying.** `create_from_slice`
   calls `slice.to_vec`; its helper calls `data.to_vec` again. That second scope
   also calls `Bytes::from_bytes_vec`. Pinned source inspection shows that the
   Vec's reported alignment is 1, while the constructor enforces u128 alignment
   (16 on this target) through a fresh allocation/copy. Thus there are three
   source-level client payload copies before the CPU copy into shared Metal
   storage. The second timed scope includes two of those copies plus allocation;
   its individual inner copy times were not independently measured. These are
   source-derived logical operations, not a physical memory-traffic measurement
   or proof about compiler/memory-controller behavior.
2. **Fresh native GPU allocation is not the warm hotspot here.** The warm p50 is
   zero actual new MTLBuffer allocations in all cases. Scale8m has occasional
   0–3 allocations per warm query, with a maximum observed total of 0.035 ms;
   the other warm cases have none. Pool reservation/binding still runs and is
   counted separately. This does not characterize cold allocation or all workloads.
3. **Every input write flushes and waits, but that wait is smaller than copying.**
   The pinned Metal server writes through a CPU pointer into shared MTLBuffer
   storage after the barrier. For primary, its write-wait total is about 0.197 ms,
   compared with 0.972 and 2.193 ms in the two client scopes. Existing waits protect
   shared-storage access and failure semantics; this profile is not permission
   to remove them. No PCIe bandwidth conclusion follows from an API called upload.

## Why completion looked expensive

`client_sync_dispatch` can wait while earlier queued server tasks run, before
the server returns a future for the committed stream event. The future then
performs its existing event wait. These are separately recorded without adding
a sync or read API. Server copy/launch activity can occur while the caller waits.

Using intersections of intervals from the **same query and monotonic clock**:

| Overlap with client sync queue, ms | primary | scale8m | batch64k | no-null |
|---|---:|---:|---:|---:|
| Input-write event waits | 0.183 | 1.937 | 0.663 | 0.118 |
| Copy into shared Metal storage | 0.622 | 4.969 | 0.467 | 0.592 |
| Server launch body | 0.166 | 1.209 | 0.501 | 0.150 |
| Pool reservation/binding | 0.077 | 0.591 | 0.291 | 0.078 |

Per-query overlap/queue ratios, summarized with the same process hierarchy, put
write-event waits at 12.9% / 17.6% / 27.6% / 9.1% of sync-queue union time.
They do not explain all queue time. Queue intervals include host batching,
channel dispatch, server work, wakeup and bookkeeping; they are not a standalone
scheduler-latency counter. The sum of the 16 primary input-create queue intervals
is 8.303 ms and includes overlapping queued tasks, so it is not 8.303 ms of
additional query cost.

The awaited sync future remains mixed: unfinished GPU work, scheduling/driver
behavior and host event waiting. This study adds no GPU/per-kernel timestamps,
so its 2.555 ms primary await duration cannot be labeled pure GPU execution or
avoidable CPU overhead. Do not subtract earlier Device-mode spans from it.

## Exact work and scaling controls

Input/request/read/launch counters agree across all four Metal variants in every
sample. Lower-level sync/flush/event-wait counts below refer to enabled-probe
samples only. Expanded validity bytes agree in all Host modes; Off correctly
leaves profiling fields blank. All samples independently verify values/schema/NULLs/placement,
logical caps, and reservation drain after output release. An extra completed
empty request is present in each case; it performs no upload, launch or sync.

| Work per query | primary | scale8m | batch64k | no-null |
|---|---:|---:|---:|---:|
| Nonempty requests / checked syncs | 4 | 32 | 16 | 4 |
| Input upload calls | 16 | 128 | 64 | 16 |
| Input API payload, MiB | 16 | 128 | 16 | 16 |
| Expanded NULL validity, MiB | 8 | 64 | 8 | 0 |
| Kernel launches | 44 | 352 | 176 | 44 |
| Read API calls | 12 | 96 | 48 | 12 |
| Read payload, bytes | 144 | 1,152 | 576 | 144 |
| Work-bearing / signal-only flushes | 4 / 28 | 32 / 224 | 16 / 112 | 4 / 28 |
| Existing Metal event waits | 32 | 256 | 128 | 32 |

Each of the first-clone, second-clone/Bytes and Metal-write-copy scopes reconciles
its call count and payload bytes with actual uploads. Because the second scope
contains another source-level copy, those three payload counters are not a count
of every physical memcpy. The input-path source operations imply 48 / 384 / 48 /
48 MiB of client copied payload, plus 16 / 128 / 16 / 16 MiB into Metal storage;
encoding, NULL expansion, allocator behavior and cache traffic are outside that
narrow accounting.

Batch64k has the same 16 MiB input payload as primary but four times the requests,
launches, reads and input barriers. Its larger stock Off latency supports avoiding
small requests for this fixture, but does not isolate one cause or establish a
universal batch policy. No-NULL input still uploads 16 MiB, so avoiding NULL
expansion alone does not remove the runtime copy path.

## Next changes and how to evaluate them

1. Test an **owned-input path** that hands already-created payload ownership to
   the runtime instead of cloning through `create_from_slice`. First preserve the
   existing ABI, alignment, checked completion, error order and logical budgets.
   An owned `Bytes::from_bytes_vec` may still copy for alignment; do not call it
   zero-copy. Direct aligned encoding would be a further explicitly measured step.
2. Independently test Arrow validity expansion with sliced/offset/all-NULL/empty
   inputs and unchanged dense-U32 semantics. This is a concrete host loop with
   measured cost, without requiring a packed-device-validity ABI change.
3. Revisit event batching/synchronization or kernels only with a bounded hypothesis
   after those changes. Future event-wait attribution may need verified native
   timestamps, but another broad profiling framework is not a prerequisite to
   the first two experiments. Counts alone do not justify removing a correctness
   barrier or moving the tiny host scalar merge onto the GPU.

For each candidate, compare uninstrumented baseline/candidate release binaries
with matched fixtures and rotating order, at least the same five process repeats
and 30 warm queries. Retain first samples, process p50/p95 and paired variation;
check exact work, bytes, results and resource contracts again. Run the probe
separately to validate the mechanism, report its perturbation, and avoid claiming
a win from historical different-day medians or from faster profiling modes.
These observations do not promise that one change will close the CPU gap.

## Reproduction and validation

Use the [protocol commands](../../../scripts/runtime_attribution/README.md), then
run `summarize.py --out STUDY_DIR` to regenerate the table JSON. The raw evidence
bundle contains every command/environment/exit status, process CSV, full plan,
per-query trace, source/lock/build identity, patches, and collection log. Its
SHA256SUMS manifest covers all bundled files. Extract and use
`study.py --out EXTRACTED_DIR --analyze-only` to rerun strict validation without
requiring the original binaries to remain at their old paths. Relocated reanalysis
reproduced all 622 archived file hashes, including the generated tables. Public
CSV mirrors normalize line endings; parsed cells match the archived originals.

The exact two binaries are also retained locally under the ignored
`target/performance-baselines/sql-runtime-2026-11-29/`; `binaries.json` contains
paths and verified hashes. They are deliberately excluded from the Git evidence
bundle. Rebuilds can use the fixed source/lock/patch identity; do not assume a
binary rebuilt at another path has the same byte hash.

Validation includes both all-feature release builds, real CPU/native Metal smoke
(10 processes / 30 samples, including empty input), the 100-process formal study,
31 Python tests (18 attribution/table tests and 13 acceptance-runner tests),
the dedicated Rust collector test for
unwind/cross-thread/overflow/sample separation, and formatting/diff checks.
No production Rust source changed, so earlier SQL semantic suites remain the
baseline rather than being relabeled as newly rerun tests. The diagnostic path build emits the pinned
Metal unused-import warning; it remains nonfatal.
Luna handled bounded evidence tooling and tests; actual token usage is unavailable.

See [table JSON](sql-runtime-attribution-2026-11-29/tables.json),
[process summaries](sql-runtime-attribution-2026-11-29/summary.csv),
[all samples](sql-runtime-attribution-2026-11-29/samples.csv),
[per-query trace summaries](sql-runtime-attribution-2026-11-29/trace-summary.csv),
and [raw evidence bundle](sql-runtime-attribution-2026-11-29/evidence.tar.gz).
