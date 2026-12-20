# 2026-12-06 correlated runtime / Metal observation

Open [viewer.html](viewer.html) directly for an offline interactive flamechart.
The default actual warm query is `r2-capture-metal-on-10`. Select **运行时明细**
for client/server queues, copies, dispatch encoding and waits; select **GPU 命令缓冲区**
for actual command buffers and their dispatch identities. The GPU axis is separate
and explicitly uncalibrated to host time. Hover/focus and **定位应用区间** connect
runtime work to the application request/function. Zoom, fit, fold and original
thread view remain available. No server, CDN or network access is needed.

![Raw-data static preview](preview.png)

This compact page retains the chosen process's first query and selected warm query.
[raw-evidence.tar.gz](raw-evidence.tar.gz) retains **all** first/warm samples,
original app JSON and runtime JSONL, normalized per-process timelines, exact
commands, status/logs, patches, identities and summaries. `SHA256SUMS.json` records
archive inputs and delivered artifact hashes. No favorable-sample filtering occurred.

## Workload and identity

- Cuberel committed baseline `1b50bb1` (merged F6 performance evaluation); CubeCL
  `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`, archived read only and patched in
  isolated copies under this worktree's `target/correlated-current`.
- Same release binary for dormant/capture. Original Cuberel Cargo.lock unchanged;
  all registry versions/checksums preserved, 21 Git dependency packages converted
  to the isolated pinned paths. Full hashes and generated patches are in receipts.
- Apple M1, macOS 15.5 (24F74), arm64; native Metal; 1,048,576 rows, 262,144-row batches, one partition, 50% predicate
  threshold, requested 20% NULL fixture, integer SUM/COUNT/MIN/MAX, Compact validity,
  Batched upload/readback. Independent typed host oracle and resource drain checked
  for every query. Empty source batch preserved.
- SQL: `SELECT sum(y) AS total,count(*) AS n,count(y) AS valid,min(y) AS lo,max(y) AS hi FROM t WHERE x < CAST(50 AS INT)`.
- Three alternating fresh-process pairs, each first + 10 warm queries:
  **66 total queries**, 33 capture and 33 dormant. Application trace is on in both;
  only the deeper runtime journal changes. No concurrent task builds/tests ran
  during this study; a pre-run process check found no cargo/rustc/benchmark process.
  This is not an OS-wide GPU utilization guarantee or a statistically powered study.

## Actual selected query

The default is the actual warm query equal to the nearest-rank median of the three
capture-process warm p50s, not a synthetic query assembled from phase medians.
Full query wall is **5.758875 ms**, with 1,036 runtime events, four work command
buffers (11 dispatches each) and 16 signal buffers. All 44 actual launches are
accounted for exactly once. Upload copy bytes **8,650,752** and read copy bytes
**144** equal the executor's accounting. There are four nonempty requests plus
an empty-batch request with no runtime/GPU work.

| Observed interval | Time in this same query | Meaning |
| --- | ---: | --- |
| Application pipeline submission | 0.3705 ms | Inclusive host API interval; the server may continue after it returns. |
| Server launch tasks | 0.3903 ms | Union of actual host server launch intervals, including kernel loading/encoding. |
| Application completion synchronization | 2.8067 ms | Inclusive host elapsed time, not GPU busy time. |
| Sync task queue | 0.8110 ms | Union of actual enqueue→server-start intervals. Overlaps 0.1967 ms of upload copy and 0.3572 ms of Metal launch work. These overlaps are not additive causes. |
| Sync future await | 1.9420 ms | Inclusive future wait; distinct from synchronous client dispatch/return. |
| Application read API | 0.3878 ms | Includes queue/dispatch/wait/pack work within its boundaries. |
| Actual read CPU copy | 0.0107 ms | Union of 36 `read_pitched` copy spans, 144 bytes total. |
| Work-buffer GPU intervals | 1.1194 ms | Union in **native clock only**, command-buffer wall, not per-dispatch shader busy time. |

Nested/overlapping rows cannot be added. Queue overlap establishes chronology,
not an exclusive cost or a recoverable speedup. The API coverage report leaves
unobserved portions explicit. The existing first-query record also contains actual
MSL lowering and driver library/pipeline builds; warm records show actual loaded
kernel cache hits. Kernel text is bounded to 1,024 characters and may be truncated;
event IDs and dispatch links remain exact.

## Perturbation check

| Pair | Dormant warm p50 | Capture warm p50 | Change |
| --- | ---: | ---: | ---: |
| 1 | 5.294125 ms | 5.656125 ms | +6.84% |
| 2 | 5.598750 ms | 5.758875 ms | +2.86% |
| 3 | 5.822792 ms | 5.761500 ms | −1.05% |

Median paired change: **+2.86%**, with material variation between pairs. This measures
added capture against dormant hooks in the same diagnostic binary, with app tracing
on in both; it does **not** establish overhead versus an uninstrumented stock build.
Negative change in one pair is noise, not an optimization claim. All first samples,
all warm samples and work counters remain available. Callback drain after the
selected query was 250 ns, outside query wall timing; all native callbacks were
already complete. Serialization and independent result validation are also outside
query wall timing.

## Verification and known limits

- Copied release example build with CPU + native Metal succeeded. Only the pinned
  runtime's existing unused `KernelId` import warning remained.
- Standalone collector: 7 tests passed (same-clock nesting, cross-thread causal
  handoff, stale IDs/generations, error unwind, truncation, missing/duplicate native
  callbacks). Import/study: 5 tests passed, including exact integer native-clock
  normalization, bad lineage/counts/endpoints, overlap union and actual-sample
  selection/reanalysis without the original binary.
- Native Metal full study, 4,096-row smoke, and zero-row capture passed typed oracle,
  drain and strict correlation import. Actual CubeCL CPU 16-row dormant/capture
  smoke (first + one warm each) passed; this tiny cohort is functional validation,
  not a CPU performance result.
- Viewer schema and jsdom interaction tests cover application/runtime/GPU layer
  switching, actual geometry, sparse native commands, dispatch identity display,
  source jump, separate clock labels, folding, keyboard controls and text safety.
  Real selected/whole-process inputs are also checked in the in-memory DOM.
- Browser `file://` preview was denied by the app's browser policy. It was not
  bypassed with a local server or alternate browser automation. The static image
  was visually inspected; real browser layout remains unverified.
- Probe remains exclusive/sequential. Actual concurrent/multi-partition native
  capture, OS on-CPU/scheduler attribution, host/native clock calibration and
  per-kernel GPU timing are not established. See [semantics and bounds](../../../design/correlated-observation.md).

Preserved development failures include an initial patch-anchor mismatch, a missing
std-prelude import in the isolated no_std crate, an obsolete collector string
expectation, and an oversized combined-page rejection and a newly stricter active-count fixture rejection. These were fixed; the final
benchmark processes all succeeded. The oversized page was reanalyzed from the
original raw records, without rerunning or dropping samples. Earlier-baseline
smoke records are retained separately and excluded from final measurements.

## Regenerate or inspect all samples

```sh
python3 -B scripts/query_flamechart.py \
  docs/experiments/benchmarks/2026-12-06-correlated-observation/selected.timeline.json \
  --out /tmp/cuberel-correlated-viewer.html
mkdir -p target/correlated-evidence
# Archive paths are relative; extraction contains no executable or absolute paths.
tar -xzf docs/experiments/benchmarks/2026-12-06-correlated-observation/raw-evidence.tar.gz \
  -C target/correlated-evidence
python3 -B scripts/correlated_observation/study.py \
  --out target/correlated-evidence/metal-study --analyze-only
# Render each rN-capture.timeline.json to select any of its first/warm queries.
```

Use a fresh `/tmp` output name. Reproduction of actual measurement and diagnostic
builds is documented in [the guide](../../../design/correlated-observation.md).
