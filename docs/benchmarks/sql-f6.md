# F6 original evaluation: bulk bitmap encoding and bounded completion

> These three cohorts describe frozen source `6c1e674`. See the [final diagnostic integration confirmation](sql-f6-integration.md) for the latest integrated source: 1M is approximately CPU parity and 8M is slower; stable CPU acceptance remains unmet. Original observations below are preserved and not pooled.

F6 delivers separately validated bitmap construction and an explicit two-request completion window. Final same-binary paired warm p50 improves **7.0% / 8.0% at 1M / 8M**. Candidate median latency is **3.554 / 22.680 ms**, versus matched DataFusion CPU **3.708 / 23.278 ms** (ratio **0.96x / 0.97x**). These modest median advantages **do not pass P1's stable CPU-win gate**: neither primary achieves >=10% improvement in every repeat, and 8M has two slower-than-CPU repeats and overlapping ranges. All counterexamples remain.

Defaults stay **Pairwise / Dense / Separate / PerBatch**, with Scalar aggregate readback. The measured combination explicitly selects **MultiRow / Compact / Batched input and aggregate readback / Windowed completion**. Scope stays bounded nullable-I32 filter/global aggregation. Filter/project retains its old scheduling; checked or selected aggregate paths keep ordered materialization. F32 payload reductions and SQL support boundaries are unchanged. No automatic placement, native bridge or dependency-version upgrade.

## Frozen versions and measurement

Three immutable executables separate the changes:

| Build | Frozen revision | SHA-256 | Source / integration-test files |
|---|---|---|---:|
| F5 timeline baseline | `aa21ffb939e18bb5231511f23f0623399c9586dd` (merged tree `9a22b34`) | `d3ea44dac5a01da489a6bf0f623c8c28a37ab96f7bd9658f460ae37d57bd7b3c` | 79 / 39 |
| Bitmap only | `f3b26b24463bfae504ba75c38736a9f3c8c8e547` | `630eb36fc7f3ee19a7b6fcbeecf8bb37cbdee4814955669d749708da8570b909` | 79 / 39 |
| Final window | `6c1e674a18af62029d76f1c64abdc1ac59a4b5fd` (product `5518577`) | `e29641d22ff208bf02b9ea154b449c589fe4687dc8511eb6d77ef98399e953c8` | 82 / 40 |

All hashes verify after sampling and archive relocation. The runner's current source metadata is distinct from each executable's archived build identity; bitmap-study binaries deliberately predate the completion CLI. Their absent field/flag is accepted only in those frozen roles. Final candidate and both final same-binary modes are explicit and strict.

See the [predeclared studies](../f6-performance-experiment.md), [bitmap contract](../bulk-bitmap-contract.md), [window contract](../aggregate-window-contract.md), `benchmarks/sql-f6.json`, [P1 milestone](../metal-performance-milestone.md) and [preserved F5 evidence](sql-integer-multirow-timeline.md). Studies run in declared order: F5→bitmap, bitmap→Windowed, identical final binary PerBatch→Windowed. **Do not add or multiply cross-study gains or pool samples.** A direct F5→final overall percentage is not measured in one matched cohort here.

Apple M1 (8-core GPU), 16 GB, macOS 15.5; CubeCL `5037c063`, Arrow 59.2.0, DataFusion 55.2.0, Rust/Cargo 1.99, locked offline all-feature release. Minimum Rust 1.95 was not retested. Exact environment and UTC records are archived. CPU is the matched one-partition DataFusion plan, not proof against every optimized or multithreaded CPU implementation.

Same five fixtures, 50% threshold, NULL 20% except no-NULL, original source chunks/partitions and session batch sizes; no internal coalescing or changed row counts. Metal uses the explicit configuration above and original **256 MiB host / 64 MiB device logical caps**. Five fresh-process repeats, first + 30 warm, separate CPU/Metal Off/Host observations and existing rotated/reversed ordering. Caches/clocks/temperature/desktop activity are uncontrolled. Builds/tests finished before sequential timing runs; process and thermal records are retained. No unfavorable timing sample is excluded or rerun.

Each formal study has **125 processes / 3,875 samples**; each smoke **25 / 75**. Total **375 formal processes / 11,625 samples**, **75 smoke processes / 225 samples**, plus ten CLI checks all pass exact result/schema/NULL, mode, work/bytes/resource/cap and drain validation. All **300 formal + 60 smoke Metal process plans** prove capture limit zero and host timeline disabled. Tracing-on tests establish correctness separately.

Timings include SQL/session/plan preparation, checked execution/merge and Arrow output; exclude fixture/oracle construction, device initialization, validation and output destruction. First is a fresh-process query, not evidence of a cold driver/cache. Use Off for decisions. Tables show milliseconds: median of five per-process nearest-rank warm p50s. Percentages are medians of five paired changes, not ratios of cohort medians.

## F5 → bitmap encoding only

| Case | CPU | Parent Off | Candidate Off | Paired p50 | Paired range | Candidate / CPU |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.704 | 4.236 | 3.966 | -8.2% | -9.1%…-0.2% | 1.071x |
| 8M / 256K | 23.186 | 28.387 | 25.142 | -11.4% | -12.8%…-9.2% | 1.084x |
| 1M / 64K | 3.532 | 9.538 | 9.558 | -1.7% | -13.9%…+3.4% | 2.706x |
| 1M / 256K, no NULL | 2.313 | 3.606 | 3.515 | -3.6% | -13.9%…+2.0% | 1.519x |
| 64K projection | 0.614 | 1.573 | 1.524 | -4.1% | -8.2%…+15.9% | 2.482x |

| Case | Parent p50 range | Candidate p50 range | Median p95 old / new | Paired p95 median (range) | Median first old / new | Paired first median (range) |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 4.198–4.483 | 3.848–4.191 | 5.064 / 5.993 | -3.5% (-37.7%…+23.7%) | 116.415 / 117.444 | +0.5% (-1.6%…+19.1%) |
| 8M / 256K | 27.768–28.843 | 25.021–25.468 | 29.671 / 25.998 | -12.0% (-14.0%…-8.3%) | 140.256 / 138.225 | -0.4% (-4.7%…+0.9%) |
| 1M / 64K | 9.495–11.177 | 8.709–9.819 | 10.492 / 10.366 | -2.4% (-11.8%…+6.2%) | 120.890 / 120.967 | +0.1% (-0.4%…+7.7%) |
| 1M / 256K, no NULL | 3.467–4.111 | 3.461–3.541 | 4.116 / 3.858 | -8.6% (-28.0%…+4.5%) | 111.867 / 111.337 | +0.6% (-17.1%…+1.7%) |
| 64K projection | 1.554–1.716 | 1.508–1.818 | 1.991 / 2.094 | +5.2% (-15.5%…+22.6%) | 92.350 / 92.311 | +1.9% (-4.9%…+8.2%) |

Positive Off paired regressions out of 25: p50 **3**, p95 **9**, first **13**. Every raw process and Host observation is retained.

## Bitmap → two-request completion

| Case | CPU | Parent Off | Candidate Off | Paired p50 | Paired range | Candidate / CPU |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.817 | 3.894 | 3.654 | -6.1% | -7.2%…+3.9% | 0.957x |
| 8M / 256K | 23.259 | 24.648 | 22.819 | -7.6% | -12.8%…-5.1% | 0.981x |
| 1M / 64K | 3.503 | 9.523 | 7.660 | -19.4% | -20.0%…-17.8% | 2.187x |
| 1M / 256K, no NULL | 2.240 | 3.519 | 3.305 | -5.8% | -7.2%…+7.8% | 1.475x |
| 64K projection | 0.551 | 1.500 | 1.502 | +0.1% | -7.3%…+0.9% | 2.727x |

| Case | Parent p50 range | Candidate p50 range | Median p95 old / new | Paired p95 median (range) | Median first old / new | Paired first median (range) |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.751–4.041 | 3.548–4.129 | 4.665 / 4.632 | +4.3% (-0.7%…+9.2%) | 117.790 / 120.634 | +2.4% (-2.6%…+14.9%) |
| 8M / 256K | 23.994–26.790 | 22.710–23.773 | 26.892 / 25.430 | -4.8% (-11.8%…-2.8%) | 136.802 / 140.567 | +0.2% (-2.8%…+4.9%) |
| 1M / 64K | 9.399–9.558 | 7.571–7.857 | 10.086 / 8.294 | -17.8% (-21.4%…-12.7%) | 120.196 / 120.747 | +0.4% (-6.2%…+4.8%) |
| 1M / 256K, no NULL | 3.472–3.558 | 3.267–3.767 | 3.903 / 3.981 | +4.6% (-7.2%…+52.5%) | 110.364 / 109.505 | -0.8% (-10.3%…+0.0%) |
| 64K projection | 1.492–1.617 | 1.483–1.505 | 1.798 / 1.687 | -8.0% (-21.8%…+5.8%) | 89.287 / 88.270 | +0.0% (-9.6%…+6.2%) |

Positive Off paired regressions out of 25: p50 **5**, p95 **7**, first **15**. Every raw process and Host observation is retained.

## Same final executable: PerBatch → Windowed

| Case | CPU | Parent Off | Candidate Off | Paired p50 | Paired range | Candidate / CPU |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.708 | 3.819 | 3.554 | -7.0% | -8.0%…-3.5% | 0.958x |
| 8M / 256K | 23.278 | 24.404 | 22.680 | -8.0% | -18.6%…+11.1% | 0.974x |
| 1M / 64K | 3.584 | 10.572 | 7.678 | -20.3% | -27.5%…-18.5% | 2.142x |
| 1M / 256K, no NULL | 2.444 | 3.701 | 3.637 | -1.7% | -15.6%…+0.5% | 1.488x |
| 64K projection | 0.551 | 1.503 | 1.502 | -0.5% | -1.2%…+8.9% | 2.727x |

| Case | Parent p50 range | Candidate p50 range | Median p95 old / new | Paired p95 median (range) | Median first old / new | Paired first median (range) |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.757–3.875 | 3.489–3.626 | 4.799 / 4.215 | -7.4% (-84.1%…+2.8%) | 116.946 / 116.620 | -0.3% (-5.2%…+2.7%) |
| 8M / 256K | 24.093–27.622 | 22.454–26.798 | 29.306 / 23.835 | -6.5% (-26.7%…-3.3%) | 140.876 / 134.328 | -4.4% (-22.4%…-0.8%) |
| 1M / 64K | 9.419–10.964 | 7.636–8.736 | 12.835 / 9.060 | -30.3% (-74.5%…-5.1%) | 121.056 / 121.156 | -0.1% (-1.6%…+2.1%) |
| 1M / 256K, no NULL | 3.488–3.877 | 3.229–3.851 | 4.443 / 4.440 | -6.1% (-14.4%…+7.7%) | 112.063 / 113.470 | -1.5% (-1.9%…+1.8%) |
| 64K projection | 1.383–1.530 | 1.466–1.512 | 1.724 / 1.791 | +0.5% (-3.4%…+17.8%) | 90.026 / 88.572 | -1.2% (-5.5%…-0.4%) |

Positive Off paired regressions out of 25: p50 **3**, p95 **6**, first **5**. Every raw process and Host observation is retained.

## CPU gate and limits of the result

The gate is candidate **Off** <=90% of matched CPU in **every** paired process repeat, plus max(candidate) < min(CPU), for **both** primary fixtures. Neither completion study passes the combined gate.

| Study / case | Candidate faster than paired CPU | >=10% faster every repeat | Faster disjoint p50 ranges | CPU range | Candidate range |
|---|---:|---|---|---:|---:|
| completion / 1M / 256K | 3/5 | False | False | 3.658–3.861 | 3.548–4.129 |
| completion / 8M / 256K | 3/5 | False | False | 22.997–23.291 | 22.710–23.773 |
| same-binary / 1M / 256K | 5/5 | False | True | 3.652–3.755 | 3.489–3.626 |
| same-binary / 8M / 256K | 3/5 | False | False | 22.889–23.466 | 22.454–26.798 |

Same-binary 1M is faster than CPU in all five repeats and its observed ranges are disjoint, but its improvement is smaller than the 10% guard. Same-binary 8M is faster in only three repeats: repeat 4 takes **26.798 ms versus CPU 23.278 ms**; repeat 5 **23.387 versus 23.300 ms**. The repeat-4 candidate is also **+11.1%** slower than its PerBatch parent. Completion-study 1M repeat 1 takes **4.129 versus CPU 3.695 ms**; its paired parent/candidate p50 regresses **+3.9%**. Those observations prevent a stable blanket CPU-win claim.

Other counterexamples matter: bitmap 64K-batch/no-NULL p50 ranges cross zero; bitmap projection paired p50 reaches **+15.9%** and its median p95 **+5.2%**. Completion no-NULL p50 reaches **+7.8%**, with median p95 **+4.6%** and a **+52.5%** individual p95 regression; primary median p95 **+4.3%**. Same-binary no-NULL has a slower p50 pair, projection reaches **+8.9%** p50, and first/p95 values vary. Host diagnostics also have large retained outliers: bitmap 8M repeat 4 p95 **+100.1%**, and bitmap 64K-batch repeat 1 first **+79.6%** / p95 **+77.8%**. All Host extrema and individual regressions are separately enumerated in the independent audit; no default, tail, cold-start or projection guarantee follows.

At same-binary CPU medians, 10%-faster targets are about **3.337 / 20.950 ms**. Current candidate medians need a further **6.1% / 7.6%** reduction to reach those median targets, with additional control of individual outliers. This is arithmetic target distance, not a prediction of passing the per-repeat gate.

## Physical mechanism and resource trade-offs

Bitmap encoding copies whole byte-aligned words into owned aligned Bytes on little-endian hosts; shifted full words use a checked U32 load and required fifth byte, with a fixed 1 KiB staging block. The benchmark intentionally starts at bit offset three. Independent value/validity offsets, exact native-U32 lengths, zero high tail bits and ownership are preserved, including minimal source buffers. No borrowed import or full-size intermediate bitmap is added. Bitmap-only work/allocation/upload/launch/read/peak counters match F5 exactly.

Windowed completion stages at most **two original requests**, admitting each full Arrow backing/host workspace before another child poll. A single blocking worker owns requests, pending results and the shared permit through completion/drain; it never holds that permit while polling the child. Original kernels and shapes remain. Five kernel/ABI/emitter generator files are byte-identical to F5. No GPU kernel speedup is attributed to this scheduling change.

Eligible error-free integer states synchronize every retained backing, then read row/count/low/high scalar planes together. Initialized neutral payloads may be read for zero counts; counts are validated before any value is published, and NULL identities remain exact. Checked/selection paths keep ordered materialization. Later input/admission/preparation errors cannot hide earlier checked errors. Cancellation stops new submissions; workers retain leases through drain, failed drain poisons the group, and only EOF produces SQL output. Device profiling retains documented PerBatch boundaries; the window performance evidence uses Off/Host only.

| Metric | 1M PerBatch → Windowed | 8M PerBatch → Windowed |
|---|---:|---:|
| Original nonempty batches | 4 → 4 | 32 → 32 |
| Launches | 8 → 8 | 64 → 64 |
| Input payload bytes | 8,650,752 → same | 69,206,016 → same |
| Allocation calls | 52 → 52 | 416 → 416 |
| Allocation bytes | 8,700,000 → same | 69,600,000 → same |
| Scalar read API calls | 12 → 2 | 96 → 16 |
| Scalar descriptors / bytes | 36 / 144 → same | 288 / 1,152 → same |
| Per-request device estimate | 2,175,000 → same | 2,175,000 → same |
| Logical device peak | 2,175,000 → 4,350,000 | 2,175,000 → 4,350,000 |
| Logical host peak | 67,387,160 → 126,118,680 | 127,942,424 → 186,673,944 |
| Peak requests | 1 → 2 | 1 → 2 |

The extra host peak is one complete conservative workspace `11264 + 224 * batch_rows`; shared source backing is charged once while both workspaces remain live. All actual peaks fit original caps, with no hidden increase. These logical counters exclude upstream/driver caches and do not prove physical memory peak or concurrent shader execution. Tighter user limits can reject explicit Windowed operation. For arbitrary all-zero states, unconditional neutral-payload reads can exceed the old conditional payload byte count; fixtures above retain identical bytes. Projection physical work remains exactly unchanged.

## What remains expensive

Host medians below are observations of per-process warm p50 scopes, not pure GPU time or independently recoverable costs. Do not subtract them from Off query medians or sum nested scopes.

| Host scope | Bitmap baseline → bitmap candidate, 1M | 8M |
|---|---:|---:|
| Bitmap encoding | 0.609 / 0.235 | 4.880 / 1.872 |
| Value encoding | 0.276 / 0.284 | 2.212 / 2.164 |
| Checked completion | 1.618 / 1.621 | 13.812 / 13.802 |
| Readback API | 0.510 / 0.510 | 4.098 / 4.104 |

| Host scope | Same-binary PerBatch → Windowed, 1M | 8M |
|---|---:|---:|
| Bitmap encoding | 0.234 / 0.245 | 1.881 / 2.117 |
| Value encoding | 0.297 / 0.418 | 2.409 / 3.413 |
| Checked completion | 1.608 / 1.649 | 14.744 / 13.430 |
| Readback API | 0.512 / 0.094 | 4.001 / 0.725 |

The bitmap layer reduces its measured encoding scope substantially, but full-query gains are 8.2%/11.4%. Window read API time falls strongly, yet Windowed value-encoding scopes rise (8M **2.409→3.413 ms**). Its combined value/bitmap/upload scope is **5.589 ms**, and checked completion remains **13.430 ms**. A cause for the larger encoding scopes is not isolated; memory/cache/overlap explanations remain hypotheses. Actual complete-query gains are smaller than read-call reductions. Checked completion mixes queued work, runtime behavior and waits; it cannot all be labelled removable driver overhead.

Next work should obtain **current Windowed runtime/queue/wait attribution**, and separately isolate the remaining bitmap/value construction costs. The old per-batch Device profile is not a measurement of Windowed GPU time. A larger staging window would need a new proof of workspace, state lifetime, backpressure and original caps; do not silently raise limits or infer a saving from scope medians. F6's bounded implementation is complete; **P1/F7 stable CPU acceptance remains unmet**.

## Reproduce the explicit mode

```sh
cargo run --release --all-features --locked --example sql_acceptance -- \
  metal sql aggregate 1048576 50 20 1 1 30 262144 batched \
  --input-upload batched --input-validity compact \
  --aggregate-reduction multirow --aggregate-completion windowed \
  --profiling off --shared-host-bytes 268435456 --shared-device-bytes 67108864
```

Use 8388608 rows for the scale case. The archived runner executes the complete
matched matrix and checks all invariants; this single command is a reproduction
example, not a replacement for the five-repeat CPU comparison.

## Validation and reproducibility

Bitmap-only source passed **242 all-feature release tests / 40 suites**, zero failures/ignored. The final combined implementation passed **257 release tests / 41 suites**, zero failures/ignored; **50 new and legacy Python tests**, strict all-target Clippy/rustdoc, SQL-only all-target, isolated clean no-runtime all-target, fmt/diff and locked release build pass. Test totals overlap and are not added.

Independent tests cover arbitrary offsets/long minimal buffers/tails/ownership, CPU/native Metal modes and row oracles, NULL/empty/extreme I32→I64 states, original partitions and exact work/read counts, simultaneous caps, retained high-word faults/count validation, checked batch-error priority, deferred child errors with gate-free polling, queued cancellation, worker panic/drain, poison recheck and resource reuse. Window capture/trace off/on returns identical values/device counters with bounded records, clean seals and drain. Enabled diagnostics have no performance-overhead claim.

The [public evidence](sql-f6-2026-12-06/) contains all three [bitmap](sql-f6-2026-12-06/bitmap/tables.json), [completion](sql-f6-2026-12-06/completion/tables.json), [same-binary](sql-f6-2026-12-06/same-binary/tables.json) tables, all samples/process summaries, analysis, three build identities, disabled-diagnostic proof and SHA256SUMS. The archive preserves commands, raw output/plans/exits, sanitized environment, smoke/CLI records, frozen companion scripts, all three source snapshots, validation logs and thermal/process records. The [independent raw-sample audit](sql-f6-2026-12-06/independent-audit.json) passes 429,318 integrity/statistic checks with zero failures, including every process table, formal analysis, modes, physical counts and CPU-gate result. Successful checks are compacted into counts; original raw observations remain complete.

Relocating the archive exactly regenerates all six formal/smoke tables and the analysis; all 79/39 F5, 79/39 bitmap and 82/40 window source/test hashes and all post-sampling executable hashes verify. The independent audit recomputes nearest-rank statistics and CPU gates and enumerates every unfavorable pair.

Archive SHA-256: `55e75a34258baefebdd8fa6b2ea4045faa581126abe5cabc818d2d620bbc0d53`.
