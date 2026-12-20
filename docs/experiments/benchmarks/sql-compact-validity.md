# Compact input validity evaluation: 2026-12-05

P1-F4 implements opt-in packed bitmaps and omitted all-valid input planes.
Against immutable F3, paired warm p50 falls **26.7% / 30.5% at 1M / 8M**;
the same-binary Dense/Compact study confirms **29.1% / 28.3%** reductions.
Candidate takes **1.47x / 1.60x matched DataFusion CPU time** in the F3 study,
or **1.40x / 1.64x** in the same-binary study. The **P1 CPU-win gate remains
unmet**. Keep `InputValidityMode::Dense` and
`InputUploadMode::Separate` as defaults; Compact/Batched are explicit choices.
No automatic placement, SQL capability or first-query guarantee is introduced.

## Frozen source and protocol

ABI foundation `8f9c332` -> transport `c1cf603` -> experiment `1436d5a`.
See the [ABI](../../design/compact-validity-abi.md), [input transport](../../design/compact-validity-input.md),
[predeclared experiment](../compact-validity-contract.md),
[manifest](../../../benchmarks/sql-compact-validity.json) and
[P1 acceptance gate](../metal-performance-milestone.md).
Parent is merged F3 `f854efb`; its immutable executable is source `6ec483c`.
F3 SHA-256: `2399ca97f988054428fad121c34621fbe5b354cd132ae32f277baad32737ff42`.
Candidate SHA-256: `22920f85d74789c4ad02ca3b7a5fa402ed4c44cf42816a39ad52447a4cede79f`.
All 71 product/example/Cargo and 35 integration-test hashes match the frozen
candidate after sampling. Dependencies are unchanged: CubeCL `5037c063`,
Arrow 59.2.0, DataFusion 55.2.0. Locked offline all-feature release, Rust/Cargo
1.99, Apple M1 / 8-core GPU / 16 GB / macOS 15.5. Rust 1.95 minimum was not retested.

All three studies were declared before sampling: immutable F3 versus new Dense
(dormant control), F3 versus new Compact, and the identical new executable's
unflagged default Dense versus explicit Compact. Both Metal sides always use
Batched upload/readback. Five fresh-process repeats, first plus 30 warm samples,
CPU and Metal Off plus separate Host diagnostics, rotated/reversed order, five
fixtures, threshold 50%, NULL 20% except no-NULL, one nonempty source chunk and
partition, 256 MiB host / 64 MiB device caps. Fixture empty batches are retained.

The binary and smoke cohort were frozen on December 1 local time (December 2
UTC); formal sampling resumed on December 5. The stable archive directory retains the December 1 cohort name;
each environment file records its actual UTC timestamp. All builds/tests ended
before sampling; benchmark processes ran sequentially. Caches were not cleared.
`pmset` reports no thermal/performance warning; clocks, temperature and unrelated
desktop activity were not controlled. Wide process variation is retained.

**375 formal processes / 11,625 samples**, **75 smoke processes / 225 samples**,
and ten CLI success/rejection checks pass. Every formal/smoke study independently
revalidates commands, results/schema/NULL, placement, caps/drain and exact work.
No run or sample was removed, substituted or repeated to improve results.

## Complete-query timing

Times are milliseconds: median of five per-process nearest-rank warm p50s.
Percentages are medians of five paired changes, rather than ratios of table
medians. Off includes SQL/session/plan preparation, checked execution/merge and
Arrow output. Fixture/oracle generation, device initialization, validation and
output destruction are outside the timed query. Host is a separate diagnostic.

### Immutable F3 Dense versus new Compact

| Case | CPU | Dense Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.723 | 7.481 | 5.474 | -26.7% | -30.2%…-24.2% |
| 8M / 256K | 23.812 | 54.993 | 38.145 | -30.5% | -46.9%…-23.7% |
| 1M / 64K | 3.426 | 12.135 | 11.317 | -7.0% | -14.2%…+15.2% |
| 1M / 256K, no NULL | 2.349 | 6.342 | 4.706 | -18.5% | -29.4%…-17.6% |
| 64K / 64K projection | 0.586 | 1.889 | 1.679 | -8.7% | -24.1%…-5.8% |

| Case | Dense p50 range | Candidate p50 range | Dense / candidate median p95 | Dense / candidate median first | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 7.316–7.640 | 5.334–5.546 | 8.442 / 6.380 | 121.597 / 123.932 | -26.4%…-20.0% | -0.3%…+22.1% |
| 8M / 256K | 51.100–65.102 | 34.582–38.967 | 61.141 / 39.953 | 170.482 / 156.206 | -66.8%…-23.1% | -33.9%…+4.9% |
| 1M / 64K | 11.961–13.737 | 11.261–13.979 | 13.560 / 14.077 | 110.804 / 128.788 | -38.4%…+87.7% | -4.6%…+27.4% |
| 1M / 256K, no NULL | 5.776–6.399 | 4.479–5.252 | 7.709 / 6.156 | 111.464 / 135.427 | -85.9%…-11.3% | +3.5%…+43.6% |
| 64K / 64K projection | 1.630–2.175 | 1.500–1.733 | 3.090 / 2.884 | 85.843 / 94.521 | -41.8%…+1.0% | -17.1%…+24.6% |

Paired warm-p50 regressions: 1M / 64K (1/5 pairs). Every observation remains in the archive.

The two primary cases improve in every paired warm p50/p95 observation, with
separated Dense/Compact p50 ranges. This does not extend to all controls: 1M/64K
repeat 4 regresses **15.2% in p50 / 87.7% in p95**. First-query paired medians
regress **10.5% at 1M**, **11.7% at 64K batch**, **18.8% without NULLs**, and
**5.3% for projection**. No-NULL first is slower in all five pairs. The 8M first
median improves, but two pairs regress. Retain these limits on a warm-query claim.

### Same executable: default Dense versus Compact

| Case | CPU | Dense Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 4.028 | 7.664 | 5.634 | -29.1% | -44.2%…-21.0% |
| 8M / 256K | 23.230 | 52.995 | 38.004 | -28.3% | -36.7%…-26.6% |
| 1M / 64K | 3.651 | 13.299 | 12.358 | -7.1% | -12.2%…-4.8% |
| 1M / 256K, no NULL | 2.325 | 6.014 | 5.000 | -19.8% | -33.8%…-7.5% |
| 64K / 64K projection | 0.553 | 1.665 | 1.547 | -7.1% | -10.2%…-3.4% |

| Case | Dense p50 range | Candidate p50 range | Dense / candidate median p95 | Dense / candidate median first | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 7.566–12.178 | 5.434–6.800 | 9.569 / 7.405 | 126.715 / 125.016 | -80.8%…-18.0% | -44.9%…+7.4% |
| 8M / 256K | 51.984–59.856 | 37.752–39.140 | 68.337 / 40.021 | 169.820 / 144.975 | -67.8%…-26.7% | -55.3%…-9.5% |
| 1M / 64K | 12.981–15.793 | 11.955–13.875 | 14.239 / 13.715 | 118.344 / 126.631 | -74.4%…-3.2% | -24.9%…+15.6% |
| 1M / 256K, no NULL | 5.524–7.549 | 4.431–5.509 | 7.684 / 7.259 | 123.962 / 118.122 | -41.7%…+15.1% | -12.2%…+13.2% |
| 64K / 64K projection | 1.607–1.684 | 1.512–1.577 | 2.191 / 2.073 | 87.992 / 88.628 | -39.1%…+12.3% | +0.0%…+33.7% |

Paired warm-p50 regressions: none among the 25 pairs. Every observation remains in the archive.

All 25 paired warm p50 comparisons favor Compact. However, 1M Dense process
p50 reaches **12.178 ms** (Compact reaches **6.800 ms**); this outlier contributes
to the **-44.2%** pair and remains included. Every primary pair is favorable even
away from that extreme. Same-binary projection paired p95 has a **+2.5%** median
and reaches **+12.3%**; no-NULL p95 reaches **+15.1%**. First-query paired median
regresses **9.0% at 64K batch** and **1.1% for projection**; all five projection
first pairs regress, including **+33.7%**. No cold-start cause is established.

### Dormant Dense control versus immutable F3

| Case | CPU | Dense Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.815 | 7.423 | 7.335 | -0.4% | -6.4%…+9.6% |
| 8M / 256K | 25.674 | 52.889 | 51.731 | +0.9% | -6.4%…+37.9% |
| 1M / 64K | 3.514 | 13.381 | 13.413 | +0.2% | -2.0%…+1.6% |
| 1M / 256K, no NULL | 2.301 | 6.079 | 5.966 | -1.3% | -4.7%…+1.2% |
| 64K / 64K projection | 0.548 | 1.667 | 1.695 | +3.4% | -5.2%…+17.0% |

| Case | Dense p50 range | Candidate p50 range | Dense / candidate median p95 | Dense / candidate median first | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 7.334–7.509 | 7.032–8.040 | 8.554 / 8.733 | 123.755 / 127.767 | -13.9%…+9.8% | -4.5%…+19.9% |
| 8M / 256K | 47.418–57.767 | 47.865–79.662 | 62.039 / 65.855 | 179.011 / 165.365 | -34.2%…+61.7% | -25.3%…+32.8% |
| 1M / 64K | 13.161–13.690 | 13.312–13.588 | 15.048 / 14.391 | 128.224 / 128.328 | -8.1%…+10.6% | -17.9%…+9.6% |
| 1M / 256K, no NULL | 5.853–6.224 | 5.790–6.075 | 7.239 / 6.922 | 112.547 / 112.804 | -7.2%…+6.0% | -3.2%…+8.2% |
| 64K / 64K projection | 1.610–1.742 | 1.651–1.994 | 2.722 / 2.704 | 85.953 / 90.032 | -10.6%…+24.0% | +1.1%…+7.6% |

Paired warm-p50 regressions: 1M / 256K (2/5 pairs), 8M / 256K (3/5 pairs), 1M / 64K (3/5 pairs), 1M / 256K, no NULL (2/5 pairs), 64K / 64K projection (4/5 pairs). Every observation remains in the archive.

Every case's Dense-control paired p50 range straddles zero; no stable dormant
speedup is established. The 8M new-Dense process p50 reaches **79.662 ms**, versus
its paired F3 **57.767 ms** (**+37.9%**); paired p95 reaches **+61.7%**. This and
CPU process variation limit precision and causal attribution. The two Compact
studies agree on primary direction without identifying a universal percentage.

## Representation, work and resources

Dense remains ABI v4/codegen v9 with its exact historical hash sequence. Compact
snapshot layouts use ABI v5 and expression codegen v10; packed validity slots
bind ceil(rows/32) native U32 words, while all-valid inputs omit the slot and
emit constant true validity. Row counts, handles and bitmap contents do not
enter structural identities. Output validity/error/state layouts stay dense.
Public ColumnData and ArrowBatch constructors retain their dense boundaries.

The private Arrow adapter honors numeric and bitmap offsets independently and
copies final owned input before async submission. Compact avoids a full dense
Arrow validity expansion. Admission precedes encoding/allocation, including
padding and the complete shared backing retained by any sibling view. Empty
input has zero allocation. Snapshot layouts survive future executor mode changes.

Every formal/smoke sample satisfies the predeclared independent arithmetic:

| Case | Input payload Dense → Compact | Input plane descriptors | Input create calls | Total allocation calls | Kernel launches | Max request device bytes Dense → Compact |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 16777216 → 8650752 | 16 → 16 | 4 | 136 | 44 | 4377388 → 2345772 |
| 8M / 256K | 134217728 → 69206016 | 128 → 128 | 32 | 1088 | 352 | 4377388 → 2345772 |
| 1M / 64K | 16777216 → 8650752 | 64 → 64 | 16 | 544 | 176 | 1094380 → 586476 |
| 1M / 256K, no NULL | 16777216 → 8388608 | 16 → 8 | 4 | 136 | 44 | 4377388 → 2280236 |
| 64K / 64K projection | 1572864 → 802816 | 6 → 5 | 1 | 16 | 11 | 4202628 → 3432580 |

1M nullable aggregate payload falls **16 → 8.25 MiB**; 8M **128 → 66 MiB**;
no-NULL **16 → 8 MiB**; projection **1.5 → 0.765625 MiB**. Total allocation bytes
fall by exactly the saved input payload; peak/max-request device bytes fall by
per-batch savings. Peak logical host bytes and both caps match. These aligned
fixtures have no additional padding; separate tests verify padded admission.

Input creation/allocation counts stay equal because both sides already batch
uploads. Launches remain **44 / 352** at 1M/8M, readback API calls **12 / 96**,
readback plane descriptors **36 / 288**. Fused/unfused requests, count reads,
output/results and non-input profile byte/graph counts match. Counters including
the explicit empty batch are distinct from nonempty upload/dispatch counts.

Host value-encode bytes remain 4RC. Dense validity-encode bytes are 4RC;
Compact encodes only packed bitmaps, or zero for all-valid. Dense NULL expansion
is 8R bytes, whereas Compact expansion bytes and its timing scope are exactly
zero. Fewer payload bytes are established; effective hardware bandwidth and
isolated shader speed are not measured by these host scopes.

## Host diagnostics and remaining bottlenecks

Each combined scope sums timings **inside the same query before quantiles**;
this avoids adding independent scope medians. Values below are process-median
p50s from the F3 comparison. Input is value encode + validity encode + runtime
upload; expanded input additionally includes Arrow validity expansion.

| Case | Dense input | Compact input | Dense with expansion | Compact with expansion |
|---|---:|---:|---:|---:|
| 1M / 256K | 1.043 | 0.927 | 1.331 | 0.927 |
| 8M / 256K | 8.458 | 7.703 | 10.659 | 7.703 |
| 1M / 64K | 0.452 | 0.906 | 0.711 | 0.906 |
| 1M / 256K, no NULL | 0.893 | 0.289 | 0.893 | 0.289 |
| 64K / 64K projection | 0.054 | 0.068 | 0.071 | 0.068 |

At 1M/8M, the combined input including expansion falls **1.331 → 0.927 ms** /
**10.659 → 7.703 ms**. This is a diagnostic observation, not isolated attribution
of complete-query saving. The 64K-batch input scope instead rises **0.711 →
0.906 ms**; bitmap packing is not free. Smaller payload alone does not guarantee
a faster caller-side encode path or an end-to-end improvement for each process.

Upload API timing excludes much asynchronous device/server work. Checked
completion includes queue/work gaps and is not isolated GPU kernel time.
Host-vs-Off perturbation, every scope and all process values remain in
[analysis.json](sql-compact-validity-2026-12-01/analysis.json) and the VERIFIED
files. Do not subtract these medians to allocate full-query gains among copying,
scheduling, cache locality, GPU work or synchronization.

The next P1-F5 scope is integer multi-row/SIMD reduction: reduce intermediate
states and repeated dispatches while preserving exact widening I32/I64 low/high
sums, shared counts and checked-effect ordering. F32 reduction trees stay on
their existing path. F4 leaves 44/352 dispatches and 12/96 readback calls, so
input-byte reduction alone has not closed the CPU gap. The earlier
[Metal ceiling / optimized CPU feasibility study](metal-ceiling-2026-12-01/README.zh-CN.md)
demonstrates that a faster bounded algorithm exists; its native bridge bypasses
production lifecycle/resource checks and cannot substitute for product evidence.
F6 bounded staging/completion follows measured need and explicit finite limits.

## Validation and acceptance

**220 all-feature release tests across 37 suites**, zero failures/ignored;
**29 Python tests**; strict all-target Clippy, rustdoc, SQL-only all-target,
independent clean no-runtime all-target, fmt/diff, and frozen release build pass.
The ABI foundation independently compiles before the transport layer. CPU/native
Metal coverage includes arbitrary bitmap offsets, dirty prefixes/tails and word
boundaries, native F32 bits/NULL, empty/tail/extreme I32 values, Arrow value offsets
independent from bitmap offsets, mutation/drop and async ownership, exact padded
budgets, sibling taint/failures, selected/fused/unfused results, and checked
NULL/overflow. F32 aggregate/tree-policy and SQL global/lifecycle/cancel oracles
run across both upload × both validity modes.

Cancellation byte expectations now distinguish Compact all-valid values (4 bytes
per row) from Dense values plus flags (8 bytes); the no-residual-upload assertion
and drain/resource guarantees remain intact. Early superseded validation attempts
are retained as diagnostic logs and are not counted as acceptance passes.

Accept F4's explicit representation and measured scope. **F7/CPU-win remains
unmet**; no primary repeat meets the required 10% CPU margin. Keep defaults and
explicit placement. Whole-query warm gains do not establish a first-query,
all-workload or general GPU-over-optimized-CPU win. The dormant control's wide
variation limits causal precision; report both independent comparisons.

The [raw archive](sql-compact-validity-2026-12-01/evidence.tar.gz) contains original
commands/stdout/stderr/plans/status, source/lock/build identities, frozen scripts,
validation logs and thermal records. Binary files remain in ignored target.
Public CSV mirrors normalize LF; raw bytes remain archived. Relocated offline
verification regenerates all six formal/smoke tables and analysis exactly, checks
both binary hashes after sampling, and validates 71 source + 35 integration-test
hashes against archived source. Luna supplied bounded plumbing/tests and an
independent numeric audit; actual agent token usage is unavailable.

- [Independent numeric audit](sql-compact-validity-2026-12-01/independent-audit.json)
- [Combined analysis](sql-compact-validity-2026-12-01/analysis.json)
- [F3 comparison](sql-compact-validity-2026-12-01/compact/tables.json)
- [Same-binary comparison](sql-compact-validity-2026-12-01/same-binary/tables.json)
- [Dense control](sql-compact-validity-2026-12-01/dense/tables.json)
- [Relocated verification](sql-compact-validity-2026-12-01/archive-verification.json)
- [Integrity manifest](sql-compact-validity-2026-12-01/SHA256SUMS)

After extracting the archive, run `python3 frozen-scripts/validate_sql_comparison.py
--out <study>` for dense, compact, same-binary and their three smoke directories,
then `python3 frozen-scripts/analyze.py <extracted-root>`. Statistical regeneration
requires no GPU or executable. Use the frozen experiment script/manifest and
matching local binaries to repeat performance sampling into new directories.
