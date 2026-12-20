# Integer multi-row reduction evaluation: 2026-12-06 integration cohort

This frozen capture-integrated source confirms a warm aggregate-query gain, while
**both predeclared candidate-Off versus CPU gates remain unmet**.
Against visualization-enabled main, primary paired warm p50 changes are **-21.9% / -26.9%**; candidate takes **1.17x / 1.22x matched DataFusion CPU time**.
Within the same executable, primary paired warm p50 changes are **-22.7% / -25.8%**; candidate takes **1.14x / 1.23x matched DataFusion CPU time**.

Pairwise remains default; MultiRow, Compact input and Batched upload/readback
are explicit settings. Scope is the existing bounded nullable-I32 synthetic
filter/global aggregate. F32 MIN/MAX/SUM and mixed F32 reduction plans preserve
the historical tree/identities; unfused and selection paths are unchanged.
COUNT may still use Bool/F32 argument validity. No native bridge, dependency version
upgrade, new SQL capability, automatic placement or general GPU/CPU claim.

> Later timeline integration has a separately frozen [final same-binary confirmation](sql-integer-multirow-timeline.md). The measurements below retain their original source identity.

## Frozen source, study and interpretation

Remote main merged execution visualization (#66) before F5 publication. The
product was integrated and revalidated, then both a new-main baseline and the
combined candidate were rebuilt from the canonical checkout. Both contain the
same visualization dependency edge and keep stage capture disabled by default.
The comparison below measures the final combined source with capture limit zero.

The [original independent cohort](sql-integer-multirow.md) is preserved in full;
its results are not replaced or pooled with this replication. Together they
contain **750 formal processes / 23,250 samples**, **150 accepted smoke processes
/ 450 samples**, and the original five-process / 15-sample harness-rejected
smoke diagnostic. This new cohort was declared because main advanced, not based
on timing direction. No enabled-capture speed or overhead claim is made.


See the [algorithm contract](../integer-multirow-contract.md),
[predeclared integration replication](../integer-multirow-integration-experiment.md)
and [original fixed formulas](../integer-multirow-experiment.md),
[manifest](../../../benchmarks/sql-integer-multirow.json) and
[P1 milestone](../metal-performance-milestone.md).
Frozen candidate revision `e2abc6a6c83d1296fbcba3fe968c2a20fca0538e`, SHA-256
`6ec0c6224fed2ba7c271f91334cf7a9c62290de3f6525b79de6d4c451c9edc8b`.
Baseline is visualization-enabled main `ca94276`, SHA-256
`30b087b2eca04dbac6faaf07bfaa349d37bbc5ee2fd6413fad1b5e5c64810e17`.
Pinned CubeCL `5037c063`, Arrow 59.2.0 and DataFusion 55.2.0; Rust/Cargo 1.99,
locked offline all-feature release. Apple M1, 8-core GPU, 16 GB, macOS 15.5.
The Rust 1.95 minimum was not retested. Environment files retain actual UTC times.

Three studies were declared before samples: integrated main versus new Pairwise dormant
control; integrated main versus new MultiRow; identical new binary default Pairwise versus
explicit MultiRow. Both Metal sides always use Batched upload, Compact validity,
Batched aggregate readback, 256 MiB host / 64 MiB device caps. Same five fixtures,
threshold 50%, NULL 20% except no-NULL, one nonempty source chunk/partition plus
fixture empty batches, five fresh-process repeats, first plus 30 warm, separate
CPU/Metal Off/Host observations, existing rotated/reversed ordering.

All builds/tests ended before sequential performance runs. Caches were not
cleared; desktop activity, clocks and temperature are not controlled. `pmset`
warning records are retained. No run or unfavorable sample is excluded or rerun
to improve a result. **375 formal processes / 11,625 samples**, plus **75 smoke
processes / 225 samples** and ten CLI success/rejection checks pass exact
result/schema/NULL, command, mode, work, resource and cap/drain validation.

Use Off for decisions. Milliseconds below are medians of five per-process
nearest-rank warm p50s. Percentages are medians of five paired changes, not
ratios of cohort medians. Timed queries include SQL/session/plan preparation,
checked execution/merge and Arrow output; fixture/oracle generation, device
initialization, validation and output destruction are excluded. First is the
first query in a fresh process, not proof of a cold driver/cache state.

## Integrated main Pairwise → MultiRow

| Case | CPU | Pairwise Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.672 | 5.396 | 4.286 | -21.9% | -24.9%…-17.4% |
| 8M / 256K | 23.076 | 38.417 | 28.116 | -26.9% | -28.1%…-25.6% |
| 1M / 64K | 3.535 | 11.778 | 9.952 | -15.3% | -17.9%…-14.2% |
| 1M / 256K, no NULL | 2.227 | 4.597 | 3.567 | -22.5% | -23.8%…-21.2% |
| 64K projection | 0.548 | 1.543 | 1.518 | -0.9% | -4.8%…+2.8% |

| Case | Pairwise p50 range | Candidate p50 range | Median p95 old / new | Median first old / new | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.237–5.707 | 4.169–4.327 | 7.084 / 5.358 | 121.353 / 114.477 | -26.2%…-21.2% | -8.0%…+1.8% |
| 8M / 256K | 38.294–38.946 | 28.012–28.530 | 40.609 / 29.435 | 157.463 / 140.829 | -28.5%…-25.8% | -11.8%…-5.2% |
| 1M / 64K | 11.589–12.062 | 9.906–10.059 | 13.664 / 11.416 | 127.522 / 119.817 | -20.1%…-15.3% | -6.8%…-0.2% |
| 1M / 256K, no NULL | 4.529–4.690 | 3.539–3.653 | 6.234 / 4.801 | 122.155 / 108.697 | -25.8%…-17.0% | -11.6%…+8.9% |
| 64K projection | 1.502–1.593 | 1.510–1.545 | 2.813 / 2.774 | 87.764 / 89.908 | -7.6%…+3.9% | -6.3%…+12.2% |

Positive paired regressions out of 25: warm p50 **2**, p95 **1**, first **7**. All individual process values and extremes are retained.

## Same executable Pairwise → MultiRow

| Case | CPU | Pairwise Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.681 | 5.429 | 4.214 | -22.7% | -23.6%…-21.0% |
| 8M / 256K | 23.012 | 38.454 | 28.342 | -25.8% | -27.7%…-24.8% |
| 1M / 64K | 3.469 | 12.708 | 9.980 | -21.4% | -23.8%…-14.7% |
| 1M / 256K, no NULL | 2.318 | 4.613 | 3.545 | -23.7% | -24.7%…-21.7% |
| 64K projection | 0.546 | 1.543 | 1.524 | +0.5% | -3.2%…+1.1% |

| Case | Pairwise p50 range | Candidate p50 range | Median p95 old / new | Median first old / new | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.331–5.506 | 4.144–4.325 | 7.111 / 5.311 | 122.526 / 115.052 | -28.2%…-23.6% | -15.9%…-5.2% |
| 8M / 256K | 37.704–38.679 | 27.964–28.691 | 40.168 / 29.545 | 154.555 / 139.598 | -28.2%…-23.9% | -11.5%…-4.9% |
| 1M / 64K | 11.750–12.990 | 9.904–10.071 | 13.798 / 11.641 | 127.645 / 120.272 | -18.6%…-13.6% | -7.3%…-0.5% |
| 1M / 256K, no NULL | 4.546–4.702 | 3.520–3.611 | 6.404 / 4.724 | 112.665 / 110.390 | -31.2%…-19.2% | -11.2%…+22.5% |
| 64K projection | 1.513–1.556 | 1.494–1.564 | 2.533 / 2.441 | 86.797 / 81.223 | -16.0%…+30.0% | -17.1%…+17.6% |

Positive paired regressions out of 25: warm p50 **3**, p95 **1**, first **3**. All individual process values and extremes are retained.

## Dormant Pairwise control

| Case | CPU | Pairwise Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.652 | 5.404 | 5.402 | -0.2% | -1.2%…+1.0% |
| 8M / 256K | 23.171 | 38.187 | 38.299 | -1.1% | -1.8%…+3.0% |
| 1M / 64K | 3.456 | 12.323 | 12.055 | +0.7% | -6.5%…+5.8% |
| 1M / 256K, no NULL | 2.281 | 4.580 | 4.601 | +0.3% | -3.6%…+2.1% |
| 64K projection | 0.549 | 1.505 | 1.549 | +2.5% | +0.4%…+4.4% |

| Case | Pairwise p50 range | Candidate p50 range | Median p95 old / new | Median first old / new | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.348–5.451 | 5.328–5.450 | 6.873 / 7.119 | 121.409 / 122.916 | -1.7%…+18.0% | -0.5%…+4.8% |
| 8M / 256K | 38.043–38.987 | 37.769–39.172 | 40.908 / 40.739 | 154.610 / 152.186 | -2.9%…+3.7% | -5.6%…+1.7% |
| 1M / 64K | 11.800–12.897 | 11.802–13.019 | 13.757 / 13.864 | 127.242 / 128.222 | -1.5%…+3.3% | -0.9%…+9.2% |
| 1M / 256K, no NULL | 4.553–4.741 | 4.554–4.684 | 6.479 / 6.310 | 120.777 / 114.573 | -8.2%…-0.5% | -11.4%…+0.9% |
| 64K projection | 1.499–1.540 | 1.518–1.579 | 2.832 / 2.525 | 84.737 / 90.018 | -35.7%…-5.4% | -0.6%…+18.3% |

Positive paired regressions out of 25: warm p50 **14**, p95 **9**, first **13**. All individual process values and extremes are retained.

Across the four aggregate fixtures, all **40/40 paired warm p50s** and all
**40/40 paired warm p95s** favor MultiRow across the two integrated studies.
Projection keeps the reference path and shows no reliable mode benefit: paired
p50 medians are **-0.9%** versus main and **+0.6%** same-binary, both ranges
straddling zero. In the dormant Pairwise source control, projection instead
regresses **+2.5%** in median paired p50 (**+0.4%…+4.4%**, all five pairs).
Its work counters are equal; no cause is isolated, and that default-path timing
regression is retained. Other dormant p50 ranges straddle zero.

First/tail guarantees do not follow. Same-binary no-NULL first reaches **+22.5%**
in one pair; projection first reaches **+17.6%**, and projection p95 **+30.0%**.
Against main, primary 1M first has two unfavorable pairs (up to **+1.8%**),
although its paired median improves. These limits and all original-cohort
regressions remain visible; no cold-cache or general latency claim is made.

## Physical work and accounting

Each lane accumulates eight coalesced rows using U32 low/high carry for exact
widened I32 SUM. Same merged-expression roots share one valid count; predicate
row count is separate. COUNT allocates no unused payload. Every level merges
all state words in one dispatch. Tails are independently guarded, all lanes
reach barriers, and checked predicate/argument planes retain original rows and
completion precedence. Physical shared-memory/binding/grid/address bounds and
all allocations are checked before upload. No native I64 or subgroup capability
is required. Pairwise/F32 identities stay unchanged; new kernels version their
algorithm, merge mode, shape, specs, physical input layout and device settings.

| Case | Upload bytes (unchanged) | Allocation calls old → new | Allocation bytes old → new | Max request device old → new | Launches old → new | Readback calls (unchanged) |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 8650752 | 136 → 52 | 9383088 → 8700000 | 2345772 → 2175000 | 44 → 8 | 12 |
| 8M / 256K | 69206016 | 1088 → 416 | 75064704 → 69600000 | 2345772 → 2175000 | 352 → 64 | 96 |
| 1M / 64K | 8650752 | 544 → 208 | 9383616 → 8700288 | 586476 → 543768 | 176 → 32 | 48 |
| 1M / 256K, no NULL | 8388608 | 136 → 52 | 9120944 → 8437856 | 2280236 → 2109464 | 44 → 8 | 12 |
| 64K projection | 802816 | 16 → 16 | 3432580 → 3432580 | 3432580 → 3432580 | 11 → 11 | 7 |

For the 256K aggregate batch, 11 state words × (4096+64+1) partials become six
words × (512+1): **183,084 → 12,312 bytes**. Each batch uses **11 → 2 kernels**.
At 1M/8M this is **44 → 8 / 352 → 64 launches**. Input bytes/descriptors and
readback calls/bytes/descriptors are unchanged. Both caps and logical host peaks
match; lower device estimates equal exact partial-state savings, rather than a
relaxed cap. Root backing ownership, drain, taint and cancellation remain intact.
Graph partial counts remain N; aggregate merge dispatches fall 10N → N. Empty
fixture requests are counted but launch/upload no work. Projection runs the
unchanged algorithm as a control. Define/JIT-attempt counts are recorded and
validated as integers; different kernels need not have equal define counts.

## Host diagnostics and remaining costs

Host scopes are separate observations. Sum scopes inside each query before
quantiles; summing/subtracting unrelated scope medians cannot reconstruct query
saving. The following are medians of process p50s from the integrated-baseline comparison:

| Case | Input encode+upload old / new | Pipeline submit old / new | Checked completion old / new | Readback API old / new |
|---|---:|---:|---:|---:|
| 1M / 256K | 0.954 / 0.880 | 0.161 / 0.049 | 2.565 / 1.629 | 0.405 / 0.506 |
| 8M / 256K | 8.089 / 7.042 | 1.239 / 0.354 | 22.504 / 13.939 | 3.161 / 3.917 |
| 1M / 64K | 0.949 / 0.896 | 0.628 / 0.181 | 6.661 / 5.142 | 1.600 / 1.913 |
| 1M / 256K, no NULL | 0.307 / 0.307 | 0.158 / 0.046 | 2.479 / 1.615 | 0.403 / 0.489 |
| 64K projection | 0.059 / 0.058 | 0.060 / 0.059 | 0.401 / 0.405 | 0.273 / 0.276 |

Checked completion contains queue/work gaps and is not isolated shader time.
Upload API timing excludes asynchronous server/device work. All scope ranges
and Host-vs-Off perturbations remain in analysis; negative perturbation is
variation, not profiler acceleration. F5 reduces dispatch/group/state overhead;
it does not increase the theoretical bandwidth ceiling or reduce the input
payload beyond F4. The [Metal ceiling / optimized CPU feasibility study](metal-ceiling-2026-12-01/README.zh-CN.md)
remains context for the ideal-resident/whole-query gap; its native bridge cannot
replace production admission/lifecycle acceptance.

Host observations also contain large outliers: same-binary 8M Host repeat 5
first is **369.411 versus 153.647 ms (+140.4%)**; dormant Pairwise 8M Host repeat
5 p95 is **111.072 versus 42.108 ms (+163.8%)**. They remain in the separate
Host data and independent audit. Off is the decision cohort; these diagnostics
do not establish a cold-start cause or isolated GPU duration.

Candidate Host input encode+upload remains **0.880 / 7.042 ms** at 1M/8M,
including bitmap-encode scopes of **0.604 / 4.839 ms**. Checked completion is
**1.629 / 13.939 ms**; readback API time is **0.506 / 3.917 ms** for only
**144 / 1,152 logical bytes** in **12 / 96 calls**. F5 leaves the encoder code
unchanged. These timings motivate separate packing and completion/read scheduling
experiments; they do not identify pure shader time or additive savings.

Using cohort medians only, 10%-below-CPU targets would be about **3.30 / 20.77 ms**,
versus current **4.286 / 28.116 ms**: another **23% / 26% whole-query reduction**.
Meeting these median targets would still not prove the stronger every-repeat /
disjoint-range gate.

Readback remains per batch, with checked completion and caller-side input encoding. F6 should be driven by these measurements: bounded
state/staging/completion with explicit finite slots, backpressure and final EOF
output; no mechanical coallocation or removal of correctness checks. The next
scope must preserve exact accounting and cancellation/drain before claiming
further CPU crossover or changing default placement.

## Validation and reproduction

233 all-feature release tests across 40 suites pass with zero failures/ignored;
42 Python tests, strict all-target Clippy/rustdoc, SQL-only all-target, independent
clean no-runtime all-target, fmt/diff and locked offline build pass. Independent
CPU/native Metal checks include shared counts and backend faults, all NULL/empty/
filtered identities, extreme I32 positive/negative carries, Bool false/F32 NaN
COUNT validity, parameters, non-power-of-two cubes, tails through 512²+1 (three
Metal reduction levels), predicate row512 taking precedence over active argument row0,
active/inactive argument effects, exact inclusive/one-less budgets and ownership.
Existing F32 tree/policy, SQL global/lifecycle and cancellation oracles run across
both reduction modes, both validity modes and both upload modes. CPU default
workgroups obey their own hardware limit; tests use independent physical-lane
geometry rather than assuming Metal's 64 lanes. Superseded validation attempts
remain diagnostic logs, not acceptance passes.

All **77 source + 38 integration-test hashes** and both executables match after sampling.
The integrated 513-row capture regression checks both reduction modes, identical
results/device counters with capture disabled/enabled, an actual two-launch
MultiRow graph and snapshot export without new device operations. These
correctness checks do not constitute a capture performance benchmark.

The raw archive includes commands/stdout/stderr/plans/status, both baseline and
candidate source snapshots / lock / build identities, frozen companion scripts, validation logs and thermal records.
Public CSV mirrors normalize LF only. Relocated verification regenerates all six
formal/smoke tables and analysis exactly without a GPU. An independent numeric
audit checks metrics and resource formulas. Luna supplied bounded plumbing/tests/
harness and audit support; actual token usage is unavailable.

- [Capture-disabled plan proof](sql-integer-multirow-integrated-2026-12-06/capture-disabled-verification.json)
- [Integration record](sql-integer-multirow-integrated-2026-12-06/integration-record.json)
- [Analysis](sql-integer-multirow-integrated-2026-12-06/analysis.json)
- [Independent audit](sql-integer-multirow-integrated-2026-12-06/independent-audit.json)
- [Raw archive](sql-integer-multirow-integrated-2026-12-06/evidence.tar.gz)
- [Relocated verification](sql-integer-multirow-integrated-2026-12-06/archive-verification.json)
- [Integrity manifest](sql-integer-multirow-integrated-2026-12-06/SHA256SUMS)

After extracting, run `python3 frozen-scripts/validate_sql_reduction_comparison.py
--out <study>` for pairwise, multirow, same-binary and their three smoke directories;
then `python3 frozen-scripts/analyze.py <extracted-root>`. For a new performance
run, extract source.tar, build the locked source and provide matching immutable
binary paths/identities, fixed manifest and new output directories to the runner.
