# Integer multi-row reduction evaluation: 2026-12-05 cohort

This historical pre-integration cohort is retained unchanged below. See the
[final integrated evaluation](sql-integer-multirow-integrated.md) for the source
merged with execution visualization and its new matched baseline.

P1-F5 provides a repeatable warm aggregate-query improvement, but **P1's
CPU-win gate remains unmet in both independent MultiRow studies**.
Against immutable F4, primary paired warm p50 changes are **-20.9% / -22.8%**; candidate takes **1.14x / 1.24x matched DataFusion CPU time**.
Within the same executable, primary paired warm p50 changes are **-18.3% / -22.2%**; candidate takes **1.18x / 1.22x matched DataFusion CPU time**.

Pairwise remains default; MultiRow, Compact input and Batched upload/readback
are explicit settings. Scope is the existing bounded nullable-I32 synthetic
filter/global aggregate. F32 MIN/MAX/SUM and mixed F32 reduction plans preserve
the historical tree/identities; unfused and selection paths are unchanged.
COUNT may still use Bool/F32 argument validity. No native bridge, dependency
upgrade, new SQL capability, automatic placement or general GPU/CPU claim.

## Frozen source, study and interpretation

See the [algorithm contract](../integer-multirow-contract.md),
[predeclared experiment](../integer-multirow-experiment.md),
[manifest](../../../benchmarks/sql-integer-multirow.json) and
[P1 milestone](../metal-performance-milestone.md).
Frozen candidate revision `7b226aee9eda0bf1ce75e44147e42dd40334d485`, SHA-256
`f252e66a7f17d16fc8c6e97b67a3a94fb7f7011df4e90d93a29e892185092e78`.
F4 baseline main `7c64dc0`, immutable executable source `1436d5a`, SHA-256
`22920f85d74789c4ad02ca3b7a5fa402ed4c44cf42816a39ad52447a4cede79f`.
Pinned CubeCL `5037c063`, Arrow 59.2.0 and DataFusion 55.2.0; Rust/Cargo 1.99,
locked offline all-feature release. Apple M1, 8-core GPU, 16 GB, macOS 15.5.
The Rust 1.95 minimum was not retested. Environment files retain actual UTC times.

Three studies were declared before samples: F4 versus new Pairwise dormant
control; F4 versus new MultiRow; identical new binary default Pairwise versus
explicit MultiRow. Both Metal sides always use Batched upload, Compact validity,
Batched aggregate readback, 256 MiB host / 64 MiB device caps. Same five fixtures,
threshold 50%, NULL 20% except no-NULL, one nonempty source chunk/partition plus
fixture empty batches, five fresh-process repeats, first plus 30 warm, separate
CPU/Metal Off/Host observations, existing rotated/reversed ordering.

All builds/tests ended before sequential performance runs. Caches were not
cleared; desktop activity, clocks and temperature are not controlled. `pmset`
warning records are retained. No sample is removed or rerun to improve a timing
result; completed and rejected raw cohorts are retained. **375 formal processes / 11,625 samples**, plus **75 smoke
processes / 225 samples** and ten CLI success/rejection checks pass exact
result/schema/NULL, command, mode, work, resource and cap/drain validation.

Use Off for decisions. Milliseconds below are medians of five per-process
nearest-rank warm p50s. Percentages are medians of five paired changes, not
ratios of cohort medians. Timed queries include SQL/session/plan preparation,
checked execution/merge and Arrow output; fixture/oracle generation, device
initialization, validation and output destruction are excluded. First is the
first query in a fresh process, not proof of a cold driver/cache state.

## Immutable F4 Pairwise → MultiRow

| Case | CPU | Pairwise Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.667 | 5.218 | 4.189 | -20.9% | -23.2%…-19.6% |
| 8M / 256K | 22.899 | 36.721 | 28.394 | -22.8% | -24.5%…-20.4% |
| 1M / 64K | 3.388 | 11.503 | 10.323 | -11.3% | -15.1%…-5.8% |
| 1M / 256K, no NULL | 2.259 | 4.501 | 3.532 | -21.3% | -25.9%…-6.0% |
| 64K projection | 0.549 | 1.534 | 1.553 | +1.1% | -0.3%…+3.5% |

| Case | Pairwise p50 range | Candidate p50 range | Median p95 old / new | Median first old / new | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.213–5.428 | 4.111–4.202 | 6.894 / 5.092 | 112.515 / 114.323 | -31.7%…-20.3% | -10.8%…+10.1% |
| 8M / 256K | 36.282–37.185 | 27.600–28.886 | 38.831 / 29.357 | 150.353 / 138.803 | -28.3%…-18.7% | -15.0%…+10.6% |
| 1M / 64K | 11.235–11.813 | 9.961–10.669 | 13.173 / 11.744 | 117.721 / 119.070 | -12.9%…-8.9% | -6.8%…+26.7% |
| 1M / 256K, no NULL | 4.451–4.522 | 3.350–4.231 | 6.138 / 4.894 | 110.619 / 131.474 | -26.0%…+82.6% | -9.5%…+57.7% |
| 64K projection | 1.511–1.555 | 1.520–1.581 | 2.443 / 2.652 | 89.262 / 86.153 | -14.9%…+26.9% | -5.6%…+8.5% |

Positive paired regressions out of 25: warm p50 **4**, p95 **3**, first **15**. All individual process values and extremes are retained.

## Same executable Pairwise → MultiRow

| Case | CPU | Pairwise Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.704 | 5.182 | 4.361 | -18.3% | -20.9%…-14.0% |
| 8M / 256K | 23.050 | 36.415 | 28.097 | -22.2% | -22.9%…-19.6% |
| 1M / 64K | 3.395 | 11.534 | 9.897 | -14.3% | -20.5%…-11.0% |
| 1M / 256K, no NULL | 2.267 | 4.576 | 3.603 | -21.3% | -22.9%…-14.1% |
| 64K projection | 0.543 | 1.546 | 1.525 | -0.4% | -2.9%…+2.4% |

| Case | Pairwise p50 range | Candidate p50 range | Median p95 old / new | Median first old / new | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.125–5.552 | 4.188–4.456 | 7.031 / 5.379 | 120.295 / 114.654 | -24.2%…-15.1% | -8.8%…+0.7% |
| 8M / 256K | 35.383–36.444 | 28.048–28.455 | 38.122 / 29.433 | 149.096 / 139.504 | -24.4%…-19.7% | -10.5%…+6.9% |
| 1M / 64K | 11.261–11.744 | 9.339–10.196 | 13.526 / 11.655 | 118.391 / 118.615 | -17.3%…-6.6% | -1.5%…+9.7% |
| 1M / 256K, no NULL | 4.561–4.646 | 3.530–3.962 | 6.380 / 4.627 | 119.630 / 109.349 | -31.2%…-24.4% | -10.8%…+19.3% |
| 64K projection | 1.516–1.560 | 1.514–1.552 | 2.804 / 2.005 | 85.400 / 83.508 | -39.6%…+3.0% | -11.2%…+10.6% |

Positive paired regressions out of 25: warm p50 **1**, p95 **1**, first **11**. All individual process values and extremes are retained.

## Dormant Pairwise control

| Case | CPU | Pairwise Off | Candidate Off | Paired p50 | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.640 | 5.247 | 5.184 | -1.0% | -4.8%…+3.0% |
| 8M / 256K | 23.018 | 36.517 | 36.670 | +0.4% | -4.4%…+3.5% |
| 1M / 64K | 3.450 | 11.922 | 11.584 | +0.3% | -9.5%…+10.4% |
| 1M / 256K, no NULL | 2.177 | 4.458 | 4.517 | +1.6% | -15.3%…+4.5% |
| 64K projection | 0.547 | 1.545 | 1.545 | +0.0% | -2.8%…+4.7% |

| Case | Pairwise p50 range | Candidate p50 range | Median p95 old / new | Median first old / new | Paired p95 range | Paired first range |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.217–5.405 | 5.147–5.396 | 6.851 / 6.782 | 121.942 / 119.820 | -8.3%…+4.1% | -13.9%…+0.8% |
| 8M / 256K | 36.034–38.338 | 36.249–37.470 | 38.559 / 38.056 | 146.470 / 152.888 | -5.3%…+17.4% | -5.5%…+5.0% |
| 1M / 64K | 11.531–12.551 | 11.362–12.897 | 13.629 / 13.868 | 126.169 / 125.076 | -1.4%…+4.0% | -11.6%…+26.3% |
| 1M / 256K, no NULL | 4.444–5.316 | 4.494–4.723 | 6.270 / 6.122 | 111.511 / 111.842 | -11.4%…+1.9% | -2.9%…+18.3% |
| 64K projection | 1.497–1.581 | 1.530–1.598 | 2.335 / 2.335 | 90.187 / 88.221 | -25.7%…+27.4% | -16.4%…+15.7% |

Positive paired regressions out of 25: warm p50 **14**, p95 **14**, first **10**. All individual process values and extremes are retained.

Across the four aggregate fixtures, all **40/40 paired warm p50 comparisons**
favor MultiRow across the two studies. Primary warm p95 also improves in every
pair. Projection executes the unchanged path: its p50 ranges straddle zero in
both studies (**+1.1%** versus F4, **-0.4%** same-binary paired medians), so no
projection speedup is established. Every dormant-control case also straddles
zero; there is no stable Pairwise refactor gain.

Warm gains are not first/tail guarantees. Against F4, no-NULL repeat 5 has
**+82.6% paired p95** and **+57.7% first**; its paired first median is **+21.6%**.
Primary 1M first paired median is **+3.4%**, while same-binary is **-3.0%**.
The different first-query estimates limit a causal/cold-start interpretation.
All unfavorable pairs and process ranges remain visible above and in raw data.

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
saving. The following are medians of process p50s from the F4 comparison:

| Case | Input encode+upload old / new | Pipeline submit old / new | Checked completion old / new | Readback API old / new |
|---|---:|---:|---:|---:|
| 1M / 256K | 0.912 / 0.895 | 0.155 / 0.050 | 2.506 / 1.623 | 0.435 / 0.515 |
| 8M / 256K | 7.485 / 7.250 | 1.144 / 0.359 | 21.470 / 13.832 | 3.218 / 4.112 |
| 1M / 64K | 0.910 / 0.895 | 0.598 / 0.180 | 6.428 / 5.051 | 1.631 / 1.904 |
| 1M / 256K, no NULL | 0.309 / 0.310 | 0.163 / 0.046 | 2.480 / 1.549 | 0.476 / 0.496 |
| 64K projection | 0.060 / 0.061 | 0.059 / 0.060 | 0.383 / 0.391 | 0.270 / 0.272 |

Checked completion contains queue/work gaps and is not isolated shader time.
Upload API timing excludes asynchronous server/device work. All scope ranges
and Host-vs-Off perturbations remain in analysis; negative perturbation is
variation, not profiler acceleration. F5 reduces dispatch/group/state overhead;
it does not increase the theoretical bandwidth ceiling or reduce the input
payload beyond F4. The [Metal ceiling / optimized CPU feasibility study](metal-ceiling-2026-12-01/README.zh-CN.md)
remains context for the ideal-resident/whole-query gap; its native bridge cannot
replace production admission/lifecycle acceptance.

The remaining measured costs are substantial even with just two kernels per
batch. Candidate Host checked completion is **1.623 / 13.832 ms** at 1M/8M;
input encode+upload is **0.895 / 7.250 ms**, including bitmap encode scopes of
**0.610 / 4.880 ms**. Readback API time is **0.515 / 4.112 ms** for just
**144 / 1,152 logical bytes** in **12 / 96 calls**. These observations justify
investigating completion/read scheduling and bitmap encoding; they do not prove
that all completion time is driver overhead or that the scopes are additive.

Using cohort medians only, the 10%-below-CPU targets would be about **3.30 /
20.61 ms**, versus current **4.189 / 28.394 ms**. That requires roughly another
**21% / 27% whole-query reduction**; passing those median targets alone would
still not satisfy the stronger every-repeat/range gate.

Readback remains per batch, with checked completion and caller-side input
encoding. F6 should be driven by these measurements: bounded
state/staging/completion with explicit finite slots, backpressure and final EOF
output; no mechanical coallocation or removal of correctness checks. The next
scope must preserve exact accounting and cancellation/drain before claiming
further CPU crossover or changing default placement.

## Validation and reproduction

225 all-feature release tests across 38 suites pass with zero failures/ignored;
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

All **74 source + 36 integration-test hashes** and both executables match after sampling.
The initial smoke's five processes / 15 samples were rejected because the harness
incorrectly required Host-only graph fields in Off CSVs. The repair at `bf062eb`
keeps Off fields unavailable and Host checks strict; it adds a realistic blank
Off-field regression test. This happened before all accepted studies, without
changing the frozen Rust/tests/binary. [Repair record](sql-integer-multirow-2026-12-05/harness-repair.json)
and all rejected raw files are archived. Source.tar uses sampling revision
`bf062eb`; the executable's original build revision remains `7b226ae`.

The raw archive includes commands/stdout/stderr/plans/status, source/lock/build
identities, frozen companion scripts, validation logs and thermal records.
Public CSV mirrors normalize LF only. Relocated verification regenerates all six
formal/smoke tables and analysis exactly without a GPU. An independent numeric
audit checks metrics and resource formulas. Luna supplied bounded plumbing/tests/
harness and audit support; actual token usage is unavailable.

- [Analysis](sql-integer-multirow-2026-12-05/analysis.json)
- [Independent audit](sql-integer-multirow-2026-12-05/independent-audit.json)
- [Raw archive](sql-integer-multirow-2026-12-05/evidence.tar.gz)
- [Relocated verification](sql-integer-multirow-2026-12-05/archive-verification.json)
- [Integrity manifest](sql-integer-multirow-2026-12-05/SHA256SUMS)

After extracting, run `python3 frozen-scripts/validate_sql_reduction_comparison.py
--out <study>` for pairwise, multirow, same-binary and their three smoke directories;
then `python3 frozen-scripts/analyze.py <extracted-root>`. For a new performance
run, extract source.tar, build the locked source and provide matching immutable
binary paths/identities, fixed manifest and new output directories to the runner.
