# F5 final timeline integration confirmation: 2026-12-06

The final same-binary check confirms a warm aggregate-query gain: **19.7% / 24.1% lower paired p50 at 1M / 8M**, but MultiRow still takes **1.17x / 1.26x matched DataFusion CPU time**. Both candidate-Off CPU checks fail. Pairwise/Dense/Separate remain defaults. This closes F5's portable integer multi-row implementation; P1/F7 CPU acceptance remains open.

## Versioned evidence and method

Already-merged main advanced to timeline/flamechart `6920ce4e0db931cb5d26a06d5e7927c3c4d65e0c`. F5 preserves that instrumentation. The [predeclared final check](../integer-multirow-timeline-verification.md) adds one same-binary confirmation, preserving the [original full cohort](sql-integer-multirow.md) and [capture-integration full replication](sql-integer-multirow-integrated.md). No cohorts or medians are pooled. This check does not replace both full matched studies required for a new CPU-win claim.

Frozen source `aa21ffb939e18bb5231511f23f0623399c9586dd`; the **same executable** is both Pairwise and MultiRow:
SHA-256 `d3ea44dac5a01da489a6bf0f623c8c28a37ab96f7bd9658f460ae37d57bd7b3c`.
All **79 source / 39 integration-test hashes** match the archived source and checkout after sampling. Seven core kernel/ABI/encoding files are byte-identical to the prior capture-integration cohort; the identity records exact paths/hashes. The earlier cohort's 21.9%/26.9% versus-main gains apply to that earlier frozen source, not a newly rebuilt timeline baseline.

Apple M1 (8-core GPU), 16 GB, macOS 15.5; pinned CubeCL `5037c063`, Arrow 59.2.0, DataFusion 55.2.0, Rust/Cargo 1.99, locked offline all-feature release. Minimum Rust 1.95 was not retested. Exact environment/UTC times and thermal warning records are archived. Clocks, caches, temperature and desktop activity are uncontrolled. Builds/tests ended before sequential timing runs; no samples were dropped or rerun for timing direction.

Same five fixtures, 50% threshold, 20% NULL except no-NULL; existing source partitions/batches and physical cubes remain fixed. Metal uses Compact validity, Batched input/readback and original **256 MiB host / 64 MiB device caps**. CPU, Metal Off and Host observations rotate/reverse in the existing order; five fresh-process repeats, first + 30 warm. Timings include SQL/session/plan preparation, checked execution/merge and Arrow output; exclude fixture/oracle generation, device initialization, validation and output destruction. First is a fresh-process query, not proof of a cold driver cache.

**125 formal processes / 3,875 samples**, **25 smoke processes / 75 samples**, and ten CLI boundary checks pass exact result/schema/NULL, modes, work/resource/cap and drain checks. Across all three versioned cohorts: **875 formal processes / 27,125 samples**, **175 accepted smoke processes / 525 samples**, plus the original rejected five-process / 15-sample harness diagnostic and 30 CLI checks. Those totals describe coverage only.

All 100 formal and 20 smoke Metal process plans report `stage_graph_capture_limit=0` and `host_timeline=false`; enabled tracing/capture is tested for correctness separately. Use Off for performance decisions. Values below are milliseconds, median of five per-process nearest-rank warm p50s. Percentages are medians of the five paired changes, not ratios of cohort medians.

## Same-binary Pairwise → MultiRow

| Case | CPU p50 | Pairwise Off p50 | MultiRow Off p50 | Paired p50 | Paired range | MultiRow / CPU |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.648 | 5.337 | 4.268 | -19.7% | -25.2%…-19.4% | 1.17x |
| 8M / 256K | 23.072 | 38.041 | 28.977 | -24.1% | -26.6%…-22.6% | 1.26x |
| 1M / 64K | 3.447 | 11.645 | 10.459 | -12.0% | -17.8%…-4.1% | 3.03x |
| 1M / 256K, no NULL | 2.254 | 4.577 | 3.522 | -22.4% | -24.5%…-21.6% | 1.56x |
| 64K projection | 0.547 | 1.529 | 1.542 | -0.5% | -6.5%…+3.6% | 2.82x |

| Case | Pairwise p50 range | MultiRow p50 range | Median p95 old / new | Paired p95 median (range) | Median first old / new | Paired first median (range) |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 5.293–5.707 | 4.234–4.304 | 6.972 / 5.412 | -20.8% (-24.9%…-19.2%) | 123.041 / 116.256 | -5.8% (-6.6%…-4.0%) |
| 8M / 256K | 37.589–38.508 | 27.923–29.379 | 40.314 / 30.441 | -24.7% (-29.8%…-24.1%) | 158.466 / 139.893 | -11.3% (-14.5%…-2.4%) |
| 1M / 64K | 11.311–11.890 | 9.465–11.279 | 13.587 / 11.752 | -13.7% (-16.7%…-10.9%) | 128.739 / 119.972 | -6.1% (-8.8%…-4.4%) |
| 1M / 256K, no NULL | 4.500–4.650 | 3.483–3.630 | 6.328 / 4.707 | -25.4% (-33.7%…-18.1%) | 122.347 / 110.145 | -10.8% (-15.7%…-9.8%) |
| 64K projection | 1.523–1.571 | 1.469–1.583 | 2.270 / 2.594 | +20.6% (-36.3%…+46.9%) | 88.448 / 89.370 | +1.1% (-7.0%…+6.4%) |

All **20/20 aggregate paired warm p50s, p95s and first queries** favor MultiRow in this confirmation. Projection uses the unchanged reference path: paired p50 median -0.5%, range -6.5%…+3.6%, with two slower pairs. Its paired p95 median **+20.6%**, range **-36.3%…+46.9%**, has three slower pairs; first median **+1.1%**, range **-7.0%…+6.4%**, has four slower pairs. The independent audit enumerates all 19 positive paired regressions across Off/Host; all are projection control observations. The largest Host p95 regression is +75.8% (3.605 versus 2.051 ms). These remain in the evidence, alongside every Host observation and all prior-cohort regressions. No general tail-latency, projection, tracing-overhead or cold-start guarantee follows.

For both primary cases, every candidate-Off process p50 exceeds its paired CPU p50. Neither requirement holds: candidate <=90% of CPU in all five repeats, and max(candidate) < min(CPU). CPU p50 ranges are 3.588–3.799 ms / 22.806–23.136 ms; candidate ranges are 4.234–4.304 / 27.923–29.379 ms. At the median CPU values, a 10%-faster target is approximately 3.284 / 20.765 ms, requiring a further 23.1% / 28.3% reduction from current candidate medians. This arithmetic is a target gap, not a forecast of satisfying the per-repeat gate.

## Work reduction and remaining costs

The [algorithm contract](../integer-multirow-contract.md) and [fixed formulas](../integer-multirow-experiment.md) remain unchanged: eight coalesced rows per lane, shared valid counts for identical roots, no unused COUNT payload and one grouped merge per level. A 256K batch drops from **11 to 2 launches**, partial state **183,084→12,312 bytes**. Checked original-row errors, exact I32→I64 SUM carry, budgets, lifetimes and cancellation remain enforced. F32 MIN/MAX/SUM trees, unfused/selection paths and SQL capability remain unchanged. COUNT can use Bool/F32 argument validity. No subgroup/native I64 capability or dependency-version upgrade is required.

At 1M/8M, launches fall **44→8 / 352→64** and allocation calls **136→52 / 1,088→416**. Input payload stays **8,650,752 / 69,206,016 bytes**. Candidate allocation bytes are **8,700,000 / 69,600,000**; max/peak device bytes **2,175,000**, within unchanged caps. Host peaks **67,387,160 / 127,942,424** are unchanged. Readback still performs **12 / 96 API calls** for only **144 / 1,152 bytes** (36 / 288 descriptors). Logical work, empty batches, result and drain remain exact. Projection counters are identical. Raw tables retain every fixture's counts.

Candidate Host medians of per-process warm p50 scopes:

| Scope | 1M | 8M |
|---|---:|---:|
| Combined value/validity encode + upload | 0.880 | 7.211 |
| Bitmap encoding | 0.604 | 4.844 |
| Value encoding | 0.265 | 2.321 |
| Checked completion | 1.632 | 14.246 |
| Readback API | 0.502 | 3.907 |

Checked completion includes queued device work and runtime waits; readback API timings also include runtime behavior. These are observed Host scopes, not pure GPU time or independently recoverable costs. Do not subtract their medians from Off latency or add overlapping scopes. Host/Off variation is preserved in analysis.json; it is not evidence of a negative instrumentation cost.

F6 should isolate **bulk bitmap encoding**, then **bounded state/completion/read scheduling** to amortize per-batch waits and tiny readbacks. Bitmap encoding (~4.84 ms at 8M) is a concrete CPU-side target; 96 tiny reads (~3.91 ms observed API scope) are a scheduling target. Keep actual backing accounting, the original caps, original-row error precedence, retained faults and cancellation/drain before measuring a new complete-query Off comparison. No CPU crossover is established yet.

## Validation and reproducibility

The capture-integrated implementation passed **233 all-feature release tests across 40 suites**, zero failures/ignored, plus **42 Python tests** and strict feature/static checks. After timeline integration, **103 affected release tests across ten suites** pass (not an additional disjoint test total), plus strict all-target Clippy/rustdoc, SQL-only all-target, isolated clean no-runtime all-target, fmt and locked release build. Capture and tracing off/on tests compare both reduction modes, exact values/device counts, a real two-launch 513-row query, bounded spans, complete seals and drain. Enabled tracing correctness does not establish its performance overhead.

The [public evidence](sql-integer-multirow-timeline-2026-12-06/) includes [process summaries](sql-integer-multirow-timeline-2026-12-06/same-binary/process-summary.csv), [all samples](sql-integer-multirow-timeline-2026-12-06/same-binary/samples.csv), [tables](sql-integer-multirow-timeline-2026-12-06/same-binary/tables.json), [analysis](sql-integer-multirow-timeline-2026-12-06/analysis.json), build identity, disabled-diagnostic proof and SHA256SUMS. The archive contains commands, raw CSV/stdout/stderr, exact source tar, frozen scripts, CLI checks, environment, thermal records, validation logs and smoke. Relocating the archive exactly regenerates both tables and analysis and verifies all source/test hashes and the post-sampling executable hash. The [independent raw-sample audit](sql-integer-multirow-timeline-2026-12-06/independent-audit.json) exactly reproduces both tables and formal analysis, verifies modes/counters and enumerates every positive paired regression, with zero failures.

Archive SHA-256: `449ddcde2cee398248d5746372a2f404b56790a6da0e19bafe6c6513c45372d9`.
