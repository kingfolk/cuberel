# F6 final diagnostic integration confirmation

The integrated F6 implementation improves paired whole-query warm p50 **6.2% / 3.9%** versus PerBatch at 1M / 8M. It **does not establish a CPU win**: candidate medians are **3.613 / 23.888 ms**, matched DataFusion CPU **3.640 / 22.964 ms** (ratio **0.993x / 1.040x**). Primary 1M is faster in only **3/5** paired repeats, and 8M is slower in **all five**. Both 10%-faster/disjoint-range acceptance gates remain unmet. Default modes and placement stay unchanged.

## Version and scope

During the original F6 studies, main merged source-function diagnostics (#68) and frontend span explanations (#75), reaching `0402f4b5e3012a7acf8670788f74d7d686f89530`. F6 integrated only that already-merged source, adapted its request/thread/scope attribution API, and tested actual source file/function/operation identities. The bitmap algorithm, reduction/ABI, two-request scheduling and resource arithmetic are unchanged; seven core files match the prior F6 build byte-for-byte.

This follows the [predeclared one-time integration confirmation](../f6-integration-verification.md). The [original three F6 cohorts](sql-f6.md) and their more favorable median CPU observations remain fully preserved with their own source identities. No cohort is replaced, timing-selected or pooled. This final check is not an independently sufficient new CPU-win claim.

Frozen source **`116d17f3b9dbeb7d96edcbc3c3e6f93fca2eabe0`**; both Metal modes and CPU use the same executable, SHA-256 **`97638115ed3a9a2ed6027fc7971369b29d8c492fbc9047c880a73fda86e7b95e`**. Its **82 source / 40 integration-test hashes** match the archived source and checkout after sampling. See [identity](sql-f6-integration-2026-12-06/candidate-build-identity.json), including the seven unchanged kernel/ABI/bitmap/input files.

Apple M1 (8-core GPU), 16 GB, macOS15.5; CubeCL5037c063, Arrow59.2.0, DataFusion55.2.0, Rust/Cargo1.99, locked offline all-feature release. Minimum Rust1.95 was not retested. Exact versions/environment/UTC records are archived. CPU is the matched one-partition DataFusion plan, not every optimized or multithreaded CPU implementation.

Same original five fixtures: threshold50%, NULL20% except no-NULL, fixed source chunks/partitions and session batches; explicit MultiRow/Compact/Batched input and readback, original **256 MiB host / 64 MiB device caps**. Only completion mode switches PerBatch/Windowed. Rotated/reversed CPU/Metal Off/Host ordering, five fresh repeats, first+30warm, preceded by one-repeat/two-warm smoke and ten CLI boundary checks. Actual 100 formal+20smoke Metal plans prove capture limit zero and timeline disabled. Enabled diagnostics are correctness tests only.

**125 formal processes / 3,875 samples**, **25 smoke / 75 samples**, ten CLI checks all verify results/schema/NULL, modes, physical work, budgets and drain. Together with the preserved original cohorts: **500 formal processes / 15,500 samples**, **100 accepted smoke / 300 samples**, and **20 CLI checks**. Totals express coverage; they are not pooled statistics. Builds/tests ended before sequential timing runs, and no unfavorable sample was excluded or rerun. Clocks, caches, temperature and desktop activity remain uncontrolled; process and thermal records are retained.

Off full SQL latency determines performance conclusions. Timings include SQL/session/plan preparation, checked execution/merge and Arrow output; exclude fixture/oracle creation, device initialization, validation and output destruction. First means a fresh-process first query, not proof of a cold driver/cache. Milliseconds are medians of five per-process nearest-rank warm p50s; percentages are medians of paired changes, not ratios of cohort medians.

## Same-binary PerBatch → Windowed

| Case | CPU | PerBatch Off | Windowed Off | Paired p50 | Paired range | Windowed / CPU |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.640 | 3.853 | 3.613 | -6.2% | -7.9%…-3.8% | 0.993x |
| 8M / 256K | 22.964 | 24.950 | 23.888 | -3.9% | -5.5%…+0.7% | 1.040x |
| 1M / 64K | 3.640 | 9.715 | 7.462 | -20.6% | -32.4%…-15.8% | 2.050x |
| 1M / 256K, no NULL | 2.405 | 3.493 | 3.311 | -6.6% | -9.8%…+0.4% | 1.377x |
| 64K projection | 0.550 | 1.503 | 1.474 | +0.5% | -4.6%…+14.7% | 2.681x |

| Case | Parent p50 range | Candidate p50 range | Median p95 old / new | Paired p95 median (range) | Median first old / new | Paired first median (range) |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.809–3.868 | 3.548–3.702 | 4.882 / 4.664 | +0.2% (-16.3%…+11.2%) | 114.879 / 115.351 | +0.4% (-0.9%…+1.0%) |
| 8M / 256K | 23.910–25.048 | 23.572–24.084 | 25.468 / 24.842 | -2.7% (-7.5%…+1.9%) | 134.356 / 134.452 | +0.4% (-2.5%…+1.7%) |
| 1M / 64K | 8.859–10.816 | 7.235–7.981 | 11.766 / 9.285 | -18.5% (-27.7%…+2.1%) | 123.226 / 127.703 | +3.6% (-2.8%…+8.7%) |
| 1M / 256K, no NULL | 3.415–3.724 | 3.259–3.480 | 4.222 / 4.314 | +2.6% (-17.5%…+21.5%) | 110.104 / 109.706 | -0.8% (-38.3%…+2.9%) |
| 64K projection | 1.458–1.545 | 1.465–1.724 | 1.763 / 1.997 | +13.3% (-3.8%…+34.8%) | 88.481 / 85.961 | -0.5% (-7.5%…+4.0%) |

Positive Off regressions out of25paired observations per metric: warm p50 **5**, p95 **12**, first **12**. All individual values, controls and Host observations remain available.

## CPU gate and counterexamples

The gate requires candidate Off <=90% of paired CPU in every repeat, and max(candidate)<min(CPU), in both primary cases. Both checks are false for both primary fixtures here.

| Case | CPU p50 range | Candidate p50 range | Candidate faster than CPU | Per-repeat candidate / CPU |
|---|---:|---:|---:|---|
| 1M / 256K | 3.613–3.657 | 3.548–3.702 | 3/5 | 0.988x, 1.013x, 0.981x, 0.974x, 1.025x |
| 8M / 256K | 22.861–22.992 | 23.572–24.084 | 0/5 | 1.041x, 1.049x, 1.039x, 1.051x, 1.025x |

At 1M, repeats2/5 are slower than CPU (3.668/3.621 ms and3.702/3.613 ms). At 8M, even the fastest candidate repeat23.572 ms is slower than the slowest CPU22.993 ms. The 8M paired parent/candidate p50 also regresses+0.7% once. No-NULL paired p50 crosses zero; projection's unchanged path reaches+14.7% p50 and+13.3% median paired p95. The no-NULL CPU4.225 ms repeat is retained too; all controls' complete ranges remain visible.

The earlier source's0.96x/0.97x median CPU ratios therefore cannot be presented as a stable property of current integrated execution. The checks do not isolate whether observed variation comes from instrumentation source changes, process order, caches, clocks or desktop/runtime activity. Seven unchanged core files do not prove identical whole-query timing. Source-versioned observations and all unfavorable repeats are retained without causal overreach.

At current CPU medians, 10%-faster targets are about3.276/20.668 ms. Candidate median latency would need a further9.3%/13.5% reduction to reach those median targets, plus control of repeat variation. These are target distances, not savings inferred by subtracting Host scopes or a prediction that the gate will pass.

## Work, memory and remaining costs

The [window contract](../aggregate-window-contract.md) and [original measured accounting](sql-f6.md) still apply. At 1M/8M, launches remain8/64 and input/allocations are unchanged. Read API calls fall12→2/96→16 while descriptors/bytes remain36/144 and288/1152. Per-request device estimate2,175,000 B stays; two fully retained requests reserve4,350,000 B. Host peaks126,118,680/186,673,944 B stay within original caps. No batch coalescing, partial EOF output, unchecked state reuse, CPU fallback or hidden cap increase is introduced. Defaults remain Pairwise/Dense/Separate/PerBatch and Scalar readback.

Host medians of per-process warm p50 scopes (milliseconds):

| Scope | 1M PerBatch / Windowed | 8M PerBatch / Windowed |
|---|---:|---:|
| Bitmap encoding | 0.234 / 0.245 | 1.873 / 2.128 |
| Value encoding | 0.267 / 0.396 | 2.294 / 3.486 |
| Checked completion | 1.591 / 1.643 | 13.786 / 14.337 |
| Readback API | 0.516 / 0.094 | 3.795 / 0.756 |

Readback API time falls, but value-encoding scopes increase and checked completion remains the largest observed8M scope (~14.34 ms). These scopes mix runtime/queue/wait and may overlap other work; they are not pure GPU/driver time or independently recoverable costs. Scope medians cannot be added or subtracted from Off latency. Current Windowed runtime/queue/wait attribution and input construction are the next investigation targets. Device profiling retains PerBatch boundaries and is not a measurement of Windowed GPU time.

## Verification and evidence

Prior F6 source passed257all-feature release tests/41suites and50Python tests with strict checks. After this integration, **149 affected release tests/15suites** pass with zero failures/ignored, including CPU/native Metal, error/NULL/SUM/budgets/lifetimes, window capture/trace equality, actual source file/function/operation assertions, deferred child error and retained fault checks. Strict all-target Clippy/rustdoc, SQL-only all-target, isolated no-runtime all-target, fmt/diff and locked release build pass. Counts overlap and are not added.

The [public evidence](sql-f6-integration-2026-12-06/) preserves [all samples](sql-f6-integration-2026-12-06/same-binary/samples.csv), [process summaries](sql-f6-integration-2026-12-06/same-binary/process-summary.csv), [tables](sql-f6-integration-2026-12-06/same-binary/tables.json), [analysis](sql-f6-integration-2026-12-06/analysis.json), frozen identity, disabled-diagnostic proof and SHA256SUMS. The archive retains raw outputs/plans/exits/commands, source tar, frozen scripts, predeclared protocol, smoke/CLI, validation, thermal/process records. Relocation exactly regenerates both tables and analysis, verifies82/40source/test hashes and the executable after sampling, and records seven unchanged core files. The [independent raw-data audit](sql-f6-integration-2026-12-06/independent-audit.json) passes 144,433 checks with zero failures, reproducing all process statistics, tables, analysis, modes/counters, source identities and CPU gates, and retaining all unfavorable observations.

Archive SHA-256: `724bc95db0c783e655ad242ac57020d57a9022672d98eb24ea8efafe944199d1`.
