# Owned input transport evaluation: 2026-11-30

Consuming encoded input vectors through the runtime's owned Bytes API reduces
complete-query latency in the predeclared aggregate fixtures. Median paired
process-p50 reductions are **22.9% for 1M/256K** and **24.9% for 8M/256K**.
Every aggregate repeat is faster; projection has a smaller effect and one nearly
unchanged/slower pair. DataFusion CPU remains faster in all five cases.

## Change and identity

[Implementation PR #46](https://github.com/kingfolk/cuberel/pull/46) replaces
`create_from_slice(&encoded_vec)` with
`create(Bytes::from_bytes_vec(encoded_vec))` for values, validity and validated
compact masks. It removes two explicit client Vec clones. Aligned Bytes
construction still copies when required, and the backend retains its existing
write, synchronization and error checks. This is owned transport, not zero-copy
Arrow import. No kernel, ABI, dependency, placement or default-policy change.

The candidate is `fe02db3a6ff21a2792adbdfd91f20229f7a22f4b`, based on merged main
`f19c596`. The preserved baseline binary was built from `9fb65ef`; a verified empty
product-source/examples/Cargo diff proves equivalence to `f19c596`. The archive
contains hashes of all 59 baseline source files, candidate source hashes, locked
dependencies and both binaries. CubeCL remains pinned at `5037c063`, DataFusion
55.2.0, Arrow 59.2.0, Rust/Cargo 1.99, all-feature release builds on Apple M1 /
8-core GPU / 16 GiB / macOS 15.5. Rust 1.95 minimum was not independently tested.

Use the [predeclared contract](../sql-owned-input-experiment.md) and
[manifest](../../../benchmarks/sql-owned-input.json). The five fixtures use threshold
50%, one source chunk/partition, explicit Batched readback, 256 MiB host / 64 MiB
device logical caps. Requested NULLs are 20% except the named no-NULL control.
Five process repeats, 30 warm queries plus first, rotate CPU, baseline/candidate
Off and baseline/candidate Host. Even repeats reverse the order before rotation,
so both Off and Host compare baseline-first three times and candidate-first twice.

All builds/tests finished before sampling. **125 sequential fresh processes /
3,875 samples** passed independent exact-result/schema/NULL/placement/resource
checks and cross-variant work invariants. No other agent device work ran. Caches
were not cleared; external desktop activity and CPU/GPU clock states were not
controlled. OS thermal/performance reports and original variation are retained.

## Complete-query results

Times in ms are medians of five **per-process nearest-rank warm p50s**. Percentage
is the median of **five paired per-repeat percentage changes**, computed before
summarizing; it is not the ratio of the two displayed medians. Negative means
less elapsed time. Query time includes session/SQL/plan preparation, completed
execution/merge and Arrow output construction. Fixture/oracle creation, runtime
initialization, validation and output destruction are excluded.

| Case | CPU | Baseline Off | Owned-input Off | Paired change | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.935 | 14.992 | 11.389 | -22.9% | -29.1% to -8.0% |
| 8M / 256K | 24.133 | 104.231 | 77.633 | -24.9% | -28.3% to -15.7% |
| 1M / 64K | 3.505 | 19.018 | 17.571 | -7.6% | -8.1% to -5.8% |
| 1M / 256K, no NULL | 2.162 | 8.877 | 6.944 | -22.1% | -22.7% to -20.2% |
| 64K / 64K projection | 0.564 | 2.326 | 2.215 | -4.5% | -9.0% to +0.1% |

All 20 aggregate pairs improve. Projection improves in four of five pairs; the
remaining pair is 2.296 versus 2.298 ms (+0.09%). This is a modest observed effect,
not evidence of a guaranteed projection speedup. No sample is excluded or replaced.

| Case | Baseline process-p50 range | Candidate range | Baseline median process p95 | Candidate median process p95 |
|---|---:|---:|---:|---:|
| 1M / 256K | 14.245–15.308 | 10.853–13.107 | 16.894 | 13.267 |
| 8M / 256K | 103.062–104.576 | 75.025–87.873 | 109.093 | 82.508 |
| 1M / 64K | 18.691–19.226 | 17.554–17.664 | 19.319 | 17.930 |
| no NULL | 8.814–8.923 | 6.894–7.030 | 9.317 | 7.190 |
| projection | 2.280–2.385 | 2.169–2.298 | 2.526 | 2.426 |

The slower candidate primary repeat (13.107 ms) and scale repeat (87.873 ms)
remain included. P95 is an observed nearest-rank statistic from 30 warm queries,
not a tail-latency confidence bound. First queries are preserved separately;
median baseline/candidate first times are 143.739/129.411, 223.261/191.441,
129.013/123.774, 119.121/116.264 and 79.950/80.344 ms respectively. They include
execution-time cold work and do not establish a cold driver/disk cache.

Candidate/CPU median ratios remain approximately **2.89x, 3.22x, 5.01x, 3.21x,
3.93x**. These compare the fixed single-partition CPU configuration, not every
possible tuned CPU plan. The M4 CPU-win gate remains unmet.

## Host mechanism and remaining costs

The table uses the same process hierarchy, but from per-query **Host-mode**
metrics, in ms. Parent/subscopes overlap; do not add/subtract separate medians to
predict complete-query savings. The input-creation scope formerly wrapped
`create_from_slice`; now it wraps aligned Bytes construction plus `create`.
Both include allocation/queue work and are not physical transfer counters.

| Case | Baseline input creation | Owned input creation | Baseline NULL expansion | Candidate NULL expansion | Baseline checked completion | Candidate checked completion |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 3.545 | 1.092 | 2.831 | 2.883 | 4.048 | 3.809 |
| 8M / 256K | 28.053 | 8.090 | 22.428 | 22.630 | 32.560 | 24.921 |
| 1M / 64K | 2.048 | 0.623 | 2.767 | 2.821 | 7.681 | 7.525 |
| no NULL | 2.554 | 0.939 | 0.000 | 0.000 | 3.570 | 3.419 |
| projection | 0.178 | 0.079 | 0.176 | 0.174 | 0.710 | 0.674 |

Input-creation observations are consistent with eliminating redundant client
allocation/copying. NULL expansion was deliberately not optimized. Completion,
read and submit observations can also shift because of scheduling, cache and
allocation effects, despite unchanged API/launch counts. They do not demonstrate
a separately optimized synchronization primitive or faster shader execution.
This study collects no native GPU/per-kernel timestamps.

| Case | Baseline Off / Host | Candidate Off / Host |
|---|---:|---:|
| 1M / 256K | 14.992 / 14.713 | 11.389 / 11.766 |
| 8M / 256K | 104.231 / 104.180 | 77.633 / 76.758 |
| 1M / 64K | 19.018 / 19.244 | 17.571 / 17.493 |
| no NULL | 8.877 / 8.839 | 6.944 / 7.066 |
| projection | 2.326 / 2.359 | 2.215 / 2.198 |

Modes remain separate. Faster Host samples are perturbation/variation, not an
optimization claim. Only matched Off results support the end-to-end improvement.

## Unchanged counted work and correctness

Every first and warm sample has identical logical work between baseline/candidate
and Off/Host, including upload/read payloads and descriptors, allocations,
launches, count reads, request/fusion counts and output rows. Host encoding bytes
and graph-stage counters also match. The binaries check independent exact values,
aliases/schema/NULLs and actual placement; output release drains reservations and
all logical limits hold. Runtime internal caches and host staging are outside
adapter logical memory counters, so these are not RSS or physical peak claims.

| Case | Nonempty aggregate requests | Input payload / calls | Launches | Read calls / descriptors | Logical allocations |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 4 | 16 MiB / 16 | 44 | 12 / 36 | 148 |
| 8M / 256K | 32 | 128 MiB / 128 | 352 | 96 / 288 | 1,184 |
| 1M / 64K | 16 | 16 MiB / 64 | 176 | 48 / 144 | 592 |
| no NULL | 4 | 16 MiB / 16 | 44 | 12 / 36 | 148 |
| projection | n/a | 1.5 MiB / 6 | 11 | 7 / 7 | 21 |

Each aggregate fixture also completes one empty request without uploading or
launching. Projection has two unfused completed requests and 26,214 output rows.
Logical allocation counters describe explicit device API allocations, not host
Vec allocations, so their unchanged values do not contradict fewer host copies.

Pinned-source analysis changes the nonempty input path from three client payload
copies plus one shared-storage copy to one aligned client copy plus the same
shared-storage copy. For 1M/256K this is 64 to 32 MiB of source-level copied
payload for the narrow runtime input path. It is not measured DRAM traffic,
includes neither encoding nor NULL expansion, and is not a zero-copy claim.

Validation passed: **185 all-feature release tests** on real CPU/native Metal,
strict all-target Clippy, no-feature and SQL-only all-target checks, strict
rustdoc, fmt/diff, **38 Python tests**, default SQL/DSL smoke (18 processes /
36 samples) and independent A/B tiny/empty/projection smoke (15 / 30). Raw-byte
regressions cover NaN payloads, signed zero, initialized NULL payloads, offsets,
queued snapshots surviving source mutation/drop, empty upload, budget rejection
and compact-mask ownership. No test substitutes CPU for Metal. Luna handled the
bounded regression and runner work; actual token usage is unavailable.

## Next bounded experiment

Optimize the measured Arrow NULL-to-dense-U32 expansion independently, retaining
its ABI, sliced offsets, all-NULL/empty behavior and admission semantics. It is
now a larger known host component than input creation in the NULL-bearing
aggregate cases. Completion remains a mixed interval; do not classify its entire
time as GPU execution or removable driver overhead.

Keep the [saved real workload candidates](../sql-workload-validation.md) for
future relational/string capability studies. This optimization introduces none
of those operators and does not change placement, batch policy or Scalar default
readback. Future comparisons should repeat the baseline/candidate crossover,
not reuse historical different-day medians as an implementation speedup proof.

## Reproduce and raw evidence

Run `scripts/sql_candidate_comparison.py` with the
[contract](../sql-owned-input-experiment.md), the two recorded binaries, baseline
identity and five-case manifest, using `--repeats 5 --warm 30 --include-host`.
Then run `scripts/validate_sql_comparison.py --out STUDY_DIR` to reconstruct every
command, revalidate raw outputs/work and regenerate the statistics exactly.
Relocated validation reproduced all 640 archived file hashes and the exact query
and Host statistics. Three controlled corruptions (exit status, command and
table values) were rejected without publishing a validation-success marker.
The validator and original companion scripts are included in the evidence
archive; run that archived set when future runner versions change.

The exact baseline/candidate binaries remain locally under ignored
`target/performance-baselines/sql-runtime-2026-11-29/` and
`target/performance-baselines/sql-owned-input-2026-11-29/`. The candidate was built
before the study's report date. Binaries are excluded from Git; hashes and build
identities are included. CSV mirrors normalize line endings without changing
parsed cells; raw process output and plans remain intact in the archive.

See [tables](sql-owned-input-2026-11-30/tables.json),
[process summaries](sql-owned-input-2026-11-30/process-summary.csv),
[all samples](sql-owned-input-2026-11-30/samples.csv),
[raw evidence](sql-owned-input-2026-11-30/evidence.tar.gz) and
[integrity manifest](sql-owned-input-2026-11-30/SHA256SUMS).
