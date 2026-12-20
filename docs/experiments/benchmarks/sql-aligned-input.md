# Direct aligned input evaluation: 2026-12-01

P1-F2 reduces complete-query warm p50 relative to its parent Metal path by
**13.3% at 1M/256K and 13.6% at 8M/256K**. All 25 paired process-p50 comparisons
improve, including no-NULL and projection controls. The candidate still takes
about **2.12x / 2.22x DataFusion CPU time** on the two primary cases; P1's CPU-win
gate remains **unmet**. This is an accepted input-transport feature, not milestone
completion, a new placement policy or a general SQL speedup.

## Source and frozen protocol

The [P1 plan](../metal-performance-milestone.md),
[input contract](../../design/aligned-input-transport.md) and
[five-case manifest](../../../benchmarks/sql-aligned-input.json) were frozen in
candidate commit `1198efaafb5a89093205889b8441b84db93d812f` before sampling.
Its parent is plan/evidence `7c889ce` on merged main `5947c40`; the parent's
product Rust/examples/Cargo match bitmap implementation `ac6411c` exactly.
The old and new inputs use the same pinned CubeCL `5037c063`, Arrow 59.2.0,
DataFusion 55.2.0 and dense U32 ABI.

Baseline SHA-256:
`4f8c8cfd978bb89e3ac877b141d0968f3fcc520fc9ce3308a2ceccbbbfce074c`.
Candidate SHA-256:
`0b2a3ae675179f825a44175a20d248650572957e5da4d2b43f11538bbebb0c3f`.
All 62 recorded product/example/Cargo file hashes and both binary hashes match
after sampling. Build: locked offline all-feature release, Rust/Cargo 1.99,
Apple M1 / 8-core GPU / 16 GB / macOS 15.5. Rust 1.95 minimum was not retested.

The candidate allocates final aligned owned Bytes directly and copies initialized
native values/validity into them. It removes the intermediate full-size byte Vec
and its subsequent alignment conversion. All-valid flags use a small native-word
block. Runtime create/write/sync/error paths, plane order, layouts, kernels,
logical estimates and defaults remain unchanged. This is one necessary host
copy followed by the existing backend copy, not zero-copy Arrow import.

Five fresh-process repeats, thirty warm plus first, counterbalance CPU,
parent/candidate Off and parent/candidate Host with the existing runner. Threshold
50%, requested NULL 20% except the control, one source chunk/partition, Batched
readback, 256 MiB host / 64 MiB device logical caps. All builds/tests finished
before sequential sampling; no other agent GPU jobs ran. Caches were not cleared.
OS thermal/performance reports record no warning, which does not establish fixed
clocks or temperature; desktop activity is uncontrolled.

**125 processes / 3,875 samples**, plus **25 processes / 75 smoke samples**, pass
exact values/schema/NULL/placement, cap/drain and cross-variant work checks.
No performance process, unfavorable sample or regression was excluded.

## Complete-query results

Milliseconds are medians of five per-process nearest-rank warm p50s. Query time
includes session/SQL/physical-plan preparation, completed execution/merge and
Arrow output construction; initialization, fixture/oracle construction,
validation and output destruction are excluded. Percentages below are medians
of the five paired per-repeat changes, not ratios of the displayed medians.

| Case | CPU | Parent Off | Candidate Off | Paired p50 change | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.376 | 8.347 | 7.171 | -13.3% | -16.0% to -11.3% |
| 8M / 256K | 22.380 | 57.693 | 49.667 | -13.6% | -17.2% to -11.5% |
| 1M / 64K | 3.396 | 14.351 | 13.223 | -9.3% | -10.2% to -7.8% |
| 1M / 256K, no NULL | 2.039 | 6.786 | 5.532 | -18.5% | -20.7% to -14.2% |
| 64K / 64K projection | 0.539 | 1.807 | 1.764 | -2.2% | -4.4% to -1.2% |

| Case | Parent process-p50 range | Candidate range | Parent/candidate median process p95 | Parent/candidate median first |
|---|---:|---:|---:|---:|
| 1M / 256K | 8.019–8.533 | 6.985–7.288 | 8.798 / 7.526 | 110.839 / 118.503 |
| 8M / 256K | 56.389–58.408 | 48.342–49.889 | 59.234 / 50.599 | 166.570 / 158.424 |
| 1M / 64K | 14.258–14.630 | 12.806–13.235 | 14.967 / 13.603 | 123.211 / 122.502 |
| 1M / 256K, no NULL | 6.465–6.949 | 5.510–5.545 | 7.081 / 5.919 | 117.256 / 115.892 |
| projection | 1.785–1.817 | 1.738–1.770 | 1.936 / 1.930 | 82.103 / 82.315 |

Primary paired first-query changes are **+5.0% (+0.1…+17.8%)**: all five
first observations are slower. This does not establish a cold-cache regression's
unique cause or a cold-start improvement. Projection's paired p95 change is
**+0.5% (-7.9…+12.7%)**, despite its favorable warm p50. Keep both counterexamples;
no broad latency/tail guarantee follows from this optimization. Thirty-sample
p95 is an observation, not a confidence bound.

## Input mechanism and profiling boundaries

Final aligned construction now occurs in value/validity encoding. Parent
runtime-upload includes alignment conversion; candidate runtime-upload includes
only the client creation/submission boundary. Their separate scope medians are
not identical work and cannot be subtracted as an isolated saving.

For a comparable combined input scope, sum value_encode + validity_encode +
runtime_upload **within each warm query first**, then take nearest-rank p50 per
process and median across five processes. These Host observations are ms:

| Case | Parent combined input | Candidate combined input | Parent/candidate checked completion |
|---|---:|---:|---:|
| 1M / 256K | 1.664 | 1.021 | 3.609 / 3.174 |
| 8M / 256K | 13.844 | 7.995 | 26.896 / 25.396 |
| 1M / 64K | 1.276 | 0.467 | 7.754 / 7.671 |
| no NULL | 1.276 | 0.867 | 3.555 / 2.922 |
| projection | 0.105 | 0.072 | 0.551 / 0.548 |

This supports the bounded input-path hypothesis. Input construction, server work,
queue and completion overlap; do not sum these medians to reconstruct query
latency or predict the next feature's gain. Checked completion remains mixed
host/device work, not isolated shader time. No new native per-kernel or physical
DRAM/allocation counters were collected.

Host-vs-Off overhead below is paired per repeat (median and range, percent),
parent / candidate. Negative differences are variation, not a profiler speedup.

| Case | Parent Host-vs-Off | Candidate Host-vs-Off |
|---|---:|---:|
| 1M / 256K | -0.2% (-0.5…+1.5%) | -3.0% (-4.2…+1.7%) |
| 8M / 256K | +0.4% (-4.7…+2.3%) | +0.6% (-0.9…+2.0%) |
| 1M / 64K | +0.1% (-1.4…+3.7%) | +1.6% (-0.3…+2.2%) |
| no NULL | +2.4% (-0.8…+6.4%) | +0.7% (-0.6…+2.7%) |
| projection | +1.0% (+0.7…+2.1%) | +0.7% (+0.0…+2.0%) |

All median perturbations stay within 5%, but the two parent no-NULL repeats near
6% are retained. Host components are diagnostic observations; use Off for the
implementation's performance recommendation.

## Work, resource and semantic invariants

Every first/warm parent/candidate Metal observation agrees on upload/readback
calls/bytes/descriptors, allocations/bytes, kernel launches, count reads,
input/completed/fused/unfused requests, output rows and Host byte/stage counters.
Primary still uploads 16 MiB in 16 calls; 8M 128 MiB in 128 calls; 1M/64K 16 MiB
in 64 calls; projection 1.5 MiB in 6 calls. No packing, residency or hidden
rebatching reduces work in this study. Existing logical peaks/admission/drain
checks pass, without increasing caps or lowering estimates for the optimization.

The new raw-byte tests independently cover exact native-endian payloads,
NaN/signed-zero/infinity bits, initialized NULL payloads, nonzero slices,
0/1/3/4/5/15/16/17/255/256/257/1025-row tails, allocation alignment and ownership
after source mutation/drop. Existing async snapshot/mask lifetime, pre-upload
budget rejection and CPU/native Metal query/error/cancellation suites also pass.

Validation: **192 all-feature release tests**, zero failures or ignored;
strict all-target Clippy; SQL-only all-target check; fresh-directory no-runtime
all-target check; strict all-feature rustdoc; fmt/diff. Four input tests are new.
The archive retains the initial Clippy style failure and final repaired result;
no semantic assertion was weakened. Existing unchanged Python harness results
are reused, not claimed as a new Python test run.

## Decision and next feature

Accept F2 as a measured warm input-path improvement. Keep P1 F7/CPU-win unmet,
explicit placement and the existing Scalar default. The supported SQL/capability
scope is unchanged. The feasibility bridge's 1.47/5.76 ms is not this candidate.

F3 next needs backing/range-safe batched input semantics. The pinned batched
allocator shares a managed binding ID among disjoint planes; existing residency
and retirement paths use coarser ID-based bookkeeping. Prove input ownership,
retained bytes, aliases/retirement, failure and budgets before changing writes.
Do not mechanically coallocate planes to reduce events. Later compact validity,
integer reduction and bounded cross-batch completion remain separate features
with their own production tests and matched complete-query evidence.

## Reproduce and evidence

```sh
python3 -B scripts/sql_candidate_comparison.py \
  --baseline BASELINE --candidate CANDIDATE \
  --baseline-identity BASELINE_IDENTITY --baseline-key candidate \
  --manifest benchmarks/sql-aligned-input.json \
  --out NEW_DIRECTORY --repeats 5 --warm 30 --include-host
```

Extract the evidence archive and run its frozen companion scripts:

```sh
python3 -B scripts/validate_sql_comparison.py --out .
python3 -B scripts/validate_sql_comparison.py --out smoke
python3 -B scripts/summarize_aligned.py --out .
shasum -a 256 -c SHA256SUMS
```

Relocated verification reproduces all **699 archived file hashes**, full/smoke
statistics and the nearest-rank combined-scope summaries exactly.
The Git CSV mirrors normalize only line endings; parsed cells are unchanged.
Original CSV bytes remain in the archive.
The archive binds raw stdout/stderr/plans/commands/exits, safe environment,
source/lock/build/binary identities, frozen source and scripts, validation logs,
thermal reports, all samples and exact derived tables. Binaries remain excluded
under ignored `target/performance-baselines/`; they are not needed for relocated
raw-data verification. Luna supplied bounded input tests and independent numeric checks; actual token
usage is unavailable.

See [tables](sql-aligned-input-2026-12-01/tables.json),
[process summaries](sql-aligned-input-2026-12-01/process-summary.csv),
[all samples](sql-aligned-input-2026-12-01/samples.csv),
[combined input](sql-aligned-input-2026-12-01/combined-input-host.json),
[profiling perturbation](sql-aligned-input-2026-12-01/host-overhead.json),
[raw evidence](sql-aligned-input-2026-12-01/evidence.tar.gz),
[archive verification](sql-aligned-input-2026-12-01/archive-verification.json) and
[integrity manifest](sql-aligned-input-2026-12-01/SHA256SUMS).
