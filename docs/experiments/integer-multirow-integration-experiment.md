# P1-F5 integration replication: 2026-12-06

Before publication, remote main advanced from F4 `7c64dc0` to `ca94276` by
merging execution visualization (#66). F5's original immutable-cohort results
remain archived in `docs/experiments/benchmarks/sql-integer-multirow.md`. They measure their
frozen source, not the final combined tree. Do not replace or pool that cohort.

Integrate main while preserving both reduction-mode and capture diagnostics.
Revalidate the combined product, including MultiRow actual stage capture versus
disabled capture. Then freeze two executables from the canonical checkout:

- Baseline main `ca94276af71d40f3cadddc454b538045dbb21954`: visualization present,
  legacy Pairwise aggregate algorithm, explicit Batched/Compact input.
- Candidate: the integrated F5 source, with the same dependency versions and
  visualization disabled by default; explicit Pairwise or MultiRow preference.

This source rebuild and new cohort are required by concurrent integration, not
by the sign of any measured result. Keep the original cohort and all rejected
harness-diagnostic samples. No CPU/Metal percentage is predicted.

Reuse the exact five-case `benchmarks/sql-integer-multirow.json` definitions,
strict work/resource formulas, flags, 256 MiB/64 MiB logical caps and profiler
semantics from `integer-multirow-experiment.md`. Three new studies: integrated
baseline to candidate Pairwise control; baseline to candidate MultiRow; identical
candidate binary default Pairwise versus MultiRow. Both Metal sides always use
Batched uploads, Compact validity and Batched readback. Capture stays disabled
(stage_graph_capture_limit=0); this is not a visualization performance claim.

For each study use five fresh-process repeats, first plus 30 warm samples, CPU
and Metal Off/Host, existing rotated/reversed order: 125 processes / 3,875 samples,
375 / 11,625 total. Before formal sampling, run three one-repeat/two-warm smoke
studies and CLI boundary checks. All builds/tests must end first; run processes
sequentially. Retain first/p95/process ranges, every regression and every raw
command/output/status. No run is excluded or repeated to improve timings.

Both MultiRow studies must independently meet the original P1 candidate-Off vs
CPU gate before a bounded warm CPU-win claim: both primary fixtures >=10%
faster in every paired repeat, with disjoint favorable process-p50 ranges. All
controls and initial-study results remain visible. Keep explicit placement and
Pairwise/Dense/Separate defaults regardless of the new cohort's result.
