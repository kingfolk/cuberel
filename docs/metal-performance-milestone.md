# P1: bounded Metal integer-aggregate performance closure

Status: F1–F6 merged. **F7 CPU gate met on 2026-12-06** for the frozen R1a +
parallel-encoding candidate `455798b`; see the
[F7 acceptance report](benchmarks/sql-f7-acceptance.md). Merged in #78/#79 (main `c0e2d3a`,
which also raises the parallel-encode threshold); a small 1M CPU confirmation on merged
main still meets both gate checks. Post-F7, the idle signal-only flush skip (#81),
shared Arrow value upload (R2) and an explicit opt-in extended aggregate window
screen faster; a screening-level same-binary CPU comparison puts the two primary
fixtures at 0.63x / 0.57x of CPU (see the
[post-F7 batch report](benchmarks/sql-r2-window.md)). That is not a re-run of the
F7 protocol. Current product baseline is merged main
`c0e2d3a`; the pre-F7 F6 baseline `1b50bb1f188af8c571b4914e9f0c03b09fb82b7c` is
described in the [F6 final confirmation](benchmarks/sql-f6-integration.md).
The [consolidated diagnosis and next-stage plan](metal-performance-next-stage.md)
starts with current Windowed attribution (R0), then evidence-gated runtime/input,
reduction and bounded-pipeline candidates (R1–R4). These are plans, not delivered
features or measured gains. F7 and the original CPU-win gate remain unchanged.
This follows M4 and does not renumber the separate M5 relational plan.

## Objective and evidence

For the existing synthetic nullable-I32 filter/global-aggregate fixtures, make
ordinary host-input SQL faster than matched DataFusion CPU on both 1,048,576 and
8,388,608 rows, while retaining the production semantic/resource/lifecycle
contracts. Use the [M1 feasibility study](benchmarks/metal-ceiling-2026-12-01/README.zh-CN.md)
as evidence that a faster algorithm/execution path exists, not as product
acceptance: its native bridge bypasses production admission and cancellation.

At the original feasibility baseline (`5947c40`, product Rust matches
`ffabee4`), same-study stock/CPU times were 8.337/3.412 ms at 1M and 56.451/22.306 ms
at 8M. The <=1M-block feasibility prototype reaches 1.470/5.763 ms, including
per-query input copies and SQL planning. Four-thread NEON still wins the raw
simple-aggregate comparison; GPU superiority over optimized CPU is not assumed.

## Feature stack

Each implementation layer contains its independent correctness/resource tests.
Evidence layers compare immutable parent/candidate binaries; no inferred saving
from subtracting separate profiler medians substitutes for a complete query.

| Feature | Reviewable delivery | Dependencies / gate |
|---|---|---|
| F1 | Freeze feasibility evidence, scope and acceptance contracts | Main 5947c40; no product speedup claim |
| F2 | Direct aligned owned input construction | Preserve dense U32 ABI, native bits, exact lengths, pre-upload budgets and async ownership; remove intermediate byte Vec/alignment copy |
| F3 | Batched input submission with explicit backing/range ownership | F2; first audit shared-allocation identity, residency, retention/retirement, taint and limits; do not simply replace create calls with create_tensors |
| F4 | Compact bitmap / all-valid input representation | Versioned ABI and kernel identity, independent value/bitmap offsets, tails, input estimates and public compatibility; preserve existing dense inputs |
| F5 | Integer multi-row/SIMD aggregate reduction | F4 or independently demonstrated dense path; exact I64 low/high, shared counts, small partial/merge dispatch count; no change to F32 trees or checked effects |
| F6 | Bounded cross-batch staging and completion/state | Measured remaining bottleneck; explicit finite slots/window, backpressure, global state lifetime and final output only at EOF; no gate held while polling child |
| F7 | Final matched CPU/old-Metal/new-Metal acceptance | Selected implementation complete; report every control, failure, first sample, process range and actual supported scope |

F2, F3, F4 and F5 can each ship only with evidence for their own scope. The first
implementation stack is F1 -> F2 -> input A/B evidence. Subsequent layers follow
the dependency gates above; an unsafe or unsupported shortcut is not a feature.
No dependency upgrade or direct MSL/native bridge product path is presupposed.

## Fixed measurement and success criteria

Primary fixtures: aggregate 1M/256K and 8M/256K, threshold 50%, requested NULL
20%, one source chunk/partition, Batched readback. Controls: 1M/64K aggregate,
1M/256K aggregate without NULLs, 64K/64K full projection. Keep host 256 MiB and
device 64 MiB logical caps; default placement/batch policy/readback are unchanged.
Use the existing v1 manifest/harness/oracle and profiling Off for recommendations.

Before each A/B freeze a scoped contract, exact source and locked binary hashes.
For final F7 acceptance, run five fresh-process repeats and thirty warm plus first;
counterbalance order and execute jobs sequentially after all builds/tests.
Routine attribution and optimization screening use the
[reduced benchmark policy](metal-performance-next-stage.md#6-精简-benchmark-的默认规则):
one 8M fixture first, then only affected cases; no full matrix per task or PR.
This scopes future exploration without changing the frozen F2–F6 protocols or F7 gate.
Retain all regressions/outliers/failures. Report per-process nearest-rank p50/p95,
then process summaries, paired p50 changes and ranges. Host/Device diagnostics
are separate observations, not faster implementation variants.

The milestone CPU-win gate requires **both primary cases** to have candidate
whole-query warm p50 at least 10% lower than matched CPU in every paired process
repeat, with no overlapping CPU/candidate process-p50 ranges. This is an
engineering guard above observed variation, not a statistical confidence claim.
No first-query/cold-start or general-SQL win is implied. Show the CPU-favorable
controls even if they fail; retain explicit placement rather than install an
unmeasured automatic threshold.

An individual optimization may be useful without passing the milestone gate.
Record F7 as unmet if the final production implementation does not meet it.
No feature count, smaller profiler scope or prototype result can mark P1 complete.

## Required invariants

- Exact SQL results/schema/metadata, NULL vs zero/empty identities, CountStar vs
  Count(expr), widening I32 sum and existing total-input bounds.
- Preserve checked-effect/error order; unsupported F32/shape/type remains on its
  current path. No replay or CPU retry after consuming device input.
- Admission precedes allocation/upload. Count pending input, state, staging,
  outputs and retained owners conservatively; no hidden cap increase or unbounded
  collection. Distinguish logical bytes, shared backing capacity and runtime cache.
- Immutable input ownership outlives queued work; no borrowed import or pointer
  cache. Reuse a staging slot only after its reads complete.
- Cancellation stops future input; in-flight resources survive drain. Keep sticky
  fault/poison, child-error propagation and shared-resource reuse/isolation.
- Exact CPU/native Metal tests, empty/tail/slice/extreme-I32 cases, multiple
  batches/partitions, failures/budgets/cancel and SQL-only/no-runtime builds.
  Finish appropriate strict Clippy, rustdoc, fmt and diff checks before sampling.

## F2 predeclared experiment

Use the existing five-case `benchmarks/sql-owned-input.json` matrix against the
current bitmap baseline. Only owned input construction changes: dense layout,
plane order, logical upload/allocation/read/launch counts, estimates, kernel IDs
and defaults must match. Each plane is still submitted before preparing the next.
The hypothesis is fewer host allocations/copies and a possible full-query gain;
no CPU win or fixed percentage is predicted. Host value/validity encode and
runtime-upload scopes retain their meaning, but aligned construction moves into
encoding; do not compare isolated historical scopes as identical work.

## F3 known prerequisite

The pinned `Client::create_tensors` coallocates subviews sharing one managed
binding ID. Current result/selection residency and retirement paths deduplicate
by that ID, while their byte values use view lengths. A mechanical switch could
under-report retained input or retire sibling views incorrectly. F3 must first
make the backing/range/lifetime contract explicit and prove compatible budgets,
retirement and failure behavior, or use a separately verified runtime API with
independent allocations. This dependency is not waived for lower launch counts.

## 2026-12-01 F2 implementation and evaluation

Local F1 `7c889ce` -> F2 `1198efa` -> evaluation layer. F2 passes 192 actual
CPU/native Metal all-feature release tests and the documented feature/static
checks. The [matched evaluation](benchmarks/sql-aligned-input.md) verifies 125
processes / 3,875 samples: paired warm p50 changes -13.3%/-13.6% at 1M/8M.
Candidate remains 2.12x/2.22x CPU time. Primary first queries are slower and
projection paired p95 varies; retain both. F3 backing/range contract is next;
no batching/bitmap/SIMD/cross-batch-state feature is implied by F2 completion.

## 2026-12-01 F3 implementation and evaluation

Backing/range foundation `e1c7851` -> explicit Batched upload `e8f292d` -> frozen
comparison `6ec483c`. The [F3 evaluation](benchmarks/sql-batched-input.md) retains
375 formal processes / 11,625 samples and 50 smoke processes / 150 samples.
Immutable-F2 paired warm p50 improves 3.5%/5.3% at 1M/8M; the same-binary mode
follow-up improves 6.5%/3.6%. Candidate remains about 2.06x/2.14x CPU time in the
F2 study, and first/p95 regressions remain. Separate stays default; Batched is
explicit on pinned CPU/native Metal. 204 release tests and feature/static checks
pass. F3 is accepted within that scope; F4 compact inputs/F5 reduction remain
next, and P1 F7/CPU-win is unmet.


## 2026-12-05 F4 implementation and evaluation

ABI `8f9c332` -> compact transport `c1cf603` -> frozen experiments `1436d5a`.
The [F4 evaluation](benchmarks/sql-compact-validity.md) retains three predeclared
studies: 375 formal processes / 11,625 samples and 75 smoke processes / 225 samples.
F3-to-Compact paired warm p50 improves 26.7%/30.5% at 1M/8M; same-binary
Dense/Compact improves 29.1%/28.3%. Candidate remains 1.47x/1.60x CPU in the F3
study and 1.40x/1.64x in the same-binary study. Dense-control variation and every
warm/first/p95 regression are retained. Nullable payload falls 16→8.25 MiB /
128→66 MiB, with exact estimates/caps and unchanged launch/readback counts.
220 release tests, 29 Python tests and feature/static checks pass. Dense validity
and Separate upload remain defaults; Compact/Batched is explicit. F4 is accepted
within this scope; F5 integer multi-row/SIMD reduction is next, with 44/352
launches and 12/96 readback calls remaining. P1 F7/CPU-win is still unmet.


## 2026-12-05 F5 implementation and evaluation

Implementation `5c26c3e`, frozen build `7b226ae`, sampling harness `bf062eb`.
The [F5 evaluation](benchmarks/sql-integer-multirow.md) retains 375 formal
processes / 11,625 samples, 75 accepted smoke processes / 225 samples and a
separate five-process / 15-sample rejected harness-diagnostic cohort. Eight rows
per lane, shared validity counts and grouped merges reduce 256K-batch partial
state 183,084→12,312 bytes and kernel launches 11→2 (1M44→8; 8M352→64).
F4-to-MultiRow paired warm p50 improves 20.9%/22.8%; same-binary improves
18.3%/22.2%. Candidate still takes 1.14x/1.24x CPU time in the F4 comparison,
1.18x/1.22x in same-binary. Both CPU-win gates remain unmet. Projection/dormant
controls show no stable gain; first/p95 regressions are retained.

225 release tests, 42 Python tests and feature/static checks pass. Pairwise,
Dense and Separate remain defaults; MultiRow is explicit for eligible fused
integer-state plans. F32 reduction trees stay unchanged; no subgroup/native I64
capability is required. F5's portable multi-row implementation is accepted;
F6 should target bounded completion/state/read scheduling and measured input
encoding costs, retaining 256 MiB/64 MiB caps, exact accounting and cancellation.
Readback is still 12/96 calls for 144/1,152 bytes at 1M/8M. P1 F7 remains unmet.


## 2026-12-06 F5 final integration replication

Remote main advanced to visualization `ca94276` before publication. F5 integrated
it at `047f2a3`; frozen combined source is `e2abc6a`, against an independently
rebuilt `ca94276` baseline. The [final replication](benchmarks/sql-integer-multirow-integrated.md)
keeps all original evidence and adds 375 processes / 11,625 samples plus 75 smoke
processes / 225 samples. Aggregate paired warm p50 improves 21.9%/26.9% against
new main and 22.7%/25.8% same-binary at 1M/8M. Candidate remains 1.17x/1.22x CPU
against main, 1.14x/1.23x same-binary; both candidate-faster gates remain unmet.
The dormant projection control's +2.5% paired p50 and all first/p95 regressions
are retained. No original and replication timings are pooled.

233 release tests across 40 suites, 42 Python tests and strict feature/static
checks pass on the combined tree. MultiRow capture/export is tested against
disabled capture with identical results/device counters; all 360 recorded Metal
plans in performance studies/smokes report capture limit zero. Both binaries and
all baseline/candidate source and test hashes match after sampling and relocation.
Defaults stay Pairwise/Dense/Separate. F6 should first test bulk bitmap encoding
and bounded completion/state/read scheduling: 8M still spends observed Host
scopes of ~4.84 ms encoding bitmaps and ~3.92 ms in 96 tiny readback calls, while
checked completion remains a mixed queue/work scope. P1 F7 is still unmet.


## 2026-12-06 F5 timeline confirmation and stack completion

F5 integrates already-merged timeline main `6920ce4`; frozen confirmation source
`aa21ffb` preserves seven core kernel/ABI/encoding files byte-for-byte from the
prior capture cohort. The [final same-binary confirmation](benchmarks/sql-integer-multirow-timeline.md)
adds 125 formal processes / 3,875 samples and 25 smoke / 75 samples. At 1M/8M,
paired warm p50 improves 19.7%/24.1%, but candidate takes 1.17x/1.26x CPU time.
Both CPU checks remain false. Projection paired p95 +20.6% and all regressions
remain visible. Three cohorts stay versioned and are never pooled.

Prior full 233-release/40-suite and 42-Python validation is retained; latest
timeline integration passes 103 affected release tests/ten suites and strict
feature/static checks. All 79 source/39 integration-test hashes, identical-binary
identity and all 120 capture/timeline-disabled Metal plans verify after sampling
and archive relocation. Pairwise/Dense/Separate stay default. F1–F5 implementation
is complete; F6 bulk bitmap encoding and bounded completion/read scheduling is
next. P1/F7 CPU acceptance remains unmet.


## 2026-12-06 F6 implementation and evaluation

Bitmap `f3b26b2` → two-request completion `5518577` → frozen studies `6c1e674`.
The [F6 evaluation](benchmarks/sql-f6.md) retains three independent studies:
375 formal processes / 11,625 samples and 75 smoke / 225, plus ten CLI checks.
Bitmap paired warm p50 improves 8.2%/11.4% at 1M/8M; completion against frozen
bitmap improves 6.1%/7.6%, and same-binary PerBatch/Windowed improves 7.0%/8.0%.
Do not add gains across cohorts. Final same-binary medians are 3.554/22.680 ms,
CPU3.708/23.278 (0.96x/0.97x). Primary1M is faster in all five repeats but below
10% guard; 8M is faster only3/5 and has overlapping ranges. CPU acceptance is unmet.

Read calls12→2/96→16, descriptors/bytes and 8/64launches unchanged. Two original
requests are conservatively admitted; device peak2,175,000→4,350,000 B; host
peak126,118,680/186,673,944 B remains within original256MiB/64MiB caps. Default
PerBatch/Pairwise/Dense/Separate and Scalar readback stay. Bitmap242release/40suites,
final257release/41suites,50Python and strict feature/static checks pass; totals
overlap. CPU/nativeMetal error/lifetime/cap/trace tests and all frozen identities,
raw work/modes and relocated tables verify. Every regression/outlier is retained.

F6 is implemented within this fixed two-request scope. P1/F7 is still unmet.
Next investigate current Windowed checked-completion/runtime waits and input
encoding, preserving caps/lifetimes; observed scope medians cannot be subtracted
into guaranteed savings or called pure GPU/driver time.


## 2026-12-06 F6 final diagnostic integration confirmation

Already-merged source-function/UI main0402f4b is integrated; frozen source116d17f
adapts F6 trace APIs with actual file/function/operation assertions. Seven core
kernel/ABI/bitmap/input files match prior F6 byte-for-byte. The [final confirmation](benchmarks/sql-f6-integration.md)
adds125formal processes/3875samples,25smoke/75samples and10CLIchecks, preserving
all three original cohorts. Total coverage500formal/15500samples,100smoke/300,
20CLI; timings are never pooled or selected.

Latest same-binary Windowed paired warm p50 improves6.2%/3.9% at1M/8M,
but candidate3.613/23.888ms versus CPU3.640/22.964ms is0.993x/1.040x.
Primary is faster CPU only3/5;8M is slower all5. Both stable CPU gate components
fail for both fixtures. Earlier0.96x/0.97x medians remain source-versioned evidence.
No controls/outliers are removed; source-file identity does not prove timing equality.

Prior full257release/41suites and50Python checks are retained; latest149affected
release/15suites and strict feature/static checks pass.82source/40test and binary
hashes, all120disabled-capture/timeline plans and relocated tables/analysis verify.
Window accounting/defaults/caps remain unchanged. F6's fixed two-request delivery
is complete within that scope; P1/F7 stable CPU acceptance is still unmet. Current
Windowed checked completion/runtime waits and input encoding require attribution
before further changes, rather than relying on read-call counts alone.
