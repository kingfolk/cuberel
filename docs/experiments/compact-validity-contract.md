# P1-F4 predeclared experiment

Freeze before performance sampling, 2026-12-01. F3 main is `f854efb`;
its immutable executable is source `6ec483c` (product implementation `e8f292d`),
SHA-256 `2399ca97f988054428fad121c34621fbe5b354cd132ae32f277baad32737ff42`.
The pinned CubeCL/Arrow/DataFusion dependencies, runtime settings and caps stay.

## Scope and studies

See [input representation](../design/compact-validity-input.md) and
[ABI contract](../design/compact-validity-abi.md). InputValidityMode::Dense remains default;
Compact is explicit. Output/schema/results, NULL/effects/F32 reduction policy,
batch policy, placement, readback and completion/drain are unchanged. Physical
input validity and its kernel identity intentionally change only in Compact.

Use `benchmarks/sql-compact-validity.json` for three studies, each with five
fresh-process repeats, first + 30 warm samples and CPU plus both Metal Off/Host:

1. Immutable F3, explicit Batched upload / default Dense validity versus candidate
   Batched / explicit Dense: dormant refactor/instrumentation control.
2. Immutable F3 Batched / Dense versus candidate Batched / Compact.
3. Identical candidate executable: Batched / default Dense versus Batched /
   explicit Compact: isolate validity from source/instrumentation changes.

All three are declared before any performance samples. The source and binary
hashes are frozen after correctness/static checks. Complete every build/test
first; then run processes sequentially using existing rotated/reversed order.
Keep fixed fixtures, 256 MiB host / 64 MiB device caps, Batched aggregate readback,
threshold 50%, NULL 20% except the no-NULL control, one nonempty source chunk and
one partition. Keep the fixture's explicit empty batches. Caches are not cleared;
record first/p95, all process ranges and every outlier/regression.

## Exact workload and resource checks

This protocol accepts only full rectangular aligned batches, source chunks and
partitions equal to one, positive rows, batch sizes divisible by 65536, NULL
0/20 and threshold 50. It compares the existing aggregate and projection fixture.
Independent Rust tests cover arbitrary offsets, padded/tail/empty inputs,
multipart execution, failure, budgets and cancellation outside this restriction.

Let R=total rows, B=batch rows, N=R/B and C=2 for aggregate or 3 for projection.
Dense F3 uploads 8RC bytes and 2CN plane descriptors using N create calls and N
input backings. With NULL 20, Compact uploads 4RC + 2N*ceil(B/32)*4 bytes and
(C+2)N descriptors; the two bitmap planes belong to x/y, while projection id is
all-valid. With NULL 0 it uploads 4RC bytes and CN descriptors. Call counts and
allocation counts stay equal because both sides use Batched. The empty fixture
batch contributes no upload/launch, while request counters retain it.

Each fixed plane size is runtime-aligned. Allocation bytes MUST decrease by the
exact saved input payload; max-request and peak device bytes MUST decrease by
that saving / N. Peak logical host bytes and both caps MUST stay equal. Dense
control MUST match every old count/byte/budget field. No hidden source columns,
rebatching, cached results or lowered non-input estimates are accepted.

Host value-encode bytes MUST stay 4RC. Dense validity-encode bytes are 4RC;
Compact validity-encode bytes equal only its packed bitmap bytes (zero for
all-valid). Dense Arrow expansion is 8R bytes when NULLs exist, zero otherwise;
Compact expansion bytes and its expansion timing scope MUST be zero. Other
profile byte/graph counts, readback calls/bytes/descriptors, kernel launches,
count reads, input/completed/fused/unfused requests and results MUST match.
Missing/malformed required metrics fail; no optional blank becomes measured zero.

The immutable F3 binary lacks a validity-mode CSV column; its pinned hash fixes
Dense semantics. Any baseline column that is present MUST report Dense. Both
upload-mode columns MUST report Batched; candidate validity MUST match the flag.
The offline validator reconstructs these exact commands and counter formulas.
Prior protocols retain their archived runners and no-mode behavior.

## Analysis and acceptance

Use whole-query profiling Off nearest-rank p50/p95 within each process, then
median/range across five and paired per-repeat changes. Host scopes are separate
diagnostics; summing different scope medians does not reconstruct query latency
or shader execution. Report the dormant control and same-binary study alongside
the F3 comparison, without selecting a preferred cohort after seeing results.

No percentage or CPU win is assumed. A smaller payload alone is not acceptance.
P1 requires both primary cases to beat matched CPU by >=10% in every paired
repeat with disjoint favorable p50 ranges. Leave F7/CPU-win unmet unless that
whole-query gate passes; retain explicit placement and defaults either way.
