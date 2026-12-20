# P1-F3 batched input submission contract

Predeclared before performance sampling, 2026-12-01. Parent: merged F2 main
`96e7f9e` (product implementation `1198efa`). This stack builds on the explicit
[backing/view contract](../design/input-backing-ownership.md).

## Product boundary

`InputUploadMode::Separate` remains the default. Explicit `Batched` builds the
same owned dense value/U32-validity planes, then submits one `create_tensors`
call for each nonempty input batch. CPU and native Metal are supported on the
pinned CubeCL revision. No ABI, kernel identity, batch policy, logical result,
readback default, dependency or synchronization boundary changes.

A grouped backing includes every plane rounded to the runtime alignment, even
when only one view survives. Admission includes this entire backing before
encoding or device allocation; residency deduplicates the backing, completion
and retirement distinguish view ranges. Empty input allocates nothing. Invalid
geometry, overflow and the smaller runtime/isize/U32-address allocation limit
are rejected before submission. Payload bytes exclude padding; allocation and
input budget bytes include it. The metadata does not own a handle or pin memory.

`upload_calls` counts create API submissions; `upload_buffers()` counts submitted
plane descriptors. `allocation_calls` counts the one grouped backing request.
Both modes preserve snapshot ownership after host mutation/drop and carry queued
work and error witnesses to checked completion. Runtime-owned caching and hidden
allocator capacity remain outside explicit application accounting.

## Fixed studies

Run `benchmarks/sql-batched-input.json` twice: immutable F2 versus candidate
explicit Separate (dormant/default control), then immutable F2 versus candidate
explicit Batched. Each uses five fresh-process repeats, first plus 30 warm
samples, CPU and Metal profiling Off plus separate Host observations. Existing
order rotation/reversal and 256 MiB host / 64 MiB device shared caps remain.
Finish all builds/tests first; run every process sequentially without competing
build/device work. Keep every first sample, regression and outlier.

The immutable F2 executable is
`target/performance-baselines/sql-aligned-input-2026-12-01/candidate-sql-acceptance`,
SHA-256 `0b2a3ae675179f825a44175a20d248650572957e5da4d2b43f11538bbebb0c3f`.
The candidate and exact source/build identities are frozen before sampling.
No observed performance result is presumed. Separate without a CLI flag also
receives a correctness/counter smoke test.

## Accepted counter differences

All five fixtures have full, aligned batches and zero backing padding. Aggregate
uses four input planes per batch, projection six. Parent calls MUST equal
input batch count times planes. Batched calls MUST equal input batch count;
its descriptors MUST equal parent calls, and allocation calls MUST equal parent
allocation calls minus saved input calls. Separate calls/descriptors MUST match
parent calls. Mode fields MUST identify the requested transport.

Payload/allocation bytes, maximum per-request device budget, readback calls,
bytes/descriptors, launches, count reads, requests, outputs, fused/unfused counts
and Host profile byte/graph counts MUST match. Malformed/missing required metrics
MUST fail validation. Batched comparison rejects partial/multiple-source or
unaligned fixtures; independent Rust tests cover padded/tail/multipart cases.
Old protocols without an input-mode option retain their original equality checks.

## Reporting and gates

Use nearest-rank p50/p95 within each process, then median/range over five
processes and paired changes. Show CPU, parent and candidate whole-query Off
results; Host scopes explain observations and cannot replace end-to-end timing.
Report first samples and all controls. A lower API count alone does not establish
speedup. The milestone CPU-win gate remains unchanged: both primary fixtures
must beat CPU by at least 10% in every paired repeat without overlapping p50
ranges. This feature can finish while that gate remains unmet.
