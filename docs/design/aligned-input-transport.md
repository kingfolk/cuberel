# Direct aligned owned input planes

P1-F2 replaces the temporary byte Vec plus `Bytes::from_bytes_vec` alignment
copy with a final owned Bytes allocation. It keeps dense U32 input validity,
including all-ones planes; it does not import borrowed Arrow memory, pack
bitmaps, batch server writes or change kernels/default placement.

The pinned runtime defines maximum native alignment as `align_of::<u128>()`.
An empty `Vec<u128>` reserves ceil(payload_bytes/16) elements and transfers its
allocation to `Bytes::from_elems`. Bytes length starts at zero. Extending into
that reserved capacity copies only initialized native input bytes and sets the
exact logical length; unused tail capacity is never exposed or uploaded. This
uses the public ownership/extension API without a custom allocation controller.

I32/F32 input slices contain initialized payloads, including NULL rows, and have
no padding. Their byte view is borrowed only for the synchronous copy. F32 NaN
payloads, signed zero and infinities are preserved by transport; later query
operators retain their existing canonicalization semantics. Dense nullable
flags and validated compact masks copy their U32 native representation. All-valid
flags are filled from a small initialized U32 block, avoiding a full-size source
Vec. Empty batches still create no device inputs.

Values are submitted before constructing their validity, exactly as before.
Every queued write owns its Bytes independently of the caller; runtime
initialization, write/synchronization, failure propagation and allocation layout
are unchanged. Logical upload/allocation counts/bytes, estimates, binding/kernel
identities, readback/launch work and budget rejection order remain identical.
Small input allocations may retain up to 15 unused host bytes for alignment,
inside the unchanged conservative workspace estimate.

## Measurement scopes

`profile_value_encode_ns` and `profile_validity_encode_ns` now cover construction
of final aligned input planes. `profile_runtime_upload_ns` covers `client.create`
and its submission boundary; no alignment conversion remains inside it. The
existing byte counters have the same logical payload values. Historical scope
medians therefore cannot be subtracted as identical work or added to predict a
whole-query saving. Host parent scopes and complete-query Off samples remain the
comparison boundary.

## Frozen A/B protocol

Before measurement use `benchmarks/sql-aligned-input.json`, the five existing
1M/256K, 8M/256K, 1M/64K nullable aggregates, no-NULL aggregate and 64K full-output
projection. Fixed threshold 50%, one source chunk/partition, Batched readback,
256 MiB host / 64 MiB device logical caps, no changed defaults.

The baseline is the immutable bitmap binary recorded in
`target/performance-baselines/sql-bitmap-validity-2026-11-30/binaries.json`
(key `candidate`, SHA-256 `4f8c8cfd978bb89e3ac877b141d0968f3fcc520fc9ce3308a2ceccbbbfce074c`).
Its product code matches merged `5947c40`. Bind candidate source/lock/build/binary
hashes before sampling. Five independent process repeats, thirty warm plus
first, counterbalanced baseline/candidate and a CPU reference; preserve all
outliers/regressions. Reuse `scripts/sql_candidate_comparison.py` with
`--baseline-key candidate --include-host`. All builds/tests finish before the
sequential runs. Each sample must preserve exact oracle/schema/NULL, work/byte/
request/stage counts and complete resource drain. A failed process/invariant
rejects the run; do not mark it COMPLETE.

The hypothesis is fewer host allocations/copies and possible complete-query
improvement, with no assumed percentage or CPU win. Publish paired Off changes,
process p50 ranges, p95 and first observations plus Host scope changes/perturbation.
The [P1 milestone](../experiments/metal-performance-milestone.md) CPU-win gate remains separate.

The [matched evaluation](../experiments/benchmarks/sql-aligned-input.md) records warm p50 gains
of 13.3%/13.6% at 1M/8M, first/tail counterexamples and the remaining CPU gap.
