# Owned input experiment contract

This bounded optimization consumes the already-encoded input Vec with
`client.create(Bytes::from_bytes_vec(vec))`, replacing
`client.create_from_slice(&vec)`. The pinned runtime keeps the same layout,
allocation/initialization, stream write, synchronization and failure paths.
Two explicit client Vec clones disappear. The aligned Bytes constructor still
allocates/copies Vec<u8> when required; Metal still copies into shared storage.
This is not zero-copy Arrow import, packed validity, kernel fusion or residency.
The same path is used for a validated compact-mask upload.

## Correctness and resource contract

- Preserve native-endian I32/F32 bits, including initialized NULL payloads,
  signed zero and NaN payload bits at the transport boundary. Preserve dense
  U32 validity, including all-ones planes, offsets/slices and empty behavior.
- The encoded data is owned by Bytes and its queued server write. No caller
  borrow, raw-pointer import or shared mutable host buffer is introduced.
- Values are submitted before constructing validity exactly as before. The
  former encoding Vec is consumed/aligned and released before the next plane;
  the queued owned payload stays alive through the runtime write. Checked
  completion and error order remain unchanged.
- Keep logical upload/allocation counts/bytes, admission estimates, request
  shape, kernel IDs/ABI, launch/read counts, results and reservation drain.
  Runtime cache/staging/allocator memory remains outside adapter logical caps.
- Reject invalid masks and budget failures before any upload/allocation.
  The all-feature CPU/native Metal semantic/resource suites and focused raw-byte
  lifetime regressions must pass. No backend substitution or skipped Metal test.

`profile_runtime_upload_ns` continues to measure the input-creation boundary;
now it covers aligned Bytes construction plus `client.create`, while historical
reports measured `create_from_slice`. It is not a physical transfer counter.
Logical work counters do not count the removed internal host clones.

## Predeclared A/B study

Use `benchmarks/sql-owned-input.json`, fixed before sampling: 1M/256K and
8M/256K aggregate, 1M/64K aggregate, 1M/256K without NULLs, and 64K/64K full
projection output. Threshold 50%, requested NULL 20% except the named control,
one source chunk/partition, Batched readback, 256 MiB host / 64 MiB device caps.
Do not alter fixtures or discard unfavorable cases after seeing results.

Five fresh-process repeats and thirty warm queries plus first per process.
Rotate five variants: DataFusion CPU reference, baseline Metal Off, candidate
Metal Off, baseline Metal Host and candidate Metal Host. Reverse the order on even
repeats before rotating, so baseline comes first in three repeats and candidate
comes first in two for both modes. All runs are sequential
and follow completion of every build/test; no competing agent device work.
OS/driver caches are not cleared. This is 125 processes / 3,875 samples.

The preserved stock binary from the 2026-11-29 runtime baseline is eligible:
Cuberel `9fb65ef` and merged baseline `f19c596` have identical product Rust,
examples and Cargo source/lock. Verify that diff and the recorded baseline hash,
then bind the candidate's exact source, locked dependencies, build flags and
binary hash. Keep the binaries immutable during the run. Record toolchain,
hardware, safe runtime environment, commands, full plans and every sample.

For each case/repeat/sample require identical counted Metal work, including
read descriptors, input/completed/fused/unfused requests and output rows.
When Host metrics are available compare byte/stage counters too. CPU output rows
must match; CPU device metrics stay unavailable/zero as originally defined.
Each binary's harness independently checks exact values/schema/NULLs/placement,
resource caps and complete reservation drain. A nonzero exit, mismatched
identity/work or incomplete samples rejects the run and remains in raw evidence.

Report complete-query Off medians of the five process warm p50s, process p50
ranges, median process p95, first times and **paired per-repeat** percentage
changes. Do not pool samples or infer gains by subtracting profiling medians.
Use Host only to investigate the input-creation mechanism and report its
perturbation. A faster Host sample is not an end-to-end speedup claim.
The hypothesis is reduced input-creation cost with a complete-query benefit;
no fixed speedup or CPU win is assumed. Report regressions/variation explicitly,
including projection. Keep the default placement, batch policy and Scalar
readback unchanged regardless of the study result.

After this experiment, evaluate NULL expansion independently. The broader
[workload candidates](sql-workload-validation.md) are saved for later capability
and crossover studies and are not added to this experiment's SQL scope.

The [measured results and raw evidence](benchmarks/sql-owned-input.md) retain all
five cases, process variation and the remaining CPU gap.
