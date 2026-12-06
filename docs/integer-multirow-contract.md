# P1-F5 integer multi-row reduction contract

Base is F4 main `7c64dc0`. Pairwise remains default. Explicit
`AggregateReductionMode::MultiRow` accelerates eligible fused aggregate plans
whose reduction states are Count/MinI32/MaxI32/SumI64. Count arguments may have
any existing expression type; F32 MIN/MAX/SUM or mixed F32 reduction plans keep
the exact existing algorithm and identities. Unfused/selected reductions stay.
No SQL allow-list, placement, batch, readback or completion default changes.

## Fixed algorithm and safety

Eight coalesced rows per lane, physical cube size unchanged. Each block covers
8*cube_size rows, guarded independently for tails. First stage preserves original
row coordinates, predicate-before-argument activation, separate error planes
and checked completion order. Every in-range error word is initialized. No
plane/subgroup intrinsic or native I64 capability is assumed.

Identical merged expression roots share one valid-count state; predicate row
count has its own root-less group. Payloads remain independent; COUNT has no
unused payload. Each merge level reads/writes the entire grouped state in one
kernel. Per-lane accumulation and shared-memory pairs use exact U32 low/high
carry for widened I32 SUM. Every partial's mathematical sum fits I64 under the
existing row/input bounds. Counts partition at most U32 rows. All lanes reach
barriers; no out-of-range input is loaded.

Planner and accounting MUST use the same effective block coverage, state word
layout, levels and actual launch count. Check physical shared memory, input/
output binding limits, padded U32 coordinates and runtime grid before allocation.
All private planes are retained until checked completion; final shared count
handles may alias only read-only result entries. Completion/poison/cancellation,
backing ownership, exact limits and no post-consumption CPU retry remain intact.
Kernel identity includes algorithm version, merge flag, shape, specs, physical
input layout and existing device/settings identity. Old Pairwise IDs stay intact.

## Verification and measurement

Independent CPU/native Metal tests MUST cover row and effective-block tails,
non-power-of-two cubes, NULL/empty/all-invalid/filter identities, I32 extremes,
low-word carries, negative sums, shared counts, parameters, checked predicate/
argument effects, identical output names/order, ownership/poison and exact limits.
F32 policy and global lifecycle/cancellation tests MUST still pass.

After correctness/static checks, freeze source/tests and the locked release binary.
Predeclare the five-case F4 manifest and strict resource formulas before samples.
Use matched Batched uploads + Compact validity + Batched readback, same caps,
CPU and Metal Off/Host, five fresh repeats, first plus 30 warm, rotated order.
Run sequentially away from builds/tests. Compare immutable F4 versus candidate
Pairwise control, F4 versus MultiRow, and identical candidate Pairwise/MultiRow.
Retain all regressions and report physical changes, first/p95/process ranges.
Do not infer full-query gains by adding/subtracting independent scope medians.
P1 CPU-win still requires both primary cases >=10% faster than matched CPU in
every repeat with favorable disjoint process-p50 ranges. No win is predicted.
