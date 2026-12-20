# Compact input validity transport

`InputValidityMode::Dense` remains the executor default. Explicit `Compact`
works with Separate or Batched upload on the existing CPU/native Metal path.
Public ColumnData and ArrowBatch constructors keep their dense contracts;
output values/validity, masks, aggregate states and readback remain unchanged.
See the [ABI foundation](compact-validity-abi.md).

For a nullable input with NULLs, Compact packs native U32 bitmap words with
zeroed unused tail bits. All-valid columns omit validity storage, including
nullable schemas containing no NULLs and non-nullable columns. Logical nullable
schema is retained in programs/output. Snapshot metadata owns the representation;
executing a snapshot with another executor clone's future upload setting cannot
reinterpret it. Bitmap/all-valid layouts have separate identities; data, rows
and bit patterns within a representation do not enter compilation identity.
`kernel_id`/`kernel_identity` describe the legacy dense reference; use
`resident_kernel_identity` to inspect a snapshot's physical expression identity.

The executor-only Arrow adapter borrows validated bitmap bytes and their own
bit offsets instead of expanding dense flags. Each bitmap normalizes to row-zero
U32 words independently of numeric ScalarBuffer slices. Host input is copied
into final owned Bytes before async submission; mutation/drop of the original
host data cannot affect a snapshot. Public legacy host binding remains dense
and fails closed on private packed batches; executor validation understands both.

Admission computes every value/bitmap plane before encoding/allocation. Separate
charges exact requested lengths; Batched charges every aligned plane and checks
its total against runtime page, isize and U32 limits. Any retained sibling view
keeps the full grouped backing charged. Empty input allocates nothing. The shared
SQL workspace/caps stay conservative and unchanged; explicit device estimates
reflect reduced input backing. No borrowed GPU import or pointer cache is used.

Selected and fused evaluation use the same snapshot layout for bindings, scalar
validity loads and kernel identity. Predicate/argument checked-effect boundaries,
NULL canonicalization, I64 widening and F32 reduction trees are unchanged. This
feature does not change SQL placement, batch policy, cancellation/drain or poison
behavior. CLI/EXPLAIN diagnostics expose `--input-validity dense|compact` only
for SQL device jobs; the CPU oracle rejects this device option.

Independent tests cover native payload bits, dirty bitmap prefix/tail, bit/word
boundaries, independent Arrow offsets, exact padded budgets, host/snapshot drop,
fused/unfused and selected results, overflow/NULL effects and sibling backend
failures. SQL global/lifecycle/cancellation tests and F32 policy tests exercise
both validity modes with both upload modes. Performance is accepted separately
against immutable binaries; smaller input bytes alone is not a query-speed claim.
