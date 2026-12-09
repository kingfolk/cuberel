# SQL capability profile: df55-i32-v1

Capabilities are checked on bound DataFusion **55.2.0 physical expressions**,
including explicit coercions, not SQL text. Rejected expressions retain the
original DataFusion plan and semantics. No session arithmetic option is changed.

| Expression | Initial mapping |
|---|---|
| Int32/Float32/Int64/Date32/Decimal128 column | Physical position → unique `cN`; nullable retained. Date32 is I32 days, Int64 is I64, Decimal128 is its unscaled value as I64 (only with a range proof) |
| Typed Int32/Float32/Int64/Date32/Decimal128 literal/NULL | Immutable scalar binding, not a kernel constant |
| Int32/Date32/Int64/Decimal128 comparisons | Six signed comparisons of same-type payloads; NULL propagates |
| AND/OR/NOT, IS NULL/IS NOT NULL | 3VL for pure supported subtrees |
| Checked Int32 add/subtract/multiply | BinaryExpr configured to fail on overflow |
| Wrapping Int32 arithmetic | Device only when the snapshot range proves no overflow; otherwise CPU `semantic_mismatch` |
| Wrapping Int64 arithmetic | Device I64 wraps identically; checked Int64 needs a range proof |
| Decimal128 add/subtract/multiply | Arrow's scale rules (sum: rescale to the larger scale; product: scales add); every node must be proven to fit I64, otherwise CPU `range_unproven` |
| Checked operations under AND/OR | CPU: DataFusion short-circuits and the DSL is eager (proven arithmetic has no effect) |
| Float arithmetic/comparisons | CPU: rounding/total-order/NaN compatibility is unverified |
| Cast | Identity, Int32→Int64, and exact Int32/Int64/Decimal→Decimal widening proven within the target precision; otherwise `unsupported_cast` / `range_unproven` |
| Boolean inputs/literals, Float64, strings, other functions | CPU: unsupported type/operator |

Range proofs come from the immutable MemTable snapshot under the region: the
min/max of every referenced Int32/Int64/Date32/Decimal128 column, propagated
by exact interval arithmetic. See [TPC-H B1/B2/C1](tpch-b1-b2-c1.md).

The checked flag is part of DataFusion BinaryExpr equality. The translator
compares the expression against the same children/operator with checked mode
enabled; it never infers this flag from display strings. Nullable arithmetic and
checked overflow are validated against evaluated DataFusion expressions on the
actual CPU/Metal backends. Keeping wrapping operations on CPU is required even
if a particular fixture's small values happen not to overflow.

Physical column positions are authoritative. Duplicate SQL names do not collapse
two columns; the adapter uses its own names and the SQL execution boundary
restores the original output schema. Extension input semantics are rejected.
Translation has depth/node bounds and ordinary Cuberel preparation limits.

`translate_expression` returns an owned program, input positions and scalar
bindings. Rebinding the same typed literal shape changes values without changing
the program. SQL placeholder substitution/coercion/constant folding still occurs
in DataFusion: different optimized SQL shapes do not promise the same kernel.
Execution must never silently rerun a failed kernel on the host.

The conformance fixtures compare DataFusion CPU with direct Cuberel execution,
including NULL, all-valid values, I32 extrema, NaN, infinity, signed zero,
subnormal payloads and checked failure. Full SQL stream/fragment tests additionally
cover placement, batches/partitions and lifecycle. SQL global aggregates remained on CPU in F1–F3; the
[bounded integer aggregate contract](sql-global-aggregates.md) now defines
supported COUNT, MIN/MAX and widening SUM regions, row proofs and host-state merge.
