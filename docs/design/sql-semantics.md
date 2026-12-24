# SQL capability profile: df55-i32-v1

Capabilities are checked on bound DataFusion **55.2.0 physical expressions**,
including explicit coercions, not SQL text. Rejected expressions retain the
original DataFusion plan and semantics. No session arithmetic option is changed.

| Expression | Device mapping and boundaries |
|---|---|
| Int32/Float32/Int64/Date32/Timestamp/Boolean/Decimal128 column | Physical position → unique `cN`; nullable retained. Date32 is I32 days, Int64 is I64, Timestamp is I64 in its unit, Boolean is an I32 that is 0 or 1, Decimal128 is its unscaled value as I64 (only with a range proof) |
| Typed Int32/Float32/Int64/Date32/Timestamp/Boolean/Decimal128 literal/NULL | Immutable scalar binding, not a kernel constant |
| Int32/Date32/Int64/Timestamp/Decimal128 comparisons | Six signed comparisons of same-type payloads; NULL propagates |
| AND/OR/NOT, IS NULL/IS NOT NULL | 3VL for pure supported subtrees |
| Checked Int32 add/subtract/multiply | BinaryExpr configured to fail on overflow, or the `checked_*` functions that registration plans by default |
| Wrapping Int32 arithmetic | Device only when the snapshot range proves no overflow; otherwise CPU `semantic_mismatch` |
| Checked Int64 arithmetic | Device only with a range proof; otherwise CPU `range_unproven`. Join filters have no ranges |
| Wrapping Int64 arithmetic (`with_checked_integers(false)`) | Device I64 wraps identically |
| SUM of Int64 | Exact on the device; the total is checked, or wrapped with `with_checked_integers(false)` |
| Decimal128 add/subtract/multiply | Arrow's scale rules (sum: rescale to the larger scale; product: scales add); every node must be proven to fit I64, otherwise CPU `range_unproven` |
| Checked operations under AND/OR | CPU: DataFusion short-circuits and the DSL is eager (proven arithmetic has no effect) |
| Float64 comparisons (`=`, `<`, `BETWEEN`, `IS NULL`, `IS DISTINCT FROM`) | Device, as I64: the bits are mapped to an integer with DataFusion's order, where every NaN has its place and -0 equals 0. The column itself is never returned from the device |
| Float64 in `IN` lists, `NULLIF` and `CASE x WHEN` | CPU: there DataFusion takes -0 for another value than 0 |
| Float arithmetic, float aggregates and keys, Float32 comparisons | CPU: rounding and the order of additions are unverified |
| Cast | Identity, Int32→Int64, and exact Int32/Int64/Decimal→Decimal widening proven within the target precision; otherwise `unsupported_cast` / `range_unproven` |
| Searched and simple CASE | Nested selects, first matching arm wins. Simple CASE compares the base with each WHEN using SQL equality. Missing ELSE yields a typed NULL for supported numeric payloads |
| COALESCE | First valid argument of a common supported physical type. Later arguments must be safe to evaluate eagerly |
| NULLIF | Same-type Int32, Int64, Date32 or proven Decimal128 equality. An unknown comparison keeps the first argument |
| Integer `/` and `%` | Int32 or Int64 by a positive literal; rounds toward zero as SQL does. `Expr::quotient` divides the magnitude, and the sign is put back unless the range proves that no value is negative. By a column, zero or a negative literal: CPU |
| EXTRACT / date_part | Literal YEAR, QUARTER, MONTH, DAY, DOY, DOW or ISODOW of a Date32 or Timestamp, HOUR, MINUTE or SECOND of a Timestamp. Both endpoints must be in Arrow's calendar and the difference between endpoint years must be at most 64 |
| date_trunc, date_bin | Timestamp without a zone or in UTC; literal part, a stride without months, literal origin. The result is an integer number of steps after an origin below the least value, so a key or a sum of it often fits 32 bits. Outside the range that DataFusion counts in nanoseconds: CPU |
| Casts of times | Timestamp→Date32 without a zone or in UTC (rounds down); Date32→Timestamp without a zone; between the units of Timestamp in one zone |
| Float64, general string outputs, other functions | CPU for unsupported types and operators. Dictionary-backed predicates have a separate translation path |

A true comparison proves that both operands are valid on that branch. An
`IS NULL` condition proves that the tested value is valid on the ELSE branch.
These proofs also hold across exact widening casts. A NULL comparison reaches
ELSE, so it gives no such guarantee there. The translated result type and
nullability must still agree with the DataFusion expression. A potentially
failing branch that DataFusion could skip keeps the expression on CPU.

Calendar extraction uses a balanced lookup over Gregorian year boundaries.
For month, day and quarter, a second boundary on March 1 in common years
skips the leap-day slot. One table of month starts then handles both kinds
of year, including dates before 1970. See the [SQL matrix](sql-capabilities.md)
for tested statements and placement.

Range proofs come from the immutable MemTable snapshot under the region: the
min/max of every referenced Int32/Int64/Date32/Decimal128 column, propagated
by exact interval arithmetic. See [TPC-H B1/B2/C1](../experiments/tpch-b1-b2-c1.md).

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
