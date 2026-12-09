# TPC-H B1 / B2 / C1: Int64, Date32, Decimal and wide SUM (Q6 at L2)

Contract for stages B1 → B2 → C1 of the TPC-H plan. The acceptance target is
TPC-H Q6 at L2: the whole scan → filter → SUM region runs on the device and the
result equals DataFusion's CPU result exactly.

## B1: I64 and Date32

**Core type.** `DataType::I64` is a new input and intermediate type.

| Item | Semantics |
|---|---|
| `ColumnData::I64` / `NullableI64`, `ScalarValue::I64` / `NullableI64` | Native 8-byte I64 columns and parameters; ABI `PhysicalType::I64` (8 bytes, 8-byte aligned) |
| I64 add, subtract, multiply | Two's-complement **wrapping** (computed on U64 bits, never signed overflow); no error plane |
| I64 comparisons | Six signed comparisons |
| `Expr::cast(DataType::I64)` | I32 → I64 sign extension only; exact |
| `high_word()` / `low_word_biased()` | I64 → I32 with `x = high · 2^32 + low + 2^31`; used for exact wide sums |
| Subtraction `Sub` | Checked for I32 (overflow is a row error); F32 is `fma(-1, b, a)`, one rounding, identical to IEEE subtraction including signed zero |

I64 is **not an expression output** yet: no I64 output plane is exported and
`preflight_expression` rejects it with `OutputType`. SQL projection fragments
with Int64 / Date32 / Decimal outputs therefore stay on CPU
(`unsupported_type`); filters and aggregate arguments are unaffected.

**Byte accounting.** Every input byte estimate (Separate, Batched and Compact
uploads) uses per-column widths: a value plane is `rows × width`, validity
planes stay U32. The Batched layout aligns and sums each plane and checks the
CubeCL layout against each plane's actual length. The byte end of an I64 column
is also bounded by the U32 address limit.

**Arrow adapter.** Date32 binds zero-copy as I32 days; Int64 binds zero-copy as
I64. Decimal128 binds its unscaled value, narrowed to I64 once per batch (NULL
payloads canonicalized to 0) and then uploaded without further copies. A value
outside I64 is `ArrowAdapterError::ValueRange`, never a truncation.

## B2: range proofs and Decimal

DataFusion's default integer arithmetic wraps, and Decimal128 arithmetic wraps
on I128. On the device I32 is checked and I64 wraps. **When no overflow is
possible both agree**, so only provable expressions are placed:

- Ranges come from the immutable MemTable snapshot under the region: the
  non-NULL min/max of each referenced Int32 / Int64 / Date32 / Decimal128
  column (`range::source_ranges`, through Repartition / Coalesce, honoring the
  MemorySourceConfig projection). These are exactly the batches later streamed.
- Intervals propagate exactly (I128, four corners for products; any overflow
  makes the range unknown).
- NULL rows do not matter: their payloads are canonicalized to 0 on the device,
  results are masked by validity, and checked I32 errors are raised only for
  valid rows.

| SQL | Placement condition |
|---|---|
| Wrapping Int32 add/sub/mul | Result interval within I32 (so the checked device op never fires); otherwise CPU. Checked SQL keeps its semantics (device row error) |
| Wrapping Int64 add/sub/mul | Always (device I64 also wraps); checked Int64 needs a proof |
| Decimal multiply | Result scale must equal the sum of the operand scales (Arrow's rule); every node's interval within I64 |
| Decimal add/subtract | Result scale is the larger one; the smaller-scale side is multiplied by `10^diff`; every node within I64 |
| CAST Int → Decimal, Decimal → Decimal (scale not decreasing) | Multiply by `10^diff` and prove the result within the target precision (`±(10^p − 1)`), since Arrow rejects values beyond it |
| Decimal comparison | Same type on both sides (guaranteed by DataFusion coercion); compares unscaled values |

Anything unprovable is `range_unproven` and stays on CPU. Proven arithmetic has
no side effects, so it may appear under AND / OR.

## C1: exact wide SUM

`SUM(x)` over Int64 or Decimal (result Int64, or
Decimal128(min(38, p+10), s)) becomes three existing I32 device aggregates:

```
SUM(high_word(x)),  SUM(low_word_biased(x)),  COUNT(x)
sum = SUM(high) · 2^32 + SUM(low) + COUNT · 2^31      (I128, exact)
```

Each half is I32 and reuses the existing proof that I64 partial sums are exact
for at most 2^32 − 1 rows, so every global and grouped path (Pairwise,
MultiRow, fused) works without a new reduction kernel. No valid rows gives
NULL. Decimal results carry DataFusion's precision/scale; Int64 results are the
exact sum mod 2^64, matching DataFusion's wrapping SUM. With `|x| < 2^63` and
`N < 2^32`, `|sum| < 2^95 < 10^38`, so the I128 never overflows.

COUNT over an I64 argument counts its `high_word` (same validity), because I64
value planes are not exported.

**AVG** reuses the exact total and finishes on the host exactly as DataFusion
55 does:

- Decimal128(p, s) → Decimal128(min(38, p+4), min(38, s+4)):
  `sum · 10^(ts−s) / count`, truncating; a multiplication overflow or a result
  beyond the target precision is an execution error, as in DataFusion.
- Int32 / Int64 (DataFusion plans `AVG(CAST(x AS Float64))`) → Float64
  `sum / count`. Placed only when `rows × max|x| < 2^53`: then every f64
  partial sum DataFusion forms, in any order and across partitions, is exact,
  so the result is the single rounding of the exact quotient. Otherwise
  `range_unproven`.

**MIN / MAX** of Date32 use the I32 states directly. For Int64 and decimal
arguments whose proven range `[lo, hi]` spans less than 2^32,
`low_word_biased(x − lo) = x − lo − 2^31` is an order-preserving I32, so the
existing I32 MIN/MAX runs on it and the host adds `lo + 2^31` back (`lo` is an
I64 parameter). Wider or unknown ranges stay on CPU (`range_unproven`).

**Computed projections.** The aggregate region used to stop at the first
projection that was not a plain column. It now carries every region column as
an expression over the source and substitutes it into predicates, keys and
arguments, so DataFusion's common-subexpression projections (Q1's
`l_extendedprice * (1 - l_discount)`) are evaluated in the aggregate kernel. A
computed column may be unused or used only on filtered rows, so each one must
translate and be unable to fail (no checked arithmetic). If the absorbed region
cannot be placed, planning retries with the previous boundary.

Grouping keys other than a single Int32 (Q1's two string keys) belong to B4 /
C2.

## Q6

`tests/tpch_q6.rs` also runs Q1's aggregates grouped by `l_linenumber`, global
and grouped AVG / MIN / MAX over decimal, Date32, Int32 and Int64 arguments,
empty selections, and the CPU fallbacks (float AVG and MIN / MAX ranges that
cannot be proven; a decimal AVG that fails identically on both sides).

DataFusion plans Q6 as `AggregateExec(sum(l_extendedprice * l_discount)) ←
FilterExec(Date32 and Decimal(15,2) literal comparisons) ← DataSourceExec`
(with 4 partitions: Final ← CoalescePartitions ← Partial). The whole region is
now one `CubeAggregateExec`: the plan has no `FilterExec` and no CPU
`AggregateExec`; the filter and the three I32 partial aggregates of the SUM run
on the device, and only the final I128 combination runs on the host.

`tests/tpch_q6.rs` verifies, on 1 and 4 partitions, with default options and
with the throughput execution paths (MultiRow, Compact, Batched, windowed
completion; the Metal small-input threshold is lifted in the test), that results
equal DataFusion CPU exactly, and that SF 0.01 gives revenue = 11930532253
(Decimal128(38,4)). Metal runs SF 0.01 (~60k rows); the CubeCL CPU runtime is
slow in debug builds and runs SF 0.001. The same file covers grouped wide sums
(including the rescaled decimal `1 - l_discount`), Int64 comparisons and SUM,
NULL SUM over an empty selection, and decimals whose range cannot be proven
staying on CPU.

## Incidental fix

`Engine::run_window` asserted `requests.len() <= 2`, left over from before
windows grew to `MAX_WINDOW_REQUESTS`; it made six lib tests fail in debug
builds on main. It now asserts `<= MAX_WINDOW_REQUESTS`.
