# TPC-H G4: CASE and EXTRACT(YEAR) on the device (2026-12-09)

> Historical G4 results. The [current SQL matrix](../design/sql-capabilities.md) covers
> simple CASE, guarded non-null results and additional Date32 parts added in N3.

G4 from the [status doc](tpch-status.md). Five TPC-H aggregates stayed on CPU only because an argument or a key used `CASE` (Q8, Q12, Q14) or `EXTRACT(YEAR)` (Q7, Q8, Q9). The post-aggregate `CAST` / float arithmetic in Q11, Q14, Q17 and Q20 touches a few rows and stays on CPU, as the status doc planned. `substr` (Q22) is left for later.

## IR: `Select`

- `ExprNode::Select(c, a, b)` / `Expr::select`: SQL `CASE WHEN c THEN a ELSE b END`.
  - `c` is Bool. `a` and `b` share one type: I32, I64, F32 or Bool.
  - A NULL condition selects `b`. The emitter selects on the condition payload, which is already canonical `false` when invalid.
  - The result is nullable when either branch is. Its validity is selected the same way as its value.
- Both branches are evaluated. A checked I32 overflow in the branch a row does not take is still a row error (documented and tested).
- `tests/select.rs`:
  - Validation: non-Bool conditions, mismatched branches, raw-graph references.
  - CPU and Metal execution against a host oracle: I32, I64, F32 and Bool branches, NULL conditions and branches, nested selects, and an overflow in an untaken branch.

## Translation

- **CASE** (`CaseExpr` without a base expression) becomes nested selects from the last arm.
  - Every branch must have the CASE's result type.
  - A missing ELSE is a NULL parameter. A Boolean CASE without ELSE stays on CPU.
  - DataFusion evaluates a branch, or a condition after the first, only on the rows that reach it. Any of those that can raise a row error (`effect`) keeps the CASE on CPU.
  - The proven range is the union of the branch ranges, so decimal sums over a CASE keep their I64 proof.
  - Conditions use the existing translation, including B4/G3 dictionary string predicates (Q12 `o_orderpriority = ... OR ...`, Q14 `p_type LIKE 'PROMO%'`).
- **EXTRACT(YEAR)** (`date_part` with a literal `year` part over Date32, Int32 result). The device has no integer division, so the year is read from the date's proven range `[lo, hi]`:
  - `first` and `last` are the proleptic Gregorian years of `lo` and `hi` (H. Hinnant's `civil_from_days`).
  - The result is `d >= Jan 1 (last) ? last : (d >= Jan 1 (last - 1) ? last - 1 : ... first)`.
  - A nullable date wraps this in `d IS NULL ? NULL : ...`. The result range `[first, last]` gives the GROUP BY key its domain.
  - At most 64 years; an unbounded or wider date stays on CPU. Other parts (`MONTH`, ...) stay on CPU.
  - A unit test checks the year and the January 1 boundaries against Arrow's `date_part` for ±2190 years around 1970.

## Coverage

SF 0.1, 1 partition. The aggregates of Q7, Q8, Q9 and Q12 now run as `CubeGroupAggregateExec`, and Q14's as `CubeAggregateExec`. No `CASE` / `date_part` rejection is left in TPC-H.

`tests/datafusion_expressions.rs` runs on CPU and Metal against DataFusion:
- Years as GROUP BY keys, with NULL dates and dates on both sides of January 1.
- Years in MIN/MAX/SUM and in a CASE condition.
- CASE over string predicates and integers, several arms, no ELSE, `count(CASE ...)`, and CASE as a GROUP BY key.
- CPU fallbacks: a 200-year date range, `EXTRACT(MONTH)`, and CASE with a base expression.

All 22 TPC-H queries match DataFusion at SF 0.1 (1 and 4 partitions), SF 1 and on the CPU backend.

## Performance

SF 1, Metal, 1 partition. Two runs each, minimum taken, load 2–12.

| Query | DataFusion | G3 | G4 | G3, CPU row fragments | G4, CPU row fragments |
|---|---|---|---|---|---|
| Q7 | 188 ms | 396 ms | 433 ms | 358 ms | 374 ms |
| Q8 | 50 ms | 94 ms | 87 ms | 78 ms | 96 ms |
| Q9 | 133 ms | 179 ms | 171 ms | 174 ms | 187 ms |
| Q12 | 78 ms | 68 ms | 63 ms | 90 ms | 86 ms |
| Q14 | 13 ms | 43 ms | 45 ms | 19 ms | 20 ms |
| Sum of 22 queries | | 2873 ms | 2774 ms | 2663 ms | 2695 ms |

The five queries change by about their run-to-run noise. Their time is in the joins (G7/G8). The aggregates G4 moves see at most a few hundred thousand joined rows. The sums differ mostly in queries G4 does not touch (Q18, Q21), so that difference is noise too. G4 is a coverage step: it removes the last expression rejections in front of those aggregates, so later join work does not have to return to the CPU for them.
