# TPC-H G3: dictionary string predicates in row fragments (2026-12-09)

G3 from the [status doc](tpch-status.md). B4 already evaluated a Boolean predicate over one string column (`=`, `IN`, `LIKE`, `NOT`, comparisons, `IS NULL`) on the column's snapshot dictionary and read it on the device as a union of code ranges, but only inside aggregate regions. Row fragments (`CubeExec`) called the translator without dictionaries, so `n_name = 'FRANCE'` was read as a float comparison and rejected (`semantic_mismatch`).

## Contract

- **Resolution**: `Region::discover_with` compiles a fragment with the engine's `DictionaryCache`. A string column of the region input gets the dictionary of the snapshot column it carries, found through the operators of G2's dictionary lineage (filters, plain projections, device fragments, join sides, plain GROUP BY keys).
- **Upload**: a string column read by such a predicate is uploaded as its I32 codes. The predicate is the same code-range program B4 compiles: at most `MAX_CODE_RANGES` = 16 ranges; values outside the dictionary match nothing; NULL stays NULL.
- **Codes before gathering**: pass-through fragments (G1) concatenate source batches into requests of up to 2^18 rows. A concatenated array is no longer a snapshot slice, and encoding it hashes every string. `Fragment::with_codes` therefore encodes each source batch as it arrives (the slice's codes are cached by the dictionary) and appends the code columns after the region input columns; the request is concatenated afterwards. Q19's lineitem fragment went from 254 ms of worker time (46 by-value encodes) to 34 ms (0 misses).
- **Nearly unique columns**: a dictionary costs a hash of every snapshot value, and a predicate over a nearly unique column (`o_comment NOT LIKE '%special%requests%'`) matches too many code ranges anyway. Fragments use `DictionaryCache::get_repetitive`: an uncached dictionary is built only when at most half of a sample of the first 4096 non-NULL values is distinct (at least 64 sampled). Otherwise the predicate stays on CPU, reported as `string column without a snapshot dictionary`. Aggregate regions (B4, G2) still use `get`.
- **Pass-through and outputs**: the same string column can be filtered on the device and passed through to the output (taken on the host from the original strings). A Boolean string predicate can also be a device output.
- **Diagnostics**: the placement report compiles fragments with a fresh dictionary cache, as it already does for aggregates.

## Correctness

- `tests/datafusion_fragments.rs::string_predicates`: 500 rows in twenty 25-row snapshot slices.
  - Columns: a repetitive Utf8 (6 values plus NULLs), a long Utf8View (9 values plus NULLs), and a nearly unique Utf8.
  - Covers `=`, `IN` with an Int32 filter, a prefix `LIKE`, `IS NULL OR <>`, `NOT (=)`, a value outside the dictionary, and a Boolean string-predicate output.
  - Each runs on the device, matches DataFusion row by row, and records 0 dictionary misses through gathered requests.
  - A predicate on the nearly unique column stays on CPU.
- `tests/datafusion_execution.rs`: `label > 'one'` now runs on the device (its `upper()` output stays on CPU above it). A separate query without a filter keeps "a computed string output with no device work stays on CPU".
- TPC-H: all 22 queries match DataFusion at SF 0.1 (1 and 4 partitions), SF 1 and on the CPU backend.

## TPC-H coverage

SF 0.1, 1 partition:

- 18 new device filter fragments in Q2, Q3, Q5, Q7, Q8, Q10, Q11, Q12, Q17, Q19, Q20 and Q21: dimension `n_name`, `r_name`, `p_brand`, `p_container`, `c_mktsegment` and fact `l_shipmode`, `l_returnflag`, `l_shipinstruct`, `o_orderstatus`.
- `FilterExec: float total-order/NaN ...` (the misread string comparisons) went from 20 to 0.

Still on CPU:

- Infix `LIKE` patterns that match many code ranges (Q2 `p_type LIKE '%BRASS'` with 30 ranges, Q9 `p_name LIKE '%green%'`, Q16 `p_type NOT LIKE`).
- Predicates on nearly unique columns (Q13 `o_comment`, Q16 `s_comment`, Q22 `c_phone`).
- Int32 `IN` lists (Q16 `p_size IN (...)`).

## Performance

SF 1, Metal, 1 partition. Two runs each, minimum taken, load 3–15. "card" is the previous stack head (G2 with the groups-bound policy).

| Query | DataFusion | card | G3 | card, CPU row fragments | G3, CPU row fragments |
|---|---|---|---|---|---|
| Q3 | 37 ms | 70 ms | 88 ms | 54 ms | 57 ms |
| Q8 | 51 ms | 95 ms | 111 ms | 73 ms | 89 ms |
| Q10 | 71 ms | 116 ms | 130 ms | 94 ms | 98 ms |
| Q12 | 69 ms | 96 ms | 64 ms | 106 ms | 93 ms |
| Q14 | 15 ms | 51 ms | 44 ms | 19 ms | 18 ms |
| Q19 | 70 ms | 71 ms | 85 ms | 71 ms | 71 ms |
| Q21 | 201 ms | 547 ms | 501 ms | 488 ms | 485 ms |
| Sum of 22 queries | | 2974 ms | 2916 ms | 2664 ms | 2723 ms |

- With device row fragments (the `examples/tpch` default), the sum improved slightly. Q12 reaches 64 ms, faster than DataFusion, because its lineitem filter (`l_shipmode IN`, dates) runs on the device next to the join. Q3 and Q8 got slower: device fragments still pay an upload per request (G1).
- With `--cpu-row-fragments` nothing changes beyond noise: string fragments are row fragments, so they stay on CPU too.
- The first query to use a column builds its dictionary (once per engine). The example process runs all 22 queries on one engine, so later queries reuse fact-column dictionaries.

## Follow-ups

- Infix `LIKE` patterns with many matching codes could be read through a code bitmap (one bit per code) instead of ranges.
- The `get_repetitive` rejection reason is reported as "without a snapshot dictionary"; carrying the sample result into the report would explain it better.
