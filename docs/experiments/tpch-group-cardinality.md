# Groups bound and high-cardinality GROUP BY placement (2026-12-09)

This follows up [G2](tpch-g2-group-keys.md). G2 moved 13 TPC-H grouped aggregates onto the device. Q18 and Q20 regressed because of high cardinality (hundreds of thousands to millions of groups), and Q3 and Q10 regressed as well. This change derives a provable upper bound on the number of groups, uses it to size the table, and adds a placement policy.

## Groups bound

The bound shown as `groups_upper_bound`, from `GroupAggregateInspection::groups_upper_bound`, is the smaller of two values:

1. The input row bound (D0), the same as the old `input_upper_bound`.
2. The product of each key's domain size (saturating). For each key:
   - An Int32, Date32, or narrow Int64 / Decimal key: the proven value range span + 1. Wide keys take their range too, but it is usually unbounded.
   - A dictionary-coded string key: the dictionary size.
   - Each domain adds 1 for NULL.
   - A key whose range can't be proven has an unbounded domain, which makes the product unbounded.

The value ranges come from the same D0 lineage proofs as overflow checks and MIN / MAX narrowing.

What the bound does:

- **Table sizing (one-word keys only)**: for a key that encodes to a single word (an Int32 / Date32 / narrow Int64 / Decimal / dictionary string column on its own), `max_groups` and `table_bytes` are computed from the groups bound instead of the input row bound. For example, a GROUP BY on a 29-day Date32 column gets a 30-group table instead of a table sized for its 3000 input rows.
  - Multi-word keys still use the input row bound. In the wide-key probe, a lane that reads a stale key word under relaxed reads can split one group into two slots (materialization merges them back on the host; see the `group_kernel.rs` module docs), so the number of claimed slots is bounded only by "at most one new slot per row". The first version also sized multi-word keys by their domain bound, and under concurrent tests a 300-group table occasionally reported `group table exceeded its limit of 300 distinct keys`. That bug was caught by running the tests in a loop.
  - Each plan's slot bound is `GlobalPlan::claim_bound()`.
- **No slicing**: when the table cap can hold the slot bound, requests are no longer cut by the cap (they used to be at most `max_groups - 2` rows), and pieces are no longer limited to "the room left". The slots claimed after a piece are taken as `min(held + rows, slot bound)`. Spills and grows follow the same rule.
- **Output rows of a device aggregate**: `row_bound(CubeGroupAggregateExec)` is now its groups bound (the output is one row per group, unaffected by split slots), so the input bound of an aggregate above it is tighter.
- **Placement policy**: uses the groups bound, for one-word and multi-word keys alike (see below).

The bound is tied to the snapshot, like the input row bound. If more groups show up at run time than a one-word key's bound allows, the snapshot has changed: since the table never spills, completion reports `GroupLimitExceeded` instead of producing a wrong result.

## Policy

`AdapterOptions::with_max_device_groups(n)`: when a GROUP BY's groups bound exceeds `n`, it stays on CPU, and the placement report marks it `placement_policy` ("groups bound above max device groups").

- The default is 0 (no limit). `with_executor` behavior is unchanged, and `Placement::Device` still means "place if supported".
- The throughput preset (`AdapterOptions::throughput`) sets `THROUGHPUT_MAX_DEVICE_GROUPS = 2^20`. Since phase 0 of the [December roadmap](roadmap-2026-12.md) a larger bound up to the table cap, `MAX_GROUPS` (2^22), is placed when the input row bound has at least `THROUGHPUT_LARGE_GROUP_ROWS` (8) rows per group (`with_large_group_rows`): at TPC-H SF 10 with 8 partitions, 2M groups over 60M rows (Q17) ran 27% faster on the device, over 8M rows (Q2, Q11) 15-18% slower.
- `PlacementReport` gains a `max_device_groups` field.

Threshold measurement: `bench_group_by` (6M rows, nullable Int32 keys, 5 aggregates, 1 partition, Apple M1, load 11–27). The bound here equals the number of groups.

| Groups | DataFusion p1 | Device SQL | Ratio |
|---|---|---|---|
| 16K | 73 ms | 33 ms | 0.45 |
| 64K | 93 ms | 47 ms | 0.51 |
| 128K | 125 ms | 63 ms | 0.50 |
| 256K | 262 ms | 97 ms | 0.37 |
| 512K | 460 ms | 240 ms | 0.52 |
| 1M | 775 ms | 678 ms | 0.87 |
| 2M | 1282 ms | 1479 ms | 1.15 |

The crossover is between 1M and 2M groups. The bound is an upper bound, so the actual number of groups is often lower, and the threshold is set at 2^20 (the 1M row of the table). `bench_group_by` explicitly passes `with_max_device_groups(0)` so that it always measures the device.

The bound doesn't capture every cost. TPC-H Q20 has only 543k actual groups, but its date filter is absorbed into the aggregate, so the device scans all 6M rows while CPU aggregates only the ~900k rows left after filtering. Its bound is the input's 6M, so the policy keeps it on CPU, which happens to be the right call.

## Effect on TPC-H

SF 1, 1 partition, `examples/tpch` (throughput preset). At SF 1 the policy keeps these on CPU:

- Q3 (bound = input 3.2M+).
- Q10 (the product of 7 keys is unbounded, so the bound is the input).
- Both levels of Q18 (l_orderkey range 6M).
- Q20 (input 6M).
- The outer level of Q13. Its input is the inner AggregateExec, which hasn't been rewritten yet when the outer one is placed (top-down), so the bound is the inner aggregate's input of 1.5M. The inner level stays on the device (c_custkey domain 150k).

Three binaries run alternately, twice each, minimum of the two (load 3–9, falling from 17 just before, so noisy):

| Query | DataFusion | Before G2 | G2 | G2 + policy |
|---|---|---|---|---|
| Q3 | 36 ms | 100 ms | 123 ms | 106 ms |
| Q10 | 68 ms | 110 ms | 158 ms | 112 ms |
| Q13 | 83 ms | 106 ms | 97 ms | 94 ms |
| Q15 | 24 ms | 98 ms | 67 ms | 63 ms |
| Q17 | 149 ms | 122 ms | 119 ms | 100 ms |
| Q18 | 763 ms | 536 ms | 727 ms | 562 ms |
| Q20 | 59 ms | 118 ms | 217 ms | 125 ms |
| Sum of 22 queries | | 3063 ms | 3496 ms | 3007 ms |

An earlier round at load 2–5 (before multi-word keys switched back to row-bound sizing) gave the same conclusions: sums of 2930 / 3117 / 2889 ms; Q18 541 / 651 / 550; Q20 120 / 201 / 123.

G2's high-cardinality regressions are gone, and the low- and medium-cardinality wins (Q13, Q15, Q17) stay. The other queries are within noise.

## Tests

`tests/datafusion_group_keys.rs::cardinality`:

- Groups bounds: Date32 (30), dictionary (10), narrow Int64 (42), product (300), narrow Int64 × dictionary (420), and a wide key (falls back to the input's 3000). For one-word keys `max_groups` equals the bound; for multi-word keys it equals the input's 3000. Every result matches DataFusion.
- `with_max_device_groups(300)`: a bound of 300 goes to the device; 420 and 3000 stay on CPU. Results are identical, and the placement report gives `placement_policy` with the reason.

`AdapterOptions` unit test: the throughput preset's `max_device_groups`, and overriding it.

## Follow-ups

- Q13's outer aggregate: `row_bound(AggregateExec)` could also take the groups bound (it would need to compile the keys while placing).
- Q20-style aggregates with an absorbed filter: the bound uses the row count before the filter; the actual input is much smaller. A cost model that accounts for filter selectivity needs statistics, and none exist yet.
