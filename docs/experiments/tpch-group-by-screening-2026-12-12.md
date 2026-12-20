# GROUP BY screenings after join chains (2026-12-12)

The LingoDB review that followed [join chains](tpch-g9-join-chains.md) proposed two GROUP BY changes:

1. Reduce GROUP BY keys through functional dependencies (LingoDB's `ReduceAggrKeys`).
2. Partition device GROUP BY so that high-cardinality aggregates (Q3, Q10, Q18, Q20), which the throughput preset keeps on CPU, would run on the device.

Both were measured before writing any code. Neither pays off as proposed, so neither was implemented. This note records the measurements and what they point to instead.

Setup: SF 1, one partition, Apple M1, Metal. Each variant ran 2 fresh processes × 10 warm runs, and every result was checked against the DataFusion CPU result. Load average was 4–13 (noted per table).

## 1. Functional-dependency key reduction

Q10 groups by `c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment`. `c_custkey` determines every `c_*` column. Q3 groups by `l_orderkey, o_orderdate, o_shippriority`, and `l_orderkey = o_orderkey` determines the `o_*` columns. Q18 groups by `o_orderkey` plus columns it determines.

DataFusion 55 already drops group keys that a functional dependency makes redundant, but only keys that the parent does not output (`OptimizeProjections`). These queries output all of their keys, so a reduction has to carry the dependent columns as aggregates. The rewrites were written by hand: group by the determinant only, and take the other columns with `first_value(...)` or `min(...)`. Warm medians in ms:

| Query | original | `first_value` | `min` |
|---|---|---|---|
| Q10 (group by `c_custkey, n_name`) | 66.9 / 74.7 | 155.8 | 89.1 |
| Q10 (group by `c_custkey`) | | 177.7 | 99.7 |
| Q3 | 56.6 / 58.1 | 61.6 | 55.5 |
| Q18 | 160.8 / 184.4 | 163.2 | 195.5 |

The two original numbers come from the two batches; load was 4–11. The GROUP BY stays on CPU in every variant (see section 2). DataFusion's multi-column group values handle the original keys well, while the `first_value` and `min` accumulators that replace them cost more. Pure DataFusion shows the same thing (`examples/tpch` CPU column): Q10 takes 68.7 ms as written, 158.5 ms with `first_value` and 85.3 ms with `min`.

**Not pursued.** A reduction would need to keep the group values cheap. For example, it could read dependent columns through the determinant's row instead of aggregating them. DataFusion has no such operator.

## 2. High-cardinality device GROUP BY

The throughput preset keeps a GROUP BY on CPU when its proven groups bound exceeds `THROUGHPUT_MAX_DEVICE_GROUPS` (2^20); see [tpch-group-cardinality](tpch-group-cardinality.md). For Q3, Q10, Q18 and Q20 the bound is the input row bound, 6M, while the actual group counts are about 12K, 38K, 1.5M (Q18's inner level) and 543K.

### The device hash table is not the bottleneck

`bench_group_by` at 1M groups (6M rows). These are the numbers from kingfolk/cuberel#163: 3 fresh processes per variant, load 1.8–5.4, measured on the main library with the benchmark's timing fixed (see the correction below):

| Variant | p50 (ms) |
|---|---|
| executor API, uploads included (`device_e2e`) | ~95 |
| SQL adapter, one partition (`sql_device_p1`) | ~161 |
| DataFusion, one partition | ~398 |

**Correction.** The first version of this note reported 82 / 465 / 831 ms, which put the SQL adapter at about 5× the executor API. `bench_group_by` converted the SQL results to a `BTreeMap` inside the timed region, and did the same conversion for `device_e2e` only after its timer stopped. At 1M groups that conversion costs 310–610 ms, and it inflated only the `sql_device_*` and `datafusion_*` variants. #163 fixes the benchmark. It also builds the output columns in one pass, which brings `sql_device_p1` to about 149 ms.

Q18's inner GROUP BY on its own (`SELECT l_orderkey, sum(l_quantity) FROM lineitem GROUP BY l_orderkey HAVING ... ORDER BY l_orderkey`, 1.5M groups) runs in 78–80 ms on the device and 108–129 ms on CPU (load 13).

The device already beats DataFusion at these cardinalities. A partitioned table would make the kernel part faster, and the kernel part is already the smallest.

### Why the TPC-H queries still lose

With the policy off (`with_max_device_groups(0)`), warm medians in ms:

| Query | policy on | policy off | change |
|---|---|---|---|
| Q3 | 58.5 | 56.2 | −3.9% |
| Q10 | 73.1 | 117.1 | +60% |
| Q13 | 128.4 | 123.9 | −3.5% |
| Q18 | 186.3 | 202.3 | +8.6% |
| Q20 | 68.8 | 302.2 | +339% |

- **Q10**: the device GROUP BY's own work is about 14 ms (`worker`), but the join chain's stream wall grows from 68 to 123 ms. A CPU sample puts the extra time in host dictionary encoding of the five string keys: `Dictionary::code`, `memcmp` and `Strings::value` come to about 29 ms per run. The keys arrive as gathered Utf8View columns, not snapshot slices, so each row is looked up by value (`dictionary_misses`).
- **Q20**: the date filter is absorbed into the aggregate, so the device scans all 6M rows, while CPU aggregates the roughly 900K rows that survive the filter. [tpch-group-cardinality](tpch-group-cardinality.md) already recorded this.
- **Q18**: with the inner GROUP BY on CPU, it ran concurrently with the device join chain. Moving it to the device makes the two queue on the same device. The GROUP BY alone gets faster (above), but the query gets slower.

**Not pursued as proposed.** Directions that address the measured costs:

- Encode a gathered string key once per distinct view instead of once per row. Q10's 115K rows hold about 38K customers, and identical views mean identical strings. The estimated saving is about 19 ms on the device path, which still leaves Q10 slower than CPU.
- Shorten the SQL adapter's remaining gap over the executor API at 1M groups (about 1.6×, after #163). #163's breakdown puts it in short accumulation pieces near the table cap, plus about 20 ms of Arrow output.
- Make placement aware of overlap. A GROUP BY that would run beside device work (Q18) can be cheaper on CPU even where the device is faster in isolation.
