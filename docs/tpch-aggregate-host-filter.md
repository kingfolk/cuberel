# Host filtering of device aggregate inputs (2026-12-12)

The next step proposed after [join chains](tpch-g9-join-chains.md) was to fuse a device row filter into the join probe that consumes it (LingoDB-style pipeline fusion). A profile came first. It showed that fusion targets the wrong cost and found a larger one elsewhere. This note records both.

Setup: SF 1, Apple M1, Metal. `phase_bench` (a scratch harness) times planning plus execution per query after one warm-up run, as the median of 5–9 runs per process, against DataFusion on the same tables. The adapter uses the throughput preset with every GROUP BY and join on the device and no small-input threshold.

## 1. Device row filters are slower than DataFusion's, so fusion has little to remove

`examples/tpch` puts every placement on the device, including standalone filter/projection fragments. The throughput preset keeps those on CPU, because they were measured 1.7–2× slower ([G1](tpch-g1-passthrough.md)). Re-measured on main after #158 and #163, row fragments on the device vs on CPU (median of 3 processes, ms):

| Query | 4 partitions, device | 4 partitions, CPU | 1 partition, device | 1 partition, CPU |
|---|---|---|---|---|
| Q3 | 52.2 | 33.6 | 76.1 | 55.6 |
| Q10 | 72.2 | 48.7 | 120.0 | 78.4 |
| Q14 | 27.7 | 12.9 | 57.4 | 20.9 |
| Q19 | 56.2 | 28.5 | 88.0 | 70.3 |
| Q20 | 59.5 | 39.9 | 109.0 | 66.9 |
| Q21 | 170.1 | 137.4 | 161.7 | 137.4 |
| all 22 | 1449 | 1270 | 1720 | 1466 |

Only Q12 at one partition is faster with the device filter (71 vs 88 ms; its string `IN` is evaluated on the dictionary). DataFusion was 1316 ms (4 partitions) and 2451 ms (1 partition).

Fusing the filter into the probe would save the filter's own device round trip. But under the preset the filter already runs on CPU, where it costs a few milliseconds spread over the partitions. Fusion would replace that with a predicate evaluated in the probe kernel over all of the unfiltered keys, so there is little left to gain. **Not pursued.**

## 2. The device aggregate narrowed every source row on one thread

With row fragments on CPU, the largest remaining gaps to DataFusion at 4 partitions were Q15 (59 vs 18 ms) and Q6 (36 vs 22 ms). Both are device aggregates over lineitem whose `WHERE` was absorbed into the aggregate region, so the device evaluates it. A `sample` profile of each query in a loop:

| Query | share of wall time in `concat_input` | of which narrowing (`narrow_i32`, `narrow_decimal`) |
|---|---|---|
| Q6 | 38% | 34% |
| Q15 | 56% | 49% |

The region reads its partitions through one `CoalescePartitionsExec`. The host therefore narrowed every one of the 6M source rows (Decimal128 to I64, Int64 keys to I32) on one thread, and then uploaded them, only for the device filter to keep 2% (Q6) or 4% (Q15) of them. The rest of the profile is waiting on the device.

Two quick experiments separated the remedies (4 partitions, ms; load was 5–7, so only large differences count):

| Query | main | narrowing in parallel per partition | + host filter |
|---|---|---|---|
| Q1 | 37.8 | 42.8 | 41.9 |
| Q6 | 31.7 | 28.4 | 18.1 |
| Q15 | 44.9 | 49.7 | 15.9 |

Narrowing in parallel alone gained nothing (and cost Q1 something). Filtering before narrowing is what pays.

## 3. Change

When an aggregate region absorbed filters and reads a merge of several partitions (no input cache, no fused join lookup), each partition now runs on its own task, as the merge's partitions did, and:

1. encodes each source batch (`GlobalPlan::input_batch`: projection and dictionary codes, while the arrays are still the snapshot's);
2. evaluates the absorbed filters with DataFusion's own predicates and keeps only the rows that pass. The predicates run in plan order, each on the rows the earlier ones kept, as their `FilterExec`s did.

A partition keeps filtering while at most one in four sampled rows passes: it samples the first 64K rows, then stops if more pass (Q1's filter keeps 98% of lineitem). The device still applies every filter, so a filtered batch reaches the same aggregates, just with fewer rows. Narrowing and request assembly stay where they were, now over the kept rows only. Volatile predicates are never evaluated on the host. Input batches arrive in partition interleaving, as they did through the merge, and every device aggregate is order-independent.

The metric `host_filtered_rows` counts the rows dropped on the host.

## 4. Results

main vs this change, the preset configuration at 4 partitions (row fragments on CPU). Each variant ran 3 fresh processes in alternating order; median ms, with the 3 per-process medians in brackets. Load started at 1.8 and rose to 5–9 during the run, which explains the one slow process in most rows.

| Query | main | this change | |
|---|---|---|---|
| Q1 | 39.0 [37, 39, 49] | 37.5 [37, 37, 386] | −4% |
| Q3 | 34.4 [32, 34, 115] | 32.7 [31, 33, 133] | −5% |
| Q5 | 50.5 [49, 50, 196] | 49.9 [49, 50, 207] | −1% |
| Q6 | 36.5 [34, 37, 142] | 19.9 [19, 20, 49] | **−45%** |
| Q15 | 47.9 [44, 48, 49] | 18.2 [17, 18, 50] | **−62%** |
| Q18 | 181.2 [173, 181, 217] | 175.3 [174, 175, 232] | −3% |
| Q20 | 36.1 [34, 36, 61] | 33.9 [31, 34, 38] | −6% |

DataFusion takes about 22 ms on Q6 and 18 ms on Q15 here, so both now match or beat it. An earlier pass over all 22 queries (load 3–4 for the first two rounds, a spike in the last) showed no other query outside its noise. At one partition the path does not engage (there is no merge), and the 22-query total was unchanged (1478 vs 1476 ms).

All 22 TPC-H queries match DataFusion at SF 1 with 1 and 4 partitions, with row fragments on the device and on CPU, and at SF 0.1. The new test `host_filter` (in `tests/datafusion_group.rs`) checks a selective filter (applied on the host), a broad one (dropped after sampling) and two global aggregates against DataFusion.

## 5. Next

- The remaining gaps to DataFusion at 4 partitions are small per query: Q2, Q3, Q8 and Q11 trail by 10–20 ms each. Q9's gap (about 37 ms) is the largest left.
- `examples/tpch` measures the all-device configuration. The preset configuration is the one users get, and it is the one to report against DataFusion.
