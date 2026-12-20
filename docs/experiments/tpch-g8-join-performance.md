# TPC-H G8: join performance, first batch (2026-12-09)

G8 from the [status doc](tpch-status.md) is per-query performance. This first batch covers the joins. Each `CubeHashJoinExec` now records phase timings, and those timings pointed to three host-side costs and one device table problem. Fixing them takes the SF 1 total from 3038 to 2269 ms.

## Phase timings

Each join node reports these counters, in nanoseconds:

| Counter | What it covers |
|---|---|
| `join_build_collect_ns` | Collecting the build side. Includes the time of the child that produces it. |
| `join_build_prepare_ns` | Concatenating the build side and compacting its view columns. |
| `join_build_table_ns` | Building the device table. |
| `join_probe_input_ns` | Reading probe batches. Includes the time of the child that produces them. |
| `join_probe_device_ns` | Matching on the device. |
| `join_output_ns` | Filtering pairs and gathering output batches, including taking ownership of them. |

`examples/tpch.rs --metrics` prints them.

## What they showed, and the fixes

### Duplicate keys made the device table quadratic

The device table was a row-id table: every build row claimed its own slot by linear probing, so equal keys were never merged. Q7 builds 145.7K rows on `c_nationkey` with only 2 distinct keys. Every row of one key walked a cluster of all earlier rows, and building the table took 157–162 ms. Every probe had to walk the same cluster.

The table is now key-chained (`src/join_kernel.rs`):
- A slot holds the head build row of one distinct key.
- A `next` plane, one word per build row, chains the rows that share a key.
- A build row either claims an empty slot with one compare-exchange, or, at the slot of an equal key, swaps itself in as head (`AtomicExchange`) and links the old head.
- Slots only go from empty to occupied, and an occupied slot's key never changes. So rows with equal keys walk the same slots and meet at one slot: each key occupies exactly one slot.
- Probe, expand and mark find the key's slot, then walk its chain. The duplicate count (which decides `unique()` and D2 lookups) counts rows in chains of two or more.

Q7's table now builds in 1.2 ms. The plan shows `table=device_key_chained_hash`.

### Taking ownership of output re-validated every array

`SharedResources::own` (and `output`) rebuild each output array so that its buffers hold the output reservation. The rebuild called `ArrayDataBuilder::build`, which validates the whole array again, including a UTF-8 check of every string view. That cost about 100 µs per 8192-row batch: Q18 spent 73 of its 117 ms of join output there.

The rebuilt array has the same bytes at the same addresses, lengths and offsets as an array that was already valid, so it now uses `build_unchecked`. The host byte total is also kept as a running sum instead of being summed over every live buffer on each call.

### View columns repeated one buffer per batch

Concatenating view arrays keeps each input batch's data buffers. In Q18, the 6M-row build side of the LeftSemi join references one `c_name` buffer 733 times, and Q21 has 2820 references to 6 buffers. `compact_views` used to copy all the strings (`gc`) once a column had more than 8 buffers. It now drops repeated buffers first, remapping the view indices without copying any strings, and copies only when more than 8 distinct buffers remain.

## Per-join results

SF 1, Metal, 1 partition:

| Join | Phase | Before | After |
|---|---|---|---|
| Q7 `c_nationkey = n_nationkey` (145.7K build rows, 2 keys) | table | 157–162 ms | 1.2 ms |
| Q18 Inner `o_orderkey = l_orderkey` (6M pairs) | output | 117 ms | 50 ms |
| Q18 Inner `c_custkey = o_custkey` (1.5M pairs) | output | 38 ms | 10 ms |
| Q21 Inner `s_suppkey = l_suppkey` (3.79M pairs) | output | 75 ms | 15 ms |
| Q21 Inner `l_orderkey = o_orderkey` (1.83M pairs) | output | 31 ms | 9 ms |
| Q18 LeftSemi (6M build rows) | prepare | 86–112 ms | 60–67 ms, of which the concatenation is 42–46 ms |

## Per-query results

SF 1, Metal, 1 partition, `examples/tpch.rs` (throughput preset with every placement on the device). The baseline is G7. The table shows the median of 3 alternating runs, with load average 3–6 on 8 cores; the DataFusion column is the median over both builds.

| Query | DataFusion | G7 | G8 | Ratio |
|---|---|---|---|---|
| Q1 | 242.1 | 57.1 | 57.6 | 1.01 |
| Q2 | 21.9 | 44.3 | 40.0 | 0.90 |
| Q3 | 37.1 | 73.5 | 72.4 | 0.99 |
| Q4 | 39.0 | 66.2 | 58.9 | 0.89 |
| Q5 | 79.6 | 75.0 | 75.0 | 1.00 |
| Q6 | 56.7 | 34.1 | 36.3 | 1.06 |
| Q7 | 170.2 | 404.9 | 215.7 | 0.53 |
| Q8 | 52.1 | 103.0 | 81.5 | 0.79 |
| Q9 | 133.3 | 187.0 | 166.1 | 0.89 |
| Q10 | 71.7 | 130.0 | 106.5 | 0.82 |
| Q11 | 13.1 | 45.3 | 44.6 | 0.98 |
| Q12 | 68.0 | 74.6 | 68.1 | 0.91 |
| Q13 | 89.1 | 98.9 | 94.9 | 0.96 |
| Q14 | 12.4 | 48.3 | 48.5 | 1.00 |
| Q15 | 24.8 | 61.4 | 60.9 | 0.99 |
| Q16 | 20.2 | 39.5 | 29.2 | 0.74 |
| Q17 | 155.1 | 95.3 | 86.8 | 0.91 |
| Q18 | 777.8 | 542.7 | 377.5 | 0.70 |
| Q19 | 68.3 | 100.0 | 75.0 | 0.75 |
| Q20 | 63.3 | 119.8 | 102.2 | 0.85 |
| Q21 | 200.9 | 608.2 | 345.2 | 0.57 |
| Q22 | 17.6 | 29.3 | 26.5 | 0.90 |
| **Total** | **2414.2** | **3038.4** | **2269.4** | **0.75** |

All times are in ms. The adapter's total is now below DataFusion's. It is faster on Q1, Q5, Q6, Q17 and Q18, and the largest remaining gaps are Q21, Q7, Q3, Q14 and Q11.

## What is left

- **Row fragments over lineitem.** In Q21 and Q14, each lineitem filter fragment (6M rows) has about 70 ms of wall time but 22–25 ms of worker time. The rest is host work around the requests: concatenating requests, uploading, and gathering the output. DataFusion runs all of Q14 in 12 ms. The throughput preset keeps row fragments on CPU, so this matters only when they are placed on the device.
- **Build concatenation.** Concatenating the build side is 42–46 ms for Q18's 6M rows. DataFusion pays the same cost. Avoiding it would mean keeping the build side as a list of batches and gathering across them.
- **Probe key upload.** Q21's LeftSemi probes all of lineitem (6M rows), and its device phase (49 ms) is mostly uploading the keys.

## Tests

- `tests/join.rs::low_cardinality` (CPU and Metal):
  - 200K build rows over 3 keys, checked against the nested-loop oracle for pairs, first matches, marks and the duplicate count.
  - Uniqueness of a two-row build, with distinct keys and with equal keys.
- The existing join table tests (unique, duplicates, edges, marks) pass on the chained table.
- `compact_views_drops_repeated_buffers`: slices of one array, concatenated, compact to one buffer with equal values.
- TPC-H matches DataFusion in every configuration checked.
