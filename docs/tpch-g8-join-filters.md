# TPC-H G8: semi/anti join filters on the device, fifth batch (2026-12-10)

The [GPU join survey](gpu-join-survey.md) proposed two items for join filters:

- item 3, a min/max rewrite of semi/anti joins with one comparison;
- item 2, evaluating the residual filter on the device.

This batch does item 2 for left semi and left anti joins. Item 3 turned out not to fit Q21, the query it was meant for.

## Why not the min/max rewrite

The rewrite turns `EXISTS (… b.k = a.k AND b.x <> a.x)` into a unique lookup of `min(b.x)` / `max(b.x)` per key. It needs the side that is asked about (`b`) to be the build side, so the table can store one min/max per key.

In Q21's plan the joins are `LeftSemi` / `LeftAnti`:

- the build side is `l1`, the main pipeline;
- the probe side is `l2` / `l3`, all of lineitem.

So `b` is the probe side. A rewrite would first group 6M probe rows by `l_orderkey`, which costs no less than the join.

Q17 and Q20 have the same orientation, and the other side of the comparison is an expression over an aggregate.

The rewrite remains possible for `RightSemi` / `RightAnti` joins, where the build side is asked about. TPC-H has none.

## The filtered mark kernel

Without a filter, a left semi/anti join marks build rows on the device:

- the `Mark` kernel runs one lane per probe row;
- each lane walks its key chain and stores `visited[build row] = 1` for every match;
- the visited plane is read back once, at the end.

With a filter, the join used the general path instead:

- read back every matching (probe row, build row) pair;
- `take` both sides' filter columns on the host;
- evaluate the filter;
- mark a host bitmap.

For Q21 that is millions of pairs per query.

The filter now runs inside the mark kernel:

- `JoinPairFilter` holds the translated filter program and which of its columns belong to the build side.
- `define_filtered_mark` declares the filter's inputs first, then the mark ABI.
- For each chain match `q` of probe row `i`, the kernel evaluates the program with `emit_scalar_at`: build columns are read at row `q`, probe columns at row `i`.
- It stores 1 only when the result is TRUE. A FALSE or NULL result does not mark.

`emit_scalar_at` is `emit_scalar` with a row index per column. `emit_scalar` now calls it with one index for all columns.

On the DataFusion side:

- `DeviceFilter::try_new` translates the join's filter with the existing expression translator.
- It requires a left semi/anti join, a program with no row errors (no checked arithmetic) and no dictionary columns, and columns from both sides.
- The build-side filter columns are uploaded once, with the table.
- The probe-side columns are uploaded with each probe request.
- No pair leaves the device. The end of the join reads the visited plane as for unfiltered joins.

The plan shows such joins as `filter=device_mark`. Other filters keep `filter=host_pairs`.

## Coverage

| Query | Join | Filter | Placement |
|---|---|---|---|
| Q21 | LeftSemi `l1 ⋉ l2` | `l2.l_suppkey <> l1.l_suppkey` | device |
| Q21 | LeftAnti `l1 ▷ l3` | `l3.l_suppkey <> l1.l_suppkey` | device |
| Q17 | LeftSemi | `CAST(l_quantity AS Decimal128(30, 15)) < 0.2 * avg(l_quantity)` | host: the 38-digit decimal is not proven to fit i64 |
| Q20 | LeftSemi | `CAST(ps_availqty AS Float64) > 0.5 * sum(l_quantity)` | host: Float64 has no device type on Metal |

The tests add filtered semi/anti joins over:

- nullable Int64, Date32 and Decimal columns;
- `OR`;
- a self join.

They also check that a string filter stays on the host.

## Results

TPC-H SF 1 on Metal, device joins. Base is the [fourth batch](tpch-g8-join-lock-keys.md) and new is this change. Each run waited for the 1-minute load to fall below 5, and base and new alternated.

All 22 queries, 3 runs each, median of the per-query medians, in ms:

| | DataFusion | base | new | ratio |
|---|---|---|---|---|
| 4 partitions | 1043 | 1350 | 1368 | 1.01 |
| 1 partition | 2354 | 2281 | 2061 | 0.90 |

Neither total isolates this change:

- At 4 partitions the per-run totals overlap: base 1315–1390 ms, new 1352–1507 ms.
- At 1 partition, queries without a filtered semi/anti join also got 14–24% faster (Q3, Q10, Q11, Q12), so part of the gain is load drift between the runs.

Q21 is the only query whose plan changed. It was run 6 more times at each partition count, alternating. In ms:

| | base median | new median | ratio | base min | new min |
|---|---|---|---|---|---|
| 4 partitions | 177 | 156 | 0.89 | 159 | 150 |
| 1 partition | 284 | 254 | 0.89 | 248 | 235 |

Q21 gets about 11% faster by median at both partition counts. The minimums move less, by 5–6%, which is within the noise of this machine. Q17 and Q20 did not change; their filters still run on the host.

## Not done

- Filters of inner, outer and right semi/anti joins still read pairs back. They need the filter in the `Compact` / `ExpandRows` kernels, and for inner and outer joins a device gather of the output columns.
- Q17's filter needs Decimal128 arithmetic beyond i64, and Q20's needs Float64.
