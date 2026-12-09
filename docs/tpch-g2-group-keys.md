# TPC-H G2: Int64 / Date32 / Decimal GROUP BY keys and dictionary lineage through joins (2026-12-09)

This is G2 from the [status doc](tpch-status.md). `CubeGroupAggregateExec` used to accept only two kinds of key: Int32 expressions, and string columns that come straight from a snapshot scan. The 15 AggregateExec nodes in TPC-H that group on Int64, Date32 or Decimal keys, or on string columns above a join, all stayed on CPU, so D2 fusion (aggregate plus lookup) never triggered once.

## Contract

### Key types

The device group table's keys are I32 words (at most 16). A new key type is encoded into one or two words:

| Key | Words | Encoding | Decoding (`KeyOutput`) |
|---|---|---|---|
| Date32 | 1 | The day number itself | `Date32` |
| Int64 / Decimal128 (p ≤ 18) with a proven range of span < 2^32 | 1 | `LowWordBiased(x - lo)` = x - lo - 2^31, with the offset bound as a parameter | `Narrow`: x = word + lo + 2^31 |
| Other Int64 / Decimal128 (p ≤ 18) | 2 | `HighWord(x)`, `LowWordBiased(x)` | `Wide`: x = high·2^32 + low + 2^31 |

- The range proof uses the same D0 lineage as MIN / MAX narrowing (snapshot min / max, joins, filters). For example, the range of `CAST(int32 AS BIGINT)` is always provable, so it takes one word.
- Both encodings are injective, so groups match the original values one to one. NULL is a group of its own, as it was before.
- A Decimal key's output keeps its precision and scale.
- The total word count is still capped at `MAX_GROUP_KEYS = 16`. Over the cap, the plan is rejected as `fragment_limit`.
- Any other type (Float64, Utf8 computed by an expression, Decimal with p > 18, and so on) is still rejected as `unsupported_type`.

### Dictionary lineage

`snapshot_arrays` used to look through repartitions and coalesces only. It now also follows the original column back through the following operators to the snapshot column, and uses that column's dictionary:

- `FilterExec` (including its projection).
- A plain-column `ProjectionExec`.
- `CubeExec`.
- Either side of a `CubeHashJoinExec` / `HashJoinExec`, following the join's output column origins. Mark columns are not followed.
- The plain-column keys of an `AggregateExec` / `CubeGroupAggregateExec`.

These operators only drop rows or add NULLs (outer joins), so every value is in the snapshot dictionary. If a value turns out not to be in the dictionary, the snapshot has changed, and execution reports an error, as before.

Values that pass through a join's `take` are no longer slices of the snapshot, so encoding misses the slice cache and falls back to encoding by value. That path used to binary search the sorted dictionary (about 17 long-string comparisons per row). It now uses an open-addressing hash index built on first use, so each row costs one hash and one comparison.

### Bounds and lineage through device aggregates

`row_bound`, `column_ranges` and `unique` now look through `CubeGroupAggregateExec` and `CubeAggregateExec` into the original aggregate subtree. Without this, two-level aggregates such as Q13 failed at execution with `unknown_aggregate_bound`: the inner aggregate ran on the device first, and the outer aggregate's input bound could no longer be found.

### Device memory reserved as the table grows

Each grouped aggregate used to reserve its whole `table_bytes` when its stream opened: the peak at the cap, up to half the shared device limit. Q18 runs two aggregates, an outer one and an inner one inside the semi join, and together with the join table at SF 1 they went over 256 MiB, failing with `shared device_bytes`.

Now:

- When the stream opens, only the initial table is reserved, through `DeviceHold`.
- Before each grow, the reservation is raised to the grow's peak (old table plus new table).
- If the raise is refused, the aggregate does not fail. It keeps the current size and spills to the host when the table fills. The `group_grows_denied` metric counts these refusals.

### Host spill

The spill used to be stored as `HashMap<Vec<Option<i32>>, Vec<AggregateValue>>`, which allocates twice for every group. It is now columnar:

- One column per key word and one per aggregate state.
- Keys of up to three words are packed into a `u128` (33 bits per word) and use a multiply-xorshift hash. Wider keys fall back to `Vec` keys.
- On merge, an existing group's states are folded in place one value at a time (`merge_one`).

For Q18's inner aggregate (1.5M groups, 4 spills), worker time dropped from 947 ms to 153–176 ms.

## Correctness

- `tests/datafusion_group_keys.rs`. The data has Int64 values in a narrow range and values across the full range (including i64::MIN / MAX, -1 and 0), plus Date32, Decimal(15,2), Utf8View and Int32 columns, all with NULLs:
  - `typed_keys`:
    - Each new key type on its own, and mixed with string and Int32 keys.
    - Checks that the word count (`keys=`) matches narrow vs. wide.
    - A `CAST(int32 AS BIGINT)` key.
    - Int64 / Decimal MIN / MAX next to a Date32 key.
  - `spilled_keys`: a 1024-group table holding about 3000 groups, so it spills to the host. Covers packed keys (2 and 3 words) and wide keys (7 words).
  - `joined_strings`:
    - The string key comes from a join's build side.
    - From the probe side plus a filter.
    - From a LEFT JOIN (NULL names for unmatched rows).
    - Two-level aggregates, both on the device: the outer key is the inner COUNT (the Q13 shape), or the inner string key.
  - Every case compares row by row against DataFusion CPU and asserts that no AggregateExec is left on CPU.
- `tests/datafusion_group.rs`: `placement` used to assert that Int64 keys stay on CPU. That item is now removed; ROLLUP and grouping sets still stay on CPU.
- `resources.rs`: `device_holds_grow_on_demand_and_release`.
- TPC-H: all 22 queries match DataFusion at SF 0.1 (1 and 4 partitions), SF 1 (Metal) and SF 0.01 (CPU backend).

## TPC-H coverage

SF 0.1, 1 partition:

- 13 more grouped aggregates moved onto the device: Q2, Q3, Q4, Q5, Q10, Q11, Q13 (both levels), Q15 (both), Q16, Q17, Q18 (both), Q20 and Q21.
- `GROUP BY key must be Int32 or a string column` and `string GROUP BY key without a snapshot dictionary` are both down to 0.
- D2 fusion (`join_lookup=fused`) now triggers in TPC-H for the first time, in Q2, Q3 and Q11.

Grouped aggregates still on CPU:

- Q7, Q8, Q9: keys are `EXTRACT(YEAR)` (G4).
- Q12: `CASE` on a string inside the aggregate.
- Q14: `LIKE` (G3).
- Q16: the outer `COUNT(DISTINCT)` aggregate (DISTINCT modifier).
- Q22: global AVG has a different output type / nullability.

## Performance

SF 1, Metal, 1 partition. Base is the pre-G2 b4687bb build. The two binaries ran alternately, twice each, and the table shows the minimum. Load was 6–10.

| Query | DataFusion | base | G2 | Change |
|---|---|---|---|---|
| Q2 | 22 ms | 42 ms | 40 ms | Aggregate on device + fusion |
| Q3 | 36 ms | 86 ms | 98 ms | Aggregate on device + fusion |
| Q4 | 37 ms | 67 ms | 63 ms | |
| Q5 | 79 ms | 84 ms | 80 ms | |
| Q10 | 66 ms | 100 ms | 148 ms | Dictionaries for 4 customer string columns (150k values each) are built during planning |
| Q11 | 14 ms | 37 ms | 36 ms | |
| Q12 | 68 ms | 110 ms | 88 ms | No new device node; noise |
| Q13 | 84 ms | 101 ms | 92 ms | |
| Q15 | 26 ms | 92 ms | 59 ms | |
| Q16 | 22 ms | 31 ms | 34 ms | |
| Q17 | 144 ms | 118 ms | 89 ms | |
| Q18 | 762 ms | 551 ms | 695 ms | Inner aggregate has 1.5M groups, exceeds the table cap and spills |
| Q20 | 62 ms | 103 ms | 199 ms | Inner aggregate: 6M rows into 543k groups |
| Q21 | 197 ms | 508 ms | 503 ms | |

Conclusions:

- **Low and medium cardinality wins**: Q15, Q17 and Q13 are 10–35% faster.
- **High cardinality loses**: when there are hundreds of thousands to millions of groups, the device hash table's random access plus host spilling is slower than DataFusion's hash aggregate.
  - Q18's inner aggregate needs a table of about 175 MB, more than one aggregate's 128 MiB budget, so it has to spill. With `TPCH_DEVICE_MIB=1024` it does not spill and Q18 is 577 ms, about the same as CPU.
  - Before the columnar spill this G2 change made Q18 1374 ms; it is now 695 ms.
- **First by-value encode of a long string column**: Q10's extra time is mostly spent building dictionaries during planning, sorting 150k strings in each of 4 columns. The engine caches dictionaries, so repeated queries on the same snapshot don't pay for this again. The example's single process is a cold cache.
- Grouped aggregates are placed on the device only when the user opts in (`with_group_aggregate_placement(Placement::Device)`). The defaults are unchanged.

## Follow-ups

- **Placement for high-cardinality groups** (done: see [groups bound and high-cardinality placement](tpch-group-cardinality.md)): when the proven group bound (the smaller of the input row bound and the product of the key domains) is far above the table cap, or above an empirical threshold, keep the aggregate on CPU. This changes the meaning of `Placement::Device`: the existing `spills` / `grows` tests deliberately put high cardinality on the device, so it needs its own decision.
- **Dictionaries of high-cardinality string columns**: for columns like c_comment that are nearly unique, building a dictionary is not worth it. Options are a cardinality threshold, or hashing strings straight into key words.
