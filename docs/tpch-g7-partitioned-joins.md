# TPC-H G7: Partitioned hash joins and partitioning after a device GROUP BY (2026-12-09)

G7 from the [status doc](tpch-status.md): with `target_partitions = 4`, DataFusion plans some hash joins in `Partitioned` mode (both sides hash-repartitioned on the join keys), and `CubeHashJoinExec` only accepted `CollectLeft`. Working on it turned up a correctness bug on main at SF 1 with 4 partitions.

## Bug: a device GROUP BY under a Partitioned join

`CubeGroupAggregateExec` emits one partition (`UnknownPartitioning(1)`). The `AggregateExec(FinalPartitioned)` it replaces emits `Hash(keys, 4)`. A `Partitioned` join above it requires both children hash-partitioned with the same count, so on main, TPC-H Q15 and Q17 at SF 1 with 4 partitions failed planning:

```
Internal error: HashJoinExec requires children [0, 1] to be co-partitioned.
```

At SF 0.1, DataFusion plans those joins `CollectLeft`, so the bug did not show. The rewrite now puts a `RepartitionExec` with the original hash partitioning back above a device GROUP BY whose replaced node was hash-partitioned (`keep_hash_partitioning` in `exec.rs`). This costs one hash repartition of the groups.

## Partitioned mode in `CubeHashJoinExec`

- Probe partition `i` joins a device table built from build partition `i` alone, as DataFusion does. The plan properties stay the original join's, so parents see the same partitioning.
- Builds are kept per build partition: a `CollectLeft` join has one build shared by every probe stream; a `Partitioned` join has one per partition.
- Joins that emit build rows (left outer, full, left semi/anti) emit them when their own probe stream ends: each build has exactly one probe stream.
- `check_join` accepts `Partitioned` when both sides have the same partition count (and still rejects `Auto`).
- D2 lookups are unchanged: they fuse only joins with one probe partition.
- The plan shows `builds=partitioned`.

## Placement policy

At 4 partitions, DataFusion runs a Partitioned join on all partitions in parallel, and these are the large joins (Q18 orders × lineitem, Q13 customer × orders). On the device they are slower, because each probe request uploads its keys and gathers its output on the host (G8).

SF 1, Metal, 4 partitions. Minimum of 3 alternating runs, load 2–11:

| Query | Joins on CPU (main) | Partitioned joins on the device |
|---|---|---|
| Q4 | 48 ms | 58 ms |
| Q5 | 58 ms | 83 ms |
| Q12 | 40 ms | 60 ms |
| Q13 | 28 ms | 41 ms |
| Q18 | 221 ms | 272 ms |
| Q22 | 16 ms | 20 ms |

`AdapterOptions::with_partitioned_joins(bool)` controls this. The default is `true`: `with_join_placement(Device)` places every supported join. The throughput preset sets it to `false`. Since phase 0 of the [December roadmap](roadmap-2026-12.md) the preset still places Partitioned semi and anti joins (`with_partitioned_semi_joins(true)`): at TPC-H SF 10 with 8 partitions, Q4 ran 19% and Q22 8% faster. With the preset, these queries match main within noise (Q4 52 / 49 ms, Q5 59 / 59, Q12 40 / 40, Q13 31 / 29, Q18 207 / 202, Q22 16 / 16), and Q15 (56 ms) and Q17 (75 ms) now run.

`examples/tpch.rs` uses the preset; `--partitioned-joins` places Partitioned joins too.

## Tests

`tests/datafusion_join.rs::partitioned` (CPU and Metal). It forces Partitioned mode with `hash_join_single_partition_threshold(_rows) = 0` and 4 partitions, and runs against DataFusion:
- The inner-join queries, semi/anti and outer joins with and without filters, and joins below device aggregates. Inner, Left, Right, Full, LeftSemi, LeftAnti, RightSemi and RightAnti are all covered.
- A device GROUP BY on either side of a Partitioned join. This test fails without the `keep_hash_partitioning` fix.
- `with_partitioned_joins(false)` keeps the join on CPU.

TPC-H matches DataFusion in every configuration:
- Metal: SF 0.1 with 1 and 4 partitions (with and without `--partitioned-joins`), and SF 1 with 1 and 4 partitions (with and without).
- CPU backend: SF 0.01 with 1 and 4 partitions.

At SF 0.1 with 4 partitions and `--partitioned-joins`, every join of Q4, Q10 and Q12 is on the device.

## A verification note

The configuration loops used for G3 and G4 ran in zsh with an unquoted `$c`, which zsh does not split. The example got one argument, printed its usage and exited, so those loops ran no queries. The configurations were re-run here, and the merged main passes the CPU backend at 1 and 4 partitions and SF 0.1 with 4 partitions. Neither doc claimed SF 1 with 4 partitions, and that is where the bug above was.
