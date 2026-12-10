# TPC-H G8: device join gaps, third batch (2026-12-09)

After the [second G8 batch](tpch-g8-device-concurrency.md), the slowest queries relative to DataFusion were join-heavy. This batch first asks when a device join beats DataFusion's CPU join, then makes the probe of non-unique join tables scale with the matches instead of with the probe.

## Device joins against CPU joins

The `tpch` example now takes `--cpu-joins`. It keeps every other placement on the device and moves only the joins to DataFusion. This is TPC-H SF 1 on Metal, 3 runs, medians in ms, before this batch's change:

| | DataFusion | device joins | CPU joins |
|---|---|---|---|
| 4 partitions | 1059 | 1616 | 1300 |
| 1 partition | 2421 | 2332 | 2488 |

- **4 partitions:** CPU joins are 20% faster overall, and no query is meaningfully slower with them. DataFusion probes a `CollectLeft` join on every partition in parallel on the CPU, while the device joins share one GPU.
- **1 partition:** device joins win overall, almost entirely from Q18 (396 vs 775 ms), Q17 and Q19. Q2, Q8, Q9, Q11, Q12, Q13 and Q21 are still 20–58% faster with CPU joins.

The throughput preset already keeps joins on the CPU (`Placement::Cpu`). Only this example forces them onto the device.

## Where a device probe spends its time

A probe of a unique table (one upload, one kernel, one readback) costs about 250 µs fixed per call. Beyond that, it was measured with GPU timestamps:

| Probe rows | Build rows | Kernel | Transfers and decode |
|---|---|---|---|
| 3.2M | 10K | 1.9 ms (0.58 ns/row) | ~1.5 ns/row |
| 3.2M | 1.5M | 8.1 ms (2.5 ns/row) | ~1.5 ns/row |

So small joins pay mostly for transfers and the fixed cost. In Q2 and Q11 every join is of that kind, which is why CPU joins win there.

Tables with repeated keys were much more expensive. Q21's two large non-unique joins probe 19.4M rows. Only 6–11% of them match, and 70–94% of those match exactly one build row. Yet the probe:

- read back a first-match word and a match count for every probe row;
- built offsets for all of them on the host;
- uploaded an offset for every probe row;
- ran a second kernel over all of them.

At 1 partition that path took 225 ms of Q21, 146 ms of Q9 and 47 ms of Q12.

## Compacted probe for repeated keys

A new `Compact` kernel walks each probe row's chain, as before. A row with matches then takes the next entry of a list with one atomic add and writes (row, first match, match count) there. The host:

- reads the list length, then only that prefix of the list;
- puts the entries in probe row order: placed by row in one pass when the list is dense, sorted when it is sparse;
- finishes every row with one match directly.

A second kernel, `ExpandRows`, runs only over the rows with several matches and writes their pairs. The probe keys are uploaded once for both passes, where the old expand pass uploaded them again. The result is the same pairs in the same order as before: probe-ordered, and in chain order within a row.

The old count plane and the per-probe-row `Expand` stage are gone; the `Probe` stage now serves unique tables only.

A first version ordered the list with a comparison sort, which took 46 ms of Q21 over 2.5M entries (74 calls). The linear placement replaced it. In that first version, Q21's non-unique joins at 1 partition spent 66 ms waiting for the compact kernel, 14 ms reading lists and 53 ms expanding multi-match rows.

## Results

TPC-H SF 1 on Metal, device joins, 3 runs, medians in ms:

| | DataFusion | before | after | ratio |
|---|---|---|---|---|
| 4 partitions | 1059 | 1578 | 1470 | 0.93 |
| 1 partition | 2396 | 2294 | 2234 | 0.97 |

The largest changes: Q18 at 4 partitions 275 → 192 ms (now below DataFusion's 207 ms), Q9 −8% (4 partitions) and −9% (1 partition), Q21 −15% and Q12 −9% at 1 partition. All 22 queries return correct results.

## What is left

- **Waits across lanes.** A join table's buffers belong to the stream of the lane that built it. A probe on another lane waits for an event on that stream, which also covers unrelated work running there. In Q9 at 1 partition, the compact kernel took 83 ms from launch to completion with 4 lanes and 46 ms with 1 lane, for 9 ms of GPU time. Ordering per buffer rather than per stream would need a CubeCL change.
- **Per-call overhead.** Even on one lane, about 1.5 ms per probe call remains beyond GPU time and the known ~350 µs sync. It is not yet explained.
- **Selective unique probes** still read back a word per probe row. Q21's unique probes take 50 ms at 1 partition. The same compaction would help when few rows match, at the cost of one more round trip.
- With 4 partitions, CPU joins are still faster than device joins overall (1300 ms vs 1470 ms with this change).

The [fourth batch](tpch-g8-join-lock-keys.md) later removed two more costs: probes of one table no longer wait for each other, and probe keys are no longer copied before the upload.

## Tests

- `tests/join.rs` (CPU and Metal) checks the pairs against a nested-loop oracle and asserts probe order. It covers duplicates, low cardinality, unique builds, NULL keys and two-column keys, which now exercise the compacted path.
- `probe_ordered_sorts_sparse_and_dense_lists` covers both ordering branches.
- TPC-H: all 22 queries return correct results at 1 and 4 partitions.
