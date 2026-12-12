# TPC-H G8: concurrent probes and shared join keys, fourth batch (2026-12-09)

After the [third G8 batch](tpch-g8-join-gaps.md), a review of the join path found two host-side costs that the [GPU join survey](gpu-join-survey.md) had not listed. Both are removed here.

## Probes of one table ran one at a time

A `CollectLeft` join builds one device table and shares it among all its probe streams. The table sat behind a `Mutex`. Each worker took the lock inside its device request, after taking a gate permit and a lane, and held it through the whole synchronous probe:

- uploading the probe keys;
- the kernels;
- the readbacks;
- ordering the match list.

With 4 probe partitions, the probes of one join therefore ran one at a time. A waiting worker also held a permit and a lane that other requests could have used.

The lock protected nothing:

- `DeviceJoinTable` is `Send + Sync`, and every probe method takes `&self`.
- A probe writes only buffers it allocates itself.
- The one shared plane that is written, the device visited plane of left semi/anti joins, is written only with 1. So concurrent marks give the same result in any order.
- The host visited bitmap has its own lock.
- The fused lookup's payload has its own lock.

`Build.table` is now the table itself.

## Probe keys were copied twice before the upload

`evaluate_keys` copied each Int32 / Date32 / Int64 key column out of its Arrow array (`values().to_vec()`). The upload then copied it again into owned, aligned storage before CubeCL wrote it into the Metal buffer.

The aggregate and fragment inputs had already avoided this. They hand CubeCL the Arrow buffer as a shared owner (`Bytes::from_shared`), and CubeCL reads it in place.

The join keys now do the same:

- `KeyData` holds the arrays' `ScalarBuffer`s.
- `JoinKeys` carries an owner per column.
- `Executor::upload_key` uploads a column in place when its owner covers exactly its values.
- A Decimal key is still narrowed to i64, but into a buffer that is then shared, not copied again.
- `JoinKeys` built without owners, through `JoinKeys::new`, copy as before.

## Results

TPC-H SF 1 on Metal, device joins, `main` (base) against this change (new). Each run waited for the 1-minute load to fall below 5, and base and new alternated. Other users' jobs still caused spikes: DataFusion's own Q18 time varied between 220 and 1293 ms within one set. So the table shows both the median and the minimum of 3 runs, in ms.

| | DataFusion (median) | base median | new median | base min | new min |
|---|---|---|---|---|---|
| 4 partitions | 1160 | 1538 | 1503 | 1456 | 1321 (0.91) |
| 1 partition | 2904 | 2996 | 3139 | 2682 | 2375 (0.89) |

The 1-partition medians include load spikes in both columns. Q21 at 1 partition, for example:

- base: 406, 428, 475 ms;
- new: 305, 678, 856 ms.

To check that set, Q8, Q12, Q14, Q19 and Q21 were run 6 more times at 1 partition, alternating. Medians:

| | base | new | ratio |
|---|---|---|---|
| Q8 | 72 | 66 | 0.92 |
| Q12 | 59 | 59 | 0.99 |
| Q14 | 44 | 41 | 0.91 |
| Q19 | 89 | 77 | 0.86 |
| Q21 | 356 | 303 | 0.85 |

Each version had 2 spiked runs out of 6, above 1 s for Q21. Without them the ranges do not overlap: base 304–374 ms, new 282–315 ms.

The changes larger than the noise:

- **Q21:** −21% at 4 partitions (minimum 217 → 171 ms) and −15% at 1 partition.
- **Q9:** −17% at 4 partitions (97 → 80 ms).
- **Q7:** −20% at 4 partitions (158 → 127 ms).
- **Q17:** −17% at 4 partitions (77 → 64 ms).

Queries with no join (Q1, Q6) moved by up to ±10% between sets, which is the noise floor of this machine. All 22 queries returned correct results in every run.

With one partition, no two probes share a table, so the gains there come from the key copies. With 4 partitions, both changes apply. The two were not measured separately.

## What is left

The [third batch's list](tpch-g8-join-gaps.md#what-is-left) still applies:

- waits across lanes;
- the unexplained per-call overhead;
- selective unique probes that read back a word per row;
- CPU joins being faster overall with 4 partitions.

The [GPU join survey](gpu-join-survey.md) orders the larger changes. Next are a min/max rewrite for Q21's semi/anti joins, and join filters evaluated on the device.

## Tests

- `datafusion::join::tests::join_keys_share_the_key_arrays_buffers`:
  - Int32 and Int64 keys, the Int32 array an offset slice, point at the arrays' own values;
  - every column's owner covers exactly its values;
  - a Decimal key is narrowed.
- The existing join tests cover concurrent probes of one table:
  - `tests/datafusion_join.rs` with 4 probe partitions, including left semi/anti visited marks and the Q21-like self-join;
  - `tests/tpch.rs` at 4 partitions.
