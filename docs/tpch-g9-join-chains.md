# TPC-H G9: join chains as row IDs (2026-12-12)

A device join hands its output to the next operator fully materialized. The probe reads its (build row, probe row) pairs back, and the host gathers every projected column of every pair with Arrow `take`. When the next operator is another device join, that join then concatenates the batches it received and evaluates its keys from them.

Across a chain of joins this work is wasted when a later join drops most of the rows. Per-join output rows on TPC-H SF 1 with one partition:

| Query | rows out of each join, bottom up |
|---|---|
| Q18 | 6.0M → 399 (the semi join on the large-order keys) |
| Q21 | 3.8M → 1.8M → 76K |
| Q7 | 1.8M → 146K → 6K |
| Q5 | 910K → 36K |

On main, host prepare and output (concatenation and gathers) were 33% of Q18, 21% of Q7, 18% of Q9 and 16% of Q21.

LingoDB defers gathers the same way: its `PullGatherUp` pass moves column loads above joins, so that a load reads only the rows that reach it. The [GPU join survey](gpu-join-survey.md) (item 1) describes the device-resident form used by Crystal, cuDF and Eiger. This batch is the host-side half: row IDs stay on the host, and the probes are the same device operations as before.

## Chains

A `CubeHashJoinExec` is *chainable* when:

- each input and the output have one partition;
- its device operation yields rows without reading payload columns:
  - inner joins without a filter (pairs);
  - right semi/anti joins without a filter (the first match of each probe row);
  - left semi/anti joins that mark build rows on the device, with or without a device filter.

A chainable join whose input is another chainable join is a *chain top*. It no longer streams. Its `execute` evaluates the chain bottom up instead (`src/datafusion/join/chain.rs`):

- An input that is not a chained join is collected as it comes, without concatenation.
- An inner join keeps its pairs: a relation (left, right, build IDs, probe IDs, projection).
- A semi or anti join keeps the IDs of the rows it keeps: a relation (input, IDs, projection).
- A column of a relation at some rows composes the IDs down to an input column, and gathers only there.
- Each join reads only the columns its keys and its device filter use, at all of its input rows. It builds its device table from them and probes with them. The probe requests of one join run concurrently, up to the engine's device gate.
- The top gathers its output columns for its output rows, one `batch_size` batch at a time.

A gather of a few rows (under 1/8 of an input) picks them out of the input's batches with `interleave`. A larger gather takes from the column, which is concatenated once per input and cached.

The joins below the top keep their own metrics. `join_build_collect_ns` covers both inputs, `join_build_prepare_ns` covers the key column gathers, and `join_probe_device_ns` covers the device probes. The top also reports `join_chain_joins`, the number of joins it evaluated, itself included.

`AdapterOptions::with_join_chains(false)` turns chains off.

Unchanged:

- Joins with more than one partition still stream.
- A chain collects its inputs whole, both build and probe sides. A streaming join collects only its build side and streams its probe side.
- Outer joins and joins with host filters still stream.
- A join that feeds a fused lookup (D2) is still driven by the group aggregate, so it is never a chain top.

## Results

TPC-H SF 1, Metal (M1), 1 partition, on top of the key-only semi/anti build (#155):

- one binary, chains on (`with_join_chains(true)`) vs off;
- three fresh processes per variant, each a first run plus 10 warm runs, in rotated order;
- load average 2–10 (other sessions were running on the machine);
- the table shows each process's warm median, in ms.

| Query | off | on | change |
|---|---|---|---|
| Q5 | 88 / 76 / 78 | 49 / 46 / 46 | −41% |
| Q7 | 195 / 191 / 168 | 122 / 110 / 108 | −43% |
| Q8 | 67 / 66 / 62 | 38 / 37 / 36 | −44% |
| Q9 | 145 / 153 / 133 | 109 / 101 / 102 | −29% |
| Q18 | 286 / 283 / 249 | 209 / 184 / 195 | −31% |
| Q21 | 228 / 213 / 205 | 146 / 135 / 139 | −35% |
| Q3 | 70 / 80 / 58 | 54 / 50 / 41 | −30% |
| Q11 | 34 / 32 / 36 | 30 / 37 / 31 | −8% |
| Q2 | 49 / 47 / 43 | 45 / 44 / 42 | −5% |
| Q10 | 69 / 70 / 70 | 75 / 79 / 62 | +7% (see below) |
| Q1 (control, no joins) | 57 / 55 / 58 | 58 / 60 / 56 | +2% |

Where the time went, in Q7:

- Host prepare and output across its joins fell from 66 ms to 30 ms.
- The 1.8M-row and 146K-row intermediates are no longer gathered. Only the 6K output rows are.

In Q18:

- The 6M-row orders ⋈ lineitem output is never gathered.
- The semi join keeps 399 rows, and the top gathers those alone (0.3 ms).

**Q10** regressed in this run. Its chain top gathers customer's strings (`c_comment`, `c_address`) at build-side row IDs, which are spread over every batch. Picking them with `interleave` kept the data buffers of all those batches, so `compact_views` copied the strings again for every output batch. This is the same cost that made #145 slower.

Picks of strings and binaries now fall back to taking from the concatenated column whenever the batches they touch hold more data buffers than `compact_views` keeps. With that change, Q10's host prepare and output total 20.2 ms with chains on, against 17.6 ms off. Later end-to-end runs were too noisy (load 10–30) to measure Q10 itself again.

All 22 queries match DataFusion with chains on. Twelve of them have a chain top: Q2, Q3, Q5, Q7, Q8, Q9, Q10, Q11, Q16, Q18, Q20 and Q21.

## Next

- The relations here are host row IDs. Keeping them on the device (the survey's item 1) would also remove the readback of the pairs, and the upload of the next join's keys.
- Partitioned joins could chain per partition when both inputs are partitioned on the same keys.
