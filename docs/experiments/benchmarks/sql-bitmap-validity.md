# Bitmap validity expansion evaluation: 2026-11-30

Reading Arrow validity in logical 64-bit blocks reduces complete-query elapsed
time for all 15 nullable aggregate pairs. Median paired process-p50 reductions
are **20.5% for 1M/256K**, **27.3% for 8M/256K** and **17.4% for 1M/64K**.
Projection improves in four of five pairs. The no-NULL control increases 3.1%
in the formal matrix; one separately declared follow-up changes direction.
DataFusion CPU remains faster in every case. This is an additional optimization
after owned-input transport, not a comparison against the older copy-heavy code.

## Change and exact identity

[Implementation PR #49](https://github.com/kingfolk/cuberel/pull/49) replaces
per-row `Array::is_valid` calls with Arrow 59.2's public offset-aware
`NullBuffer.inner().bit_chunks()` reader. Each word expands into dense U32 0/1
entries; the declared tail is handled separately. Values remain borrowed.
The no-actual-NULL path still skips expansion. No unsafe code, device ABI,
packing, upload ownership, dependency, kernel, batch/placement/readback policy,
synchronization or budget change is introduced.

Candidate source is `ac6411cbacdfdc80c3959a090a6eba71f0d4288a` on merged main
`585425f`; binary SHA-256 is
`4f8c8cfd978bb89e3ac877b141d0968f3fcc520fc9ce3308a2ceccbbbfce074c`.
The immutable owned-input baseline is source `fe02db3`, SHA-256
`112bc034e793de8bed85550fa19d20544bb9519a402533fca736306ae0a87dd3`.
All 60 baseline product/example/Cargo file hashes match its original build
metadata, and its product/example/Cargo diff against merged main is empty.
The runner explicitly selects `--baseline-key candidate` from that original
build identity. It cannot silently select the older pre-copy binary.

Both are all-feature release builds with unchanged Cargo.lock, pinned CubeCL
`5037c063`, DataFusion 55.2.0 and Arrow 59.2.0, using Rust/Cargo 1.99 on Apple M1 /
8-core GPU / 16 GiB / macOS 15.5. Rust 1.95 minimum was not independently tested.
The report date is local America/New_York; raw UTC timestamps fall on December 1.

## Protocol and complete-query results

The [contract](../sql-bitmap-validity-experiment.md) and
[manifest](../../../benchmarks/sql-bitmap-validity.json) fix the same five fixtures
as the owned-input study: threshold 50%, requested NULL 20% except the named
control, one source chunk/partition, explicit Batched readback, 256 MiB host /
64 MiB device logical caps. Five fresh-process repeats, 30 warm queries plus
first, CPU plus baseline/candidate Metal Off/Host. Even repeats reverse before
rotation: baseline first three repeats, candidate first two for both modes.

All builds/tests completed before sampling; runs were sequential without other
agent device work. **125 processes / 3,875 samples** pass exact result/schema/
NULL/placement/cap/drain checks and cross-variant work invariants. Both binaries
are immutable and hashed before/after. Caches are not cleared. External desktop
activity and CPU/GPU clocks are uncontrolled. OS reports record no thermal or
performance warning; this does not prove fixed clocks or steady temperature.

Times below are medians of five per-process nearest-rank warm p50s, in ms.
Percentages are medians of five **paired per-repeat** percentage changes;
they are not ratios of the displayed medians. Negative means less elapsed time.
Whole-query time includes session/SQL/plan preparation, completed execution/merge
and Arrow output construction; fixture/oracle creation, runtime initialization,
validation and output destruction are excluded.

| Case | CPU | Owned-input baseline Off | Bitmap candidate Off | Paired change | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.981 | 11.587 | 9.636 | -20.5% | -21.7% to -16.8% |
| 8M / 256K | 24.972 | 88.901 | 61.720 | -27.3% | -32.8% to -22.4% |
| 1M / 64K | 3.553 | 17.798 | 14.760 | -17.4% | -18.1% to -12.9% |
| 1M / 256K, no NULL | 2.322 | 6.897 | 7.072 | +3.1% | -2.8% to +6.5% |
| 64K / 64K projection | 0.556 | 2.072 | 1.845 | -10.3% | -17.0% to +1.8% |

All 15 nullable aggregate pairs improve. Projection's first pair increases
2.072 to 2.108 ms (+1.78%); four improve. The no-NULL formal control has four
slower pairs and one faster pair. No sample, repeat or unfavorable case is
excluded or replaced.

| Case | Baseline process-p50 range | Candidate range | Baseline median process p95 | Candidate median process p95 | Baseline / candidate median first |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 11.284–12.574 | 8.897–9.944 | 13.632 | 11.337 | 139.679 / 134.540 |
| 8M / 256K | 80.607–91.663 | 58.621–71.114 | 95.058 | 72.880 | 200.225 / 178.267 |
| 1M / 64K | 17.367–18.122 | 14.462–15.653 | 19.664 | 16.828 | 130.845 / 133.690 |
| 1M / 256K, no NULL | 6.817–7.208 | 7.006–7.334 | 8.084 | 8.396 | 122.380 / 124.628 |
| 64K / 64K projection | 2.035–2.188 | 1.816–2.108 | 2.536 | 2.352 | 87.534 / 87.157 |

For 8M, candidate process-p50s range 58.621–71.114 ms; its first repeat's p95 is
95.243 ms despite a median process p95 of 72.880 ms. First queries retain cold
execution work without proving a cold driver/disk cache. P95 from 30 warm samples
is an observed statistic, not a tail-latency confidence bound.

Candidate/CPU median ratios are **2.42x, 2.47x, 4.15x, 3.05x, 3.32x**, in table order. These
compare the fixed single-partition CPU configuration, not every tuned CPU plan.
The M4 CPU-win gate remains unmet.

## Host mechanism and remaining costs

Host observations use the same per-query → process warm p50 → median-of-five
hierarchy, in ms. Parent/subscopes overlap: do not add or subtract their medians
to predict complete-query savings. The expansion scope includes its allocation;
its four-bytes-per-expanded-row counter is unchanged. Runtime input creation
still includes aligned Bytes plus `create`, not physical transfer alone.

| Case | Baseline NULL expansion | Candidate NULL expansion | Baseline input creation | Candidate input creation | Baseline checked completion | Candidate checked completion |
|---|---:|---:|---:|---:|---:|---:|
| 1M / 256K | 2.860 | 0.328 | 1.041 | 1.078 | 4.145 | 3.989 |
| 8M / 256K | 22.740 | 2.381 | 8.601 | 8.360 | 33.198 | 31.403 |
| 1M / 64K | 2.809 | 0.314 | 0.689 | 0.637 | 7.959 | 8.460 |
| 1M / 256K, no NULL | 0.000 | 0.000 | 0.915 | 0.877 | 3.577 | 3.601 |
| 64K / 64K projection | 0.170 | 0.016 | 0.084 | 0.081 | 0.583 | 0.551 |

The NULL expansion observations are consistent with removing per-row validity
lookups and processing a bitmap word once. They do not establish a separately
optimized GPU shader, input upload or completion primitive. GPU device-window
and per-kernel timestamps are unavailable in these Host runs, not measured zero.

| Case | Baseline Off / Host | Candidate Off / Host |
|---|---:|---:|
| 1M / 256K | 11.587 / 12.154 | 9.636 / 9.624 |
| 8M / 256K | 88.901 / 88.393 | 61.720 / 64.523 |
| 1M / 64K | 17.798 / 17.500 | 14.760 / 15.372 |
| 1M / 256K, no NULL | 6.897 / 7.004 | 7.072 / 7.326 |
| 64K / 64K projection | 2.072 / 2.073 | 1.845 / 1.855 |

Keep modes separate: a faster Host observation is perturbation/variation, not
an end-to-end speedup claim. Checked completion is now the largest listed Host
interval in the nullable aggregate cases (3.989 ms at 1M/256K, 31.403 ms at
8M/256K; 8.460 ms at 1M/64K). It mixes waiting and completed device work and is
not all removable driver overhead. Remaining input creation is 1.078/8.360 ms
at 1M/8M. Current queue/wait/device attribution is needed before changing a
completion barrier; historical timings cannot be reused as the new baseline.

## Independent no-NULL follow-up

Both binaries skip expansion for the no-NULL control, yet the formal matrix
records +3.1% paired Off p50 (range -2.8% to +6.5%). After observing it, we declared
exactly one additional study in the contract and
[separate manifest](../../../benchmarks/sql-bitmap-validity-no-null-followup.json).
It retains the same binaries, caps, five variants, five repeats and 30 warm
queries: **25 processes / 775 samples**, validated independently.

The follow-up has baseline/candidate Off p50 medians **7.063/6.968 ms** and paired
change **-1.3%** (range **-10.0% to +1.9%**, four faster pairs). Its median process
p95 is 8.213/8.465 ms; paired p95 increases 2.9%. Its baseline first sample of
437.633 ms is retained. This reverses the formal p50 direction, so these runs
do not establish a stable no-NULL speedup or slowdown, nor prove the original
increase was solely noise. No further reruns replace either result. Follow-up
CPU p50 is 2.353 ms; CPU still wins. Both zero expansion-byte/time controls hold.

## Unchanged work, correctness and validation

Every first/warm sample matches baseline/candidate/Off/Host upload bytes/calls,
read calls/descriptors, logical allocations, launches, count reads, input and
completed/fused/unfused requests, output rows and Host encoding-byte/stage counts.
Independent exact results/schema/NULL/placement and reservation-drain checks pass.
Runtime staging/caches and host allocations are outside adapter logical caps;
these counters do not describe physical DRAM traffic or RSS.

| Case | Nonempty aggregate requests | Input payload / calls | Launches | Read calls / descriptors | Logical allocations |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 4 | 16 MiB / 16 | 44 | 12 / 36 | 148 |
| 8M / 256K | 32 | 128 MiB / 128 | 352 | 96 / 288 | 1,184 |
| 1M / 64K | 16 | 16 MiB / 64 | 176 | 48 / 144 | 592 |
| no NULL | 4 | 16 MiB / 16 | 44 | 12 / 36 | 148 |
| projection | n/a | 1.5 MiB / 6 | 11 | 7 / 7 | 21 |

Each aggregate also completes one empty request, counted as unfused, without
upload/launch. Projection
completes two unfused requests and produces 26,214 rows. NULL expansion changes
host work only; dense validity planes still consume the same upload bytes.

**188 all-feature release tests** pass on CPU/native Metal, with zero failures
or ignored tests. New adapter tests cover both F32/I32 over offsets 0–71 and
13 lengths around byte/word/tail boundaries, nested slices, independent values
and bitmap offsets, original signed-zero/NaN/initialized NULL payload bits,
all-NULL/all-valid/absent/empty cases and strict nonnullable rejection. Strict
all-target Clippy, no-default-feature and SQL-only all-target checks, strict
rustdoc, fmt/diff, **39 Python tests**, default SQL/DSL smoke (18 processes /
36 samples) and tiny/empty/projection A/B smoke (15 / 30) pass. No backend is
substituted or skipped. Luna added bounded regression tests; the parent owns
algorithm, test integration, protocol and interpretation. Actual token usage is
unavailable.

## Reproduce and evidence

Use the contract's exact binaries and original owned-input build identity:
`python3 -B scripts/sql_candidate_comparison.py --baseline BASELINE --candidate
CANDIDATE --baseline-identity OWNED_INPUT_BINARIES_JSON --baseline-key candidate
--manifest benchmarks/sql-bitmap-validity.json --out NEW_DIR --repeats 5
--warm 30 --include-host`. Run the separate follow-up manifest only as the
explicitly declared follow-up, not as a replacement formal run.

Extract the evidence archive and run its frozen companion scripts:

```sh
python3 -B scripts/validate_sql_comparison.py --out .
python3 -B scripts/validate_sql_comparison.py --out no-null-followup
```

Relocated validation reproduces all **647 archived file hashes**, both raw
sample sets, every process summary and the exact query/Host statistics, without
needing original executable paths. Controlled corruption of the baseline key,
exit status, command and table is rejected without a VERIFIED success marker.
The archive includes full commands, plans/stderr, stdout, exit statuses,
environment/source/build identities, thermal reports and validation logs.
CSV mirrors normalize line endings with identical parsed cells. Both binaries
remain under ignored `target/performance-baselines/sql-owned-input-2026-11-29/`
and `target/performance-baselines/sql-bitmap-validity-2026-11-30/`; binaries are
excluded from Git and bound by hashes.

See [tables](sql-bitmap-validity-2026-11-30/tables.json),
[process summaries](sql-bitmap-validity-2026-11-30/process-summary.csv),
[all formal samples](sql-bitmap-validity-2026-11-30/samples.csv),
[follow-up samples](sql-bitmap-validity-2026-11-30/no-null-followup/samples.csv),
[raw evidence](sql-bitmap-validity-2026-11-30/evidence.tar.gz),
[archive verification](sql-bitmap-validity-2026-11-30/archive-verification.json)
and [integrity manifest](sql-bitmap-validity-2026-11-30/SHA256SUMS).

The [saved real workload candidates](../sql-workload-validation.md) remain for
future relational/string capability studies. This optimization adds no SQL
operators and makes no default policy change.
