# Batched input submission evaluation: 2026-12-01

P1-F3 provides a small, repeatable warm-query improvement, while the CPU-win gate
remains **unmet**. Against immutable F2, explicit Batched improves paired warm
p50 by **3.5% at 1M / 256K and 5.3% at 8M / 256K**. The candidate still takes
**2.06x / 2.14x matched DataFusion CPU time**. An additional same-binary mode
comparison confirms favorable warm p50 direction for every case/repeat, with
primary paired medians of **6.5% / 3.6%**. Those different estimates demonstrate
variation; they are not interchangeable precision claims.

Keep `InputUploadMode::Separate` as the default. Batched is explicit, supported
on the pinned CPU/native Metal runtimes, and does not change the SQL capability,
kernel ABI, placement or readback defaults. Accept this bounded input transport
feature without marking P1 complete or promising first-query/tail improvements.

## Source and studies

Foundation `e1c7851` -> implementation `e8f292d` -> frozen experiment `6ec483c`.
See the [backing/view contract](../../design/input-backing-ownership.md),
[predeclared F3 contract](../batched-input-contract.md),
[five-case manifest](../../../benchmarks/sql-batched-input.json) and
[P1 gate](../metal-performance-milestone.md). Parent is merged F2 `96e7f9e`;
its executable is the immutable F2 implementation `1198efa`.

F2 binary SHA-256:
`0b2a3ae675179f825a44175a20d248650572957e5da4d2b43f11538bbebb0c3f`.
Candidate SHA-256:
`2399ca97f988054428fad121c34621fbe5b354cd132ae32f277baad32737ff42`.
Both binaries and all 66 recorded product/example/Cargo source hashes match
after sampling. Locked offline all-feature release, unchanged CubeCL `5037c063`,
Arrow 59.2.0, DataFusion 55.2.0. Apple M1 / 8-core GPU / 16 GB / macOS 15.5,
Rust/Cargo 1.99; the Rust 1.95 minimum was not retested.

Two predeclared studies compare immutable F2 with candidate explicit Separate,
then candidate explicit Batched. Each runs five fresh-process repeats, first plus
30 warm, CPU and parent/candidate Metal Off plus separate Host observations.
One nonempty source chunk/partition, threshold 50%, NULL 20% except the no-NULL control,
Batched readback, 256 MiB host / 64 MiB device caps. Order rotates/reverses using
the existing runner. All builds/tests ended before sequential sampling; caches
were not cleared. OS reports record no thermal/performance warning, not fixed
clocks or temperature; desktop activity is uncontrolled.

After inspecting both studies, the primary gain overlapped the dormant-control
variation. Before further sampling we recorded an additional same-binary study:
the candidate executable's default Separate versus its explicit Batched mode,
using the identical manifest/repeats/order/validation. This isolates transport
from the foundation/instrumentation changes. Its declaration and all original
results remain in the archive; it is a follow-up, not an original preregistration.

**375 formal processes / 11,625 samples**, plus **50 smoke processes / 150
samples**, pass exact values/schema/NULL/placement, cap/drain and workload checks.
No performance run or unfavorable sample is excluded. CLI smoke also checks
unflagged Separate, Batched, padded/tail multipart inputs, empty aggregates,
invalid/missing/duplicate modes, rejected CPU-oracle flags and budget failure.

## Complete-query results

Milliseconds below are medians of five per-process nearest-rank warm p50s.
Percentages are medians of five paired changes, not ratios of table medians.
Whole-query time includes SQL/session/physical-plan preparation, checked
execution/merge and Arrow output; fixture/oracle, device initialization,
validation and output destruction are excluded. Use profiling Off for decisions.

### Immutable F2 versus explicit Batched

| Case | CPU | F2 Off | Batched Off | Paired p50 change | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.369 | 7.333 | 6.949 | -3.5% | -6.2%…-1.8% |
| 8M / 256K | 22.247 | 50.072 | 47.612 | -5.3% | -6.0%…-4.7% |
| 1M / 64K | 3.385 | 13.302 | 12.363 | -6.8% | -11.7%…-5.3% |
| 1M / 256K, no NULL | 2.002 | 5.517 | 5.299 | -4.4% | -5.7%…-1.5% |
| 64K / 64K projection | 0.541 | 1.751 | 1.612 | -6.9% | -8.6%…-6.3% |

| Case | F2 process-p50 range | Batched range | F2/Batched median p95 | F2/Batched median first |
|---|---:|---:|---:|---:|
| 1M / 256K | 7.095–7.397 | 6.894–7.119 | 7.632 / 7.358 | 118.774 / 118.305 |
| 8M / 256K | 50.005–50.722 | 47.434–47.845 | 51.257 / 48.749 | 159.726 / 156.537 |
| 1M / 64K | 13.025–13.384 | 11.781–12.472 | 13.658 / 12.755 | 116.580 / 120.403 |
| 1M / 256K, no NULL | 5.366–5.618 | 5.228–5.369 | 5.867 / 5.588 | 107.917 / 116.383 |
| 64K / 64K projection | 1.725–1.753 | 1.602–1.631 | 1.867 / 1.792 | 81.960 / 78.029 |

All 25 paired warm process-p50 comparisons improve. First-query behavior does
not uniformly improve: no-NULL paired first change is **+9.4%**; batch64K is
**+0.9%**. Caches are not cleared and these first samples do not establish a
cold-start cause or guarantee. Thirty-warm p95 is an observation, not a confidence
bound. The overlapping 1M parent/candidate p50 ranges also limit precision.

### Same executable, default Separate versus Batched

| Case | CPU | Separate Off | Batched Off | Paired p50 change | Paired range |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 3.379 | 7.351 | 6.913 | -6.5% | -9.4%…-1.7% |
| 8M / 256K | 22.412 | 49.851 | 47.849 | -3.6% | -5.5%…-3.1% |
| 1M / 64K | 3.393 | 12.801 | 12.341 | -3.6% | -9.1%…-2.5% |
| 1M / 256K, no NULL | 2.076 | 5.512 | 5.348 | -3.3% | -6.3%…-1.6% |
| 64K / 64K projection | 0.539 | 1.746 | 1.611 | -7.5% | -30.1%…-6.6% |

All 25 same-binary paired warm p50s improve. Retain the projection Separate
outlier (process p50 **2.281 ms**) and its **-30.1%** paired change; no outlier was
removed. The other projection pairs remain favorable. This study still has
unfavorable latency observations: paired median first is **+3.0% at 8M** and
**+5.3% for projection**; 1M paired p95 ranges through **+7.8%**, despite its
negative median. The feature is a scoped warm-query gain, not a latency guarantee.

### Dormant Separate control against F2

| Case | F2 Off | Candidate Separate Off | Paired p50 change | Paired range |
|---|---:|---:|---:|---:|
| 1M / 256K | 7.258 | 7.153 | -3.1% | -4.0%…+2.2% |
| 8M / 256K | 49.857 | 49.538 | -0.7% | -1.3%…+2.3% |
| 1M / 64K | 13.193 | 13.170 | +0.7% | -2.4%…+4.7% |
| 1M / 256K, no NULL | 5.476 | 5.422 | -1.1% | -1.7%…+3.6% |
| 64K / 64K projection | 1.750 | 1.754 | +0.4% | -5.4%…+0.9% |

Every case's paired changes straddle zero. There is no demonstrated stable
Separate-mode speedup. This control is why the exact F2-to-Batched percentage
must not be assigned wholly to one transport call or generalized beyond these
fixtures. The same-binary study supplies a separate directional check.

## Work, ownership and resource evidence

Every aligned first/warm sample satisfies the exact transport formula. Payload,
allocation bytes, max per-request device estimate, readback calls/bytes/buffers,
launches, count reads, fused/unfused requests and results remain equal.

| Case | Input calls F2→Batched | Plane descriptors | Allocation calls F2→Batched | Input payload | Kernel launches |
|---|---:|---:|---:|---:|---:|
| 1M / 256K | 16→4 | 16 | 148→136 | 16 MiB | 44 |
| 8M / 256K | 128→32 | 128 | 1184→1088 | 128 MiB | 352 |
| 1M / 64K | 64→16 | 64 | 592→544 | 16 MiB | 176 |
| 1M / 256K, no NULL | 16→4 | 16 | 148→136 | 16 MiB | 44 |
| 64K / 64K projection | 6→1 | 6 | 21→16 | 1.5 MiB | 11 |

Aggregate fixture input is four planes per nonempty batch; projection six.
The `input_batches`/completed counters also include the fixture's explicit empty batch (five
requests at primary, four with GPU work); those unchanged counters are not the
nonempty upload count. Primary/8M readback stays 12/96 API calls and 36/288 plane
descriptors. There is no bitmap packing, reduced data payload, hidden rebatching,
cross-query cache or altered reduction algorithm in this feature.

Batched owns final aligned Bytes until submission and uses one explicitly sized
backing. Admission precedes encoding/allocation; each padded plane contributes
to its full backing, which stays charged while any view lives. Residency
coalesces allocations; retirement and completion distinguish exact view ranges.
Metadata does not own a Handle or pin retired allocations. Host `select()` also
carries backing metadata and padded admission. Separate keeps historical logical
plane charges; hidden runtime cache/pool capacity is not a physical-memory claim.

The aligned benchmark has zero extra padding, so device/host caps and observed
logical peaks agree. Small padded tests independently check exact limits and
rejection before upload. The supported allocation is bounded by runtime page,
isize and U32 address limits; unverified runtimes reject Batched explicitly.

## Profiling interpretation and remaining bottleneck

These Host diagnostics sum value encode + validity encode + runtime upload
inside each query before taking nearest-rank p50, then median over processes:

| Case | F2 combined input | Batched combined input |
|---|---:|---:|
| 1M / 256K | 0.972 | 0.970 |
| 8M / 256K | 7.618 | 7.918 |
| 1M / 64K | 0.472 | 0.440 |
| 1M / 256K, no NULL | 0.855 | 0.843 |
| 64K / 64K projection | 0.068 | 0.080 |

Combined caller-side input time does not show a consistent saving (8M increases).
Runtime-upload API scopes fall from about 0.012→0.006 ms at 1M and 0.096→0.043 ms
at 8M. Checked completion changes 3.439→3.095 and 25.538→23.277 ms, respectively.
Submission, runtime server/queue, copies and completion overlap: do not add or
subtract these scope medians to reconstruct full-query savings or label checked
completion as isolated shader time. Coallocation/submission shape is verified;
the relative contribution of scheduling, transfers and backing locality is not
separately identified. Host-vs-Off perturbations and all process values are in
[analysis.json](sql-batched-input-2026-12-01/analysis.json); negative perturbation
is variation, not a profiler speedup.

F3 leaves the large structural costs: 16/128 MiB dense uploads, 44/352 kernel
launches, 12/96 aggregate readback calls, and per-batch checked completion. It
cannot deliver the remaining roughly twofold query improvement by call-count
reduction alone in these measurements. This agrees with the earlier
[feasibility/CPU/Metal-ceiling study](metal-ceiling-2026-12-01/README.zh-CN.md),
which demonstrates a faster fixed-query algorithm but is not this production
implementation and bypasses its resource/lifecycle contracts.

Next F4 should version compact bitmap/all-valid inputs and identities, preserving
independent offsets/tails and dense compatibility. For two I32 columns at 1M,
values plus packed NULL bitmaps are 8.25 MiB versus current dense 16 MiB; this is
layout arithmetic, not a predicted query speedup. F5 must address multi-row/SIMD
integer reduction, repeated dispatches and small partial/merge states. Bounded
F6 completion/staging requires measured evidence and the same cancellation/drain
contract. Keep explicit placement and the matched CPU-win gate throughout.

## Validation, decision and reproduction

**204 all-feature release tests** across 37 suites pass with zero failures or
ignored. Strict all-target Clippy, rustdoc, SQL-only all-target, independent clean
no-runtime all-target, fmt/diff and **26 Python tests** pass. CPU/native Metal
coverage includes raw bits/NULL/extreme I32, slices/mutation/drop, shared backing
lifetime and sibling taint, exact padded budgets, fused/unfused results, host
selection, multiple batches/partitions, empty/all-NULL, checked failures,
consumer ownership, cancellation/drain and resource reuse.

Validation found and repaired a host-selection accounting/metadata omission and
a SQL-only test cfg omission. The expanded cancellation test also exposed an
existing scheduling assumption: root task cancellation precedes asynchronous
exchange-producer destruction. It now first observes waiting admission, then
awaits stream/request lease release with admission closed, and retains the
original no-residual-upload assertion after reopening. No assertion or product
cancellation guarantee was relaxed. Early superseded validation attempts are
not acceptance results; only the final full pass is counted.

Accept F3 as an opt-in, measured warm-query input-transport improvement. **P1 F7
and the CPU-win gate remain unmet**: no primary paired repeat beats matched CPU,
let alone the required 10% margin. Do not change automatic placement or defaults.

[Raw archive](sql-batched-input-2026-12-01/evidence.tar.gz) includes all commands,
stdout/stderr/plans/status, source/lock/build identities, frozen scripts,
validation logs and the added-study declaration. Binaries stay under ignored
`target/performance-baselines/`. Public CSV mirrors normalize LF only; original
raw bytes remain archived. Relocated verification regenerates all five study/
smoke tables and the combined analysis exactly, checks both executable hashes
after sampling and all 66 source hashes. Luna supplied bounded plumbing/tests
and an independent numeric audit; actual agent token usage is unavailable.

- [All analysis](sql-batched-input-2026-12-01/analysis.json)
- [F2 comparison tables](sql-batched-input-2026-12-01/batched/tables.json)
- [Same-binary tables](sql-batched-input-2026-12-01/same-binary/tables.json)
- [Separate control tables](sql-batched-input-2026-12-01/separate/tables.json)
- [Archive verification](sql-batched-input-2026-12-01/archive-verification.json)
- [Integrity manifest](sql-batched-input-2026-12-01/SHA256SUMS)

To revalidate after extraction, run the archived `frozen-scripts/validate_sql_comparison.py
--out <study>` for separate, batched, same-binary and both smoke directories, then
`frozen-scripts/analyze.py <extracted-root>`. No executable or GPU is required for
raw-data/statistical regeneration.
