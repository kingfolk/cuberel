# Dictionary bitmap screen, 2026-12-09

Parent `2bd204e7dcf04cca03bcf4119d9389759dc36ae9`; candidate `8a07a09`. Native Metal, profiling Off, 1,048,576 rows, 8192-row source batches, one immutable MemTable and one SessionContext per process. The identical `examples/bench_dictionary_predicates.rs` harness runs `dispersed` (`%even%`, 64 disjoint matches) then `range` (`v00%`, contiguous control). Each case includes planning, collect and first/10 warm queries; every result is checked against independent Rust count/SUM expectations.

Six fresh processes in A/B/B/A/A/B order: 132 samples, no rejected or retried performance samples. No builds or test jobs were running during collection. Load averages are archived; ordinary desktop/system activity was present. Each release binary was frozen separately, hashed, and checked for the expected presence/absence of the new bitmap implementation before any sample. A shared-target artifact reuse problem was caught and corrected before collection; it produced no performance samples. Executables remain outside Git; metadata records their hashes and commands.

| Case | Parent first, ms | Candidate first, ms | Parent warm p50, ms | Candidate warm p50, ms | Warm C/P |
|---|---:|---:|---:|---:|---:|
| dispersed | 59.69 | 186.66 | 9.49 | 4.29 | 0.45 |
| range | 196.24 | 59.34 | 4.53 | 3.63 | 0.80 |

Table entries are medians of the three process first values / process warm medians. Full per-process p50/p95 and all samples are preserved. `first` denotes the first query of each case in its process; it does not imply deletion of runtime/driver disk caches. The range case follows dispersed and can reuse dictionary state.

The dispersed parent plan has no device node; candidate has one complete device aggregate. The range control has one device aggregate in both versions. The candidate expands placement and shows a warm improvement for this fixture, with a higher first-query cost. Warm timings vary markedly by process (candidate dispersed 7.19 / 4.29 / 3.23 ms); the unchanged range control also varies and improves. Do not interpret 0.45 as a general, isolated or stable speedup factor, or as final F7 acceptance. No additional matrix was run to search for a better result.

Validation: 189 relevant all-feature release regressions passed across CPU/native Metal; 23 no-runtime frontend/ABI tests passed (the no-default build retains pre-existing dead-code warnings). Focused Clippy with `-D warnings` passed for the library, lookup/preparation/SQL tests and this benchmark.

Raw CSV, first plans, run metadata and summary JSON are adjacent. To reproduce the sampling budget, build immutable parent/candidate snapshots with the identical harness, keep binaries in distinct paths, then adapt `screen.py`'s paths. Reusing one Cargo target across source roots requires forcing/rechecking the crate artifact; distinct output targets avoid this issue.
