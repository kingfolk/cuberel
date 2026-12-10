# Wide-key hash prefilter screening

Parent85ee77c vs candidate925c527 (source d7dc697 plus harness-capacity fix). Native Metal, profiling Off;262144 immutable build/probe rows, four-I64 low-hit keys and single-I32 control. A/B/B/A/A/B, three fresh processes per variant, first +10 warm/case:132 oracle-validated samples. Build/probe include upload and synchronous readback/completion. Fixture generation and independent row-ID oracle validation are untimed. Binary hashes differ and the new binding-limit marker is absent in the parent/present in the candidate; metadata.json records hashes, commands, order and load.

| Case | Variant | Metric | First median ms (3) | Warm median ms (30) | Warm p95 ms (nearest rank) |
|---|---|---|---:|---:|---:|
| wide | parent | build_ns | 186.419 | 2.764 | 3.922 |
| wide | parent | probe_ns | 27.603 | 3.081 | 4.221 |
| wide | parent | total_ns | 214.022 | 5.870 | 8.140 |
| wide | candidate | build_ns | 183.244 | 2.605 | 3.173 |
| wide | candidate | probe_ns | 27.593 | 2.137 | 3.450 |
| wide | candidate | total_ns | 210.838 | 4.716 | 6.470 |
| i32 | parent | build_ns | 29.986 | 0.892 | 1.134 |
| i32 | parent | probe_ns | 11.795 | 0.849 | 1.104 |
| i32 | parent | total_ns | 43.613 | 1.771 | 2.207 |
| i32 | candidate | build_ns | 29.115 | 0.878 | 1.169 |
| i32 | candidate | probe_ns | 13.414 | 0.842 | 1.201 |
| i32 | candidate | total_ns | 42.515 | 1.754 | 3.137 |

Wide-key warm total fell about19.7% and probe30.6% in this selected low-hit fixture. I32 pooled median was similar, but candidate total p95 increased2.207→3.137ms; retain this unfavorable tail. First-run numbers include compilation/cache effects and are not isolated compilation benchmarks. No matched CPU timing or SQL end-to-end acceptance was performed, and these microbenchmarks cannot establish a universal speedup. No reruns were selected for favorable results.
