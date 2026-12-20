# 8b narrow input storage: evidence (2026-12-12, M1, TPC-H SF1 Q1)

Binaries: parent `tpch-p166` = 71ecee3 (#166). Candidates: `tpch-narrow1` is
the first encoder (branching per value), `tpch-narrow2` is the branch-free
encoder. The PR also keeps join build-side columns out of U8 / U16, which
changes no Q1 plan (Q1 has no join), so these binaries measure the PR's Q1. Both candidates produce the same device inputs (72 MB)
and kernels. They differ only in the host-side encoding.

The machine was also running another build during this work: 5-minute load 8–10,
1-minute load 3–3.7 (see each `load.txt`). All samples are kept.

| path | what |
|---|---|
| `screen/run.sh`, `screen/*.log` | cached (512 MiB), profiling Off, P C C P P C, first + 10 warm, parent vs narrow2 |
| `screen/narrow1/` | the same screening with narrow1 |
| `screen/rejected-load/` | the first narrow1 screening, rejected: 1-minute load 19–31 from another build |
| `uncached/run.sh`, `uncached/*.log` | no input cache, profiling Off, P C C P, first + 5 warm, parent vs narrow2 |
| `uncached/narrow1/` | the same with narrow1 (47.5 ms: slower than parent), plus Host profiles of parent and narrow1 |
| `q1-device-*.md/.stderr.txt` | Device profiling, cached, first + 2 warm. One process each in the order P C P C P C, parent vs narrow1. GPU windows are `profile_device_window_ns` |
