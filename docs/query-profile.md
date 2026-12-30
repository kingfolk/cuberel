# N1 query profiles

A profile follows one fresh physical plan through Cuberel placement and, optionally,
one DataFusion collect. It works with `planning_only()`, CPU-only placement and
CubeCL executors. Enable the `datafusion` feature and register the adapter as in
[SQL integration](datafusion-integration.md).

## Try it

The diagnostics example provides a table `t(x Int32)` containing 10, NULL, 30 and 40.
Its command line recognizes the two uppercase prefixes below. The rest of the
statement goes to DataFusion. This leaves the session SQL dialect unchanged.

```sh
cargo run --locked --release --all-features --example datafusion_diagnostics -- \
  metal opt-in 'EXPLAIN GPU SELECT x FROM t WHERE x > 10'
cargo run --locked --release --all-features --example datafusion_diagnostics -- \
  metal opt-in 'EXPLAIN ANALYZE SELECT x FROM t WHERE x > 10' device.json
cargo run --locked --release --all-features --example datafusion_diagnostics -- \
  metal cpu-only 'EXPLAIN ANALYZE SELECT x FROM t WHERE x > 10' native.json
python3 -B scripts/query_profile.py device.json --baseline native.json --out profile.html
```

Use `cpu` instead of `metal` for the CubeCL CPU runtime. Omit `--baseline` to
inspect a single profile. JSON and HTML writers refuse existing paths. Keep the
files private when plan text, literals or error details contain sensitive data.

## Rust

```rust,ignore
use cuberel::datafusion::ProfiledQuery;
let sql = "SELECT x FROM t WHERE x > 10";
let explanation = ProfiledQuery::plan(&ctx, sql).await?.explain_gpu();
println!("{explanation}");
let run = ProfiledQuery::plan(&ctx, sql).await?.analyze().await?;
run.profile.write_new("query.json")?;
println!("{} batches", run.batches.len());
```

Choose either operation on a fresh `ProfiledQuery`. Explain stops after planning,
which can read memory snapshot statistics and build dictionaries. Analyze collects
once and returns the plan, batches and a detached profile. Planning or execution
errors propagate to the caller. The helper accepts query SQL with DDL, DML and
statements disabled. It requires the registered optimizer in the planning task and
checks that its returned root survives the final sanity check. It rejects missing
or replaced roots. Prepared plans with cumulative metrics are outside this API.

## Reading cuberel-query-v1

| Field | Meaning |
|---|---|
| `planning_ns`, `collect_ns`, `output_rows` | Monotonic planning and collection intervals and rows returned. Explain leaves the last two null. Profile serialization is outside these intervals. |
| `backend`, `profiling` | Configured CubeCL runtime and profiling mode. A device operator can run on the CubeCL CPU runtime. |
| `decisions` | Path in the placement traversal, original candidate name, first failed gate or acceptance, and details. These are the actual gates used by the rule. Successful fragments can absorb multiple operators. |
| `nodes` | Final physical tree in preorder. Remove the last dot component from an ID to find its parent. Device fragment IDs link to decisions and trace spans. Repartition, cache and sharing wrappers can change final paths. |
| `nodes[].metrics` | Per-partition numeric DataFusion metrics with labels and units. An empty list means no reported metrics. The launch count shows observed device submissions. A result-cache hit may bypass a placed subtree. |
| `shared_before`, `shared_after` | Shared limits, resources and optional input, join-build and join-result caches at optimizer entry and report creation. Counters and peaks cover each shared object's lifetime. Concurrent work can affect both snapshots. Returned batches can still hold memory. |
| `trace` | Process-local query ID, host spans and completeness counters. Up to 20,000 spans, including planning and collect. A caller-supplied adapter trace retains its worker spans. The offline view draws the first 300 closed spans on a common clock. |

`accepted` records the reservation estimate and budget available immediately
before admission. `stream_budget_exceeded`, `host_budget_exceeded` and, for the
tables of joins, `device_budget_exceeded` show the same two quantities on
refusal. Policy, minimum rows, group limits and
translation failures are separate reasons. `native_operator` denotes ordinary
DataFusion boundaries such as scans, exchanges and sorts. `cpu_only`,
`planning_only` and `measured_cpu` describe whole-plan choices.

The older [placement report](design/sql-diagnostics.md) remains a candidate inspection
API for unmodified plans. Use this profile for actual join and budget decisions.
The task-local capture is scoped to planning. Concurrent planning futures have
separate journals. Per-node times can overlap across partitions and nested
operators. Never add them to estimate elapsed time. The HTML comparison pairs
physical paths, so a structural rewrite can move many descendants. A host span
does not measure GPU shader time.

## TPC-H

```sh
mkdir profiles
TPCH_PROFILE_DIR=profiles cargo run --release --locked --all-features \
  --example tpch -- metal 0.01 4 --sequence
python3 -B scripts/query_profile.py profiles/q04v0-1.json --out q04.html
cargo test --release --locked --all-features --test all -- tpch:: datafusion_profile:: --test-threads=1
python3 -B -m unittest discover -s scripts -p test_query_profile.py
```

The harness emits one `qNNvK-run.json` per collected query, including repeated
queries and literal variants. Profile capture adds diagnostic work to harness
times. Leave it disabled for performance measurements. The TPC-H integration
tests check the final tree, placement reasons and results against DataFusion
at SF0.01 with one and four partitions.
