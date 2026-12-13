# Research measurements (2026-12-12, M1, SF1, built from #165)

## Planning (Q1, warm, one process, 12 iterations, after the first)

Temporary probe in `examples/tpch.rs` (not committed): `ctx.sql` 0.61–0.71 ms;
`SessionState::optimize` 0.94–0.97 ms; `QueryPlanner::create_physical_plan`
1.51–1.53 ms with cuberel, 1.07–1.08 ms without (cuberel's rule ≈ 0.45 ms).
A 40000-iteration `create_physical_plan` loop sampled for 8 s: `CubeRule`
1389 of 4961 samples. Its O(batches) work over the 733-batch snapshot
(`global::snapshot`, `lineage::column_ranges`, `DictionaryCache::get`, plus
dropping the plan) is about 700 of those samples, i.e. ≈ 0.2 ms.

## Physical plan re-execution

Same probe: `collect(plan.clone())` twice. Q2, Q3, Q10 and Q21 (all
`ORDER BY … LIMIT`) return one row fewer on the second execution, with
**plain DataFusion as well** (`cpu_same false`): the TopK operator's dynamic
filter keeps the first run's threshold. The other 18 queries returned identical
results.

## Bytes vs atomics (qe.sql, qf.sql; Device mode, two processes each)

Both: count + 4 SUMs over the same filter and keys. `qe` reads one value
column (l_quantity + expressions), `qf` four (l_quantity, l_extendedprice,
l_discount, l_tax). GPU windows over 24 requests: qe 2.27–2.36 ms, qf
3.15–3.22 ms. The extra 3 × 4 B × 6 M = 72 MB cost 0.9 ms (≈ 80 GB/s).

## No input cache (Q1)

Q1 warm without `TPCH_INPUT_CACHE_MIB`: 37.9 / 37.9 / 37.3 / 36.5 / 38.0 / 37.4 ms.
Host profile: stream_wall 34.5 ms, worker 27.9 ms, completion sync 22.5 ms,
upload_submit 3.5 ms, 168 MB uploaded in 24 requests, 0 deferred completions.
GPU windows: 6.22 ms (windows through completion) / 5.79 ms (#165 windows).
A temporary log in `completion::synchronize` (not committed): each request's
sync waits 0.85–1.0 ms (10 handles). A bare sync after a tiny kernel on the
same CubeCL revision: p50 171 µs. Parallel column copies in
`GlobalPlan::concat_input` (tried, reverted): no change (39 ms).
