# TPC-H G8: concurrent device requests, second batch (2026-12-09)

The [first G8 batch](tpch-g8-join-performance.md) covered the joins. This second batch looks at the fixed cost of each device request, then at how requests share the device. The main change is that a resource group now runs up to `SharedLimits::max_device_requests` requests at once (default 4), each on its own device stream. With 4 partitions this takes the SF 1 total from 1660 to 1525 ms.

## Where the per-request time went

On the lineitem row fragments, a device request costs about 470–525 µs of synchronization, but the GPU executes for only 100–190 µs. Three findings:

1. **Each selection count was read several times.** A fragment request read its selection count once to size the output, and again for every column it materialized. `DevicePipeline::materialize_selected` now completes the pipeline once, reads the count once, and reuses it for the passthrough indices and every column. On the Q14 fragment, count reads fall from 69 to 23 and readbacks from 92 to 46. End to end the change is within noise.
2. **CubeCL's Metal fence committed an empty command buffer on an idle stream.** Each read then paid one extra GPU round trip. The fix is [kingfolk/cubecl#8](https://github.com/kingfolk/cubecl/pull/8). It cuts Q14's fragment `readback_api` time from 2.33 to 0.62 ms, but end to end it is also within noise. cuberel will pick it up in a later pin bump.
3. **Every device request in the process ran alone.** The device gate had one permit, so while one request synchronized, the GPU sat idle and every other partition waited. Spinning instead of blocking in the Metal wait made no difference, so the remaining ~350 µs per request is not wakeup latency. Running requests side by side hides it instead.

Reading requests ahead within one stream (two or four in flight) was tried and dropped. A request read ahead could wait at the FIFO gate while its consumer had stopped pulling, for example a join still waiting on its build side. With four in flight, Q21 then deadlocked every time. [The lifecycle doc](../design/sql-lifecycle.md#concurrent-device-requests) records why there is no prefetch.

## Concurrent requests on lanes

The gate now has `max_device_requests` permits. A running request also takes one of as many lanes: fixed CubeCL stream ids. Its device work runs on that stream, and the lane goes back before the permit.

Lanes matter. With 4 permits but no lanes, each request ran on the stream of whichever blocking thread picked it up, so consecutive requests moved between streams and memory pools. Q6, one windowed aggregate, then sometimes took 80 ms instead of 37 ms. With lanes it takes 32 ms. Lanes also cap the number of CubeCL memory pools at the number of permits.

Admission is unchanged: device bytes are reserved before a request waits at the gate, so the byte limits bound all running requests together.

Per-request metrics needed one fix. The `observed_*` transfer and launch counts were deltas of executor-wide counters, so with overlapping requests each one would also count the others' work. Every counter increment now also goes to a tally on the worker's thread, and the observation reads that tally. `define_calls` stays an executor-wide delta; [the diagnostics doc](../design/sql-diagnostics.md) notes that.

## Results

TPC-H SF 1 on Metal (`cargo run --release --all-features --example tpch -- metal 1 4`), 3 runs per binary, medians in ms. The DF column is DataFusion on the CPU. The machine load was below 5 throughout.

| Query | DF | 1 request | 4 requests | ratio |
|---|---|---|---|---|
| Q1 | 67.8 | 58.7 | 57.7 | 0.98 |
| Q2 | 16.8 | 38.1 | 31.0 | 0.81 |
| Q3 | 18.9 | 72.7 | 55.3 | 0.76 |
| Q4 | 27.6 | 48.2 | 39.1 | 0.81 |
| Q5 | 48.8 | 64.6 | 56.4 | 0.87 |
| Q6 | 17.4 | 33.6 | 32.0 | 0.95 |
| Q7 | 91.7 | 159.1 | 156.3 | 0.98 |
| Q8 | 27.7 | 69.5 | 59.6 | 0.86 |
| Q9 | 66.9 | 118.2 | 106.9 | 0.90 |
| Q10 | 43.0 | 67.9 | 63.7 | 0.94 |
| Q11 | 8.9 | 29.7 | 29.6 | 1.00 |
| Q12 | 25.5 | 41.7 | 31.5 | 0.76 |
| Q13 | 27.0 | 29.9 | 29.7 | 0.99 |
| Q14 | 8.1 | 27.4 | 25.3 | 0.92 |
| Q15 | 13.0 | 60.7 | 61.2 | 1.01 |
| Q16 | 16.2 | 24.8 | 24.7 | 1.00 |
| Q17 | 111.1 | 77.4 | 78.5 | 1.01 |
| Q18 | 206.3 | 201.5 | 213.0 | 1.06 |
| Q19 | 27.0 | 62.0 | 56.4 | 0.91 |
| Q20 | 31.8 | 57.2 | 50.5 | 0.88 |
| Q21 | 142.2 | 299.2 | 249.8 | 0.83 |
| Q22 | 8.6 | 18.4 | 16.9 | 0.92 |
| **Sum** | **1052.2** | **1660.5** | **1525.1** | **0.92** |

That table uses 4 partitions. With 1 partition the sum does not change (2385 vs 2351 ms): one partition's requests run one after another anyway. In an earlier run without lanes, 2 and 8 permits gave about the same total as 4. The default of 4 matches the four full aggregate windows that the default request slots are sized for.

## What is left

With 4 partitions DataFusion is still faster overall (1052 vs 1525 ms). The gap is largest in the join-heavy queries (Q3, Q8, Q15, Q19, Q21) and in Q2 and Q11, whose joins are small, so each one's fixed device cost dominates. The next candidates are leaving small joins on the CPU, avoiding the build-side concatenation, and the probe-key upload.

## Tests

- `concurrent_requests_run_on_their_own_lanes` (CPU and Metal): three requests are inside their workers at the same time, on three distinct lanes, and the lanes are reused afterwards.
- `tally_counts_only_its_own_thread`: another thread's increments stay out of a tally, and a nested tally restores the outer one.
- Unit tests that park requests behind a held permit now ask for `max_device_requests: 1`. The window tests check that every permit is free while the child is polled.
- All 22 TPC-H queries return correct results on Metal at SF 1 (1 and 4 partitions, also with `--cpu-row-fragments` and `--partitioned-joins`) and on the CPU backend at SF 0.1 (1 and 4 partitions). `TPCH_DEVICE_REQUESTS` sets the permit count in the example.
