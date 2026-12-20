# Pinned Metal runtime attribution protocol

This is a bounded diagnostic experiment, not a production dependency change.
Prepare an isolated copy of CubeCL `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`
and the merged Cuberel profiling baseline `9fb65ef34e51ff46a917e49fb46c690a2bd769dc`.
Never edit a Cargo checkout or the user's separate CubeCL worktree.

## Frozen study

Before sampling, fix `benchmarks/sql-runtime-attribution.json`: aggregate 1M rows
at 256K and 64K batches, aggregate 8M/256K, and 1M/256K without NULLs. The first
three have requested 20% NULLs. Threshold is 50%, one source chunk/partition,
Batched readback, 256MiB host and 64MiB device logical limits. These controls test
request-count scaling and isolate the existing validity-expansion path; they do
not remove runtime validity planes or alter the ABI.

Use five fresh-process repeats, 30 warm queries plus the first query per process.
Rotate five variants per repeat: stock DataFusion CPU, stock Metal Off, stock
Metal Host, patched Metal Host with tracing disabled, patched Metal Host enabled.
Run sequentially after every build/test finishes, with no other device benchmark.
Do not clear driver/OS caches. Record environment, binary/manifest/patch hashes,
commands, all samples, complete plans, and raw per-query trace intervals. Verify
registry dependency versions/checksums stayed fixed when switching CubeCL to the
isolated path. Preserve first samples, outliers and all failed runs separately.

Whole-query recommendations use stock Off. Compare stock Host with disabled
patched Host to expose patch/dormant/wrapper perturbation; compare patched
Host enabled/disabled to expose collection overhead. Report paired process p50
ratios and ranges as well as median process p50/p95. A delta over 5% or broad
repeat variation prevents claiming that diagnostic component values are exact
production costs. Negative deltas are variation, never an optimization claim.
No timing threshold decides correctness or silently removes a sample.

## Trace contract

The collector uses only host clocks, atomics and a bounded memory journal. It
adds no Metal/runtime read, synchronization, allocation or launch API. Begin and
JSON serialization occur outside query prepare/execute timers. Trace spans and
their bookkeeping remain inside timings, and can perturb scheduling. The
collector has process-global scope and is only valid in this dedicated,
sequential harness. It is not a supported concurrent production profiler.
A live span at sample end or a dropped event rejects the sample. A disabled
collector reads one atomic per hook, but the temporary sync-future wrapper and
harness hooks still exist; the stock comparison measures their combined effect.

The original order, data copies, waits, error checks and buffer lifetimes are
preserved. The diagnostic patch does not call `create` instead of
`create_from_slice`, skip a wait, or change error handling. Exact-result and
resource checks remain the existing acceptance harness's independent oracle.
Matched variants must retain upload/read calls and bytes, allocations, launch
counts, completed requests, and result counts. Trace clone1/clone2/write-copy
counts and bytes must match actual input upload counts and payloads.

- `client_clone1`: the first explicit `slice.to_vec`. `client_clone2`: the
  second explicit `data.to_vec` plus `Bytes::from_bytes_vec`, including its
  aligned allocation/copy. Their byte counters are payload per call, not a
  physical memory-traffic measurement. `Vec<u8>` has reported alignment 1;
  this pinned `Bytes` constructor enforces `align_of::<u128>()` by allocating
  and copying when the reported alignment is smaller. Thus the second scope
  contains another source-level payload copy; it is not pure memcpy timing.
  `client_layout` is layout policy/handle creation.
- `client_create_enqueue`: submission call; `client_create_queue`: elapsed
  from just before submission to entry on the server thread. These overlap.
- `server_create_task`: initialization plus write on the server thread.
  `metal_initialize` includes pool reservation/binding and any relocation;
  `metal_storage_alloc` is the actual new shared MTLBuffer allocation API.
- `metal_write` includes resolving, the existing flush and event wait, and
  host copy into shared Metal storage. `metal_write_flush` and
  `metal_write_wait` separate these; `metal_write_copy` measures the existing
  contiguous/pitched CPU copy and records payload bytes.
- `client_sync_dispatch` includes waiting for queued server tasks and returning
  the sync future. `client_sync_queue` ends when its server closure starts;
  `metal_sync` is claim check/stream resolve/flush. `client_sync_await` measures
  polling that returned future, including the existing Metal event wait.
- `metal_launch` measures the server launch body; nested `metal_kernel_load`
  measures the existing compiled-kernel cache/load call. Counts must reconcile
  with actual launches, so queued kernel work is not mislabeled as pure waiting.
- `client_read_dispatch`, `client_read_queue`, `server_read` similarly locate
  read-side queue/server work. `metal_event_wait` covers every existing
  `MetalEvent::wait_sync`; it is nested in write/read/await scopes.
- `metal_flush_work` / `metal_flush_signal` classify the existing full flush
  by whether it carries dispatches, and are nested in `metal_flush`. They
  describe command-buffer content, not GPU timestamps or kernel busy time.

All intervals share one process monotonic clock. Retain timestamps to compute
union/intersection, especially the overlap between the client sync queue and
server write waits. This identifies work observed while the caller waits;
it is not a pure scheduler-latency counter. Nested totals cannot be added.
DataFusion may complete an extra empty request: it opens no device sync.
Aggregate sync counts must equal nonempty requests, independently derived from
rows and the fixed batch size, rather than all completed requests.

Per-event timelines, exact operation counts and byte reconciliation provide
attribution; separate summarized medians cannot establish causality.

## Reproduce

```sh
cargo build --locked --release --all-features --example sql_acceptance \
  --target-dir /private/tmp/cuberel-runtime-stock
python3 scripts/runtime_attribution/prepare.py \
  --runtime-repo /path/to/exact/pinned/cubecl/git/checkout \
  --out /private/tmp/cuberel-runtime-probe
cd /private/tmp/cuberel-runtime-probe/cuberel
cargo build --offline --release --all-features --example sql_acceptance \
  --target-dir /private/tmp/cuberel-runtime-probe-target
# Back in the stock Cuberel repository, before sampling:
python3 scripts/runtime_attribution/verify_build.py \
  --prepared /private/tmp/cuberel-runtime-probe \
  --stock-repo /path/to/cuberel \
  --stock-binary /private/tmp/cuberel-runtime-stock/release/examples/sql_acceptance \
  --probe-binary /private/tmp/cuberel-runtime-probe-target/release/examples/sql_acceptance
python3 scripts/runtime_attribution/study.py \
  --stock /private/tmp/cuberel-runtime-stock/release/examples/sql_acceptance \
  --probe /private/tmp/cuberel-runtime-probe-target/release/examples/sql_acceptance \
  --manifest benchmarks/sql-runtime-attribution.json \
  --build-identity /private/tmp/cuberel-runtime-probe/verified-build.json \
  --out /private/tmp/cuberel-runtime-attribution --repeats 5 --warm 30
```

If reusing a target directory, copy the stock binary elsewhere **before** building
the patched runtime and pass that immutable copy to verification and the study.
`verify_build.py` checks source digests, the stock baseline diff, and the exact
21 git-to-path package substitutions. Archived evidence can be revalidated after
relocation with `study.py --out ARCHIVE_DIR --analyze-only`; this checks recorded
identity consistency and samples without requiring the original binaries to
remain installed. Live collection verifies their hashes.

The isolated patched harness may update the lockfile only to replace the same
CubeCL packages with paths. Compare all registry package name/version/source/
checksum tuples before trusting the build; do not accept a resolver upgrade.
`prepare.py` emits the exact runtime/harness patches and recipe identity for
review and archiving. The normal product sources and pinned Cargo dependency
are untouched. No performance improvement is asserted by adding these tools.

The [2026-11-29 measured baseline](../../docs/experiments/benchmarks/sql-runtime-attribution.md)
records all variants, perturbation, exact work and the remaining mixed intervals.
