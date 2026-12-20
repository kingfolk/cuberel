# Current Metal completion attribution

This is a diagnostic tool, not a production optimization or dependency change.
Fixed product baseline: merged `f9a1b0b`, identical product/examples/Cargo to
bitmap implementation `ac6411c`. Use its immutable all-feature release binary
SHA-256 `4f8c8cfd978bb89e3ac877b141d0968f3fcc520fc9ce3308a2ceccbbbfce074c`.
CubeCL remains `5037c0639ce3b1205392bdbe43dcf25e2ea09e29`. `prepare.py` copies
these exact Git trees into a new temporary directory; it never edits Cargo
source caches, the user's CubeCL worktree or the production dependency.

## Frozen protocol, before sampling

`benchmarks/sql-completion-attribution.json` fixes aggregate 1M/256K, 8M/256K,
1M/64K and 1M/256K without NULLs; threshold 50%, requested NULL 20% except the
control, one source chunk/partition, Batched readback, host 256 MiB / device
64 MiB logical caps. Five fresh-process repeats, 30 warm plus first. Rotate CPU,
stock Metal Off, stock Host, probe Host dormant and probe Host enabled, reversing
even repeats before rotation. This counterbalances each comparison with baseline
first three repeats and candidate first two. Total: 100 processes / 3,100 samples.
Run all processes sequentially after every build/test finishes. Caches are not
cleared; retain every first query, outlier, regression and failed run.

Compare Off/Host, stock Host/dormant and dormant/enabled independently, using
paired per-repeat process-p50 percentages plus their ranges. A >5% median delta
or broad variation prevents treating diagnostic component values as exact
production costs. No performance threshold decides correctness or removes data.
Per process use nearest-rank warm p50/p95, then summarize across five processes;
never pool samples or derive a saving by subtracting separate scope medians.

## What is measured

Reuse the [host journal](../runtime_attribution/README.md) for input creation,
server queue/dispatch, initialization/write/copy, kernel loading/submission,
checked-sync dispatch/queue/await, read bodies, flush kinds and existing event
waits. Extend the owned `create(Bytes)` path, not the obsolete cloned-slice path.
`client_owned_bytes` covers aligned Bytes construction; its payload counters,
Metal writes and queue calls must match logical uploads. Clone events must be
absent. All Metal result/work/byte/stage/read-descriptor/input/fusion counts must
match, and the independent SQL oracle checks exact values/schema/NULL/placement,
caps and reservation drain.

The existing Metal command-buffer completion handler receives a scalar journal
token before its existing commit. After its existing temporary release and
fault handling, it reads GPUStartTime/GPUEndTime and kernelStartTime/kernelEndTime
only when tracing is enabled. No extra callback, command buffer, encoder,
launch, read, GPU wait, flush or barrier is introduced. No Objective-C object
crosses a new thread boundary, no unsafe Send is added, and error order remains.
The dormant path still captures an optional token and checks one atomic per hook;
the dormant control measures that code/layout effect.

Apple defines [GPU timestamps](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime)
as command-buffer execution start/end in system mach time, valid after GPU
completion. [kernelStartTime/kernelEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelendtime)
measure CPU driver scheduling, **not a compute shader kernel**. GPU interval
union is observed command-buffer execution wall time, not GPU occupancy, shader
cycles or isolated arithmetic throughput. A work-buffer span includes gaps
between buffers. Host journal Instants and native timestamps remain separate
clock domains; no cross-domain subtraction or host/GPU overlap is inferred.

A shared event can signal before the command buffer completion notification.
After query timers end, `finish` therefore waits only for delivery of already
installed callback journal entries (bounded ten seconds), then serializes.
It calls no Metal/runtime API. This postquery journal drain and serialization
can affect the next sample's cache/scheduling state; retain `callback_drain_ns`
and compare enabled/dormant whole-query results. It is not hidden GPU-time
subtraction or an optimization. CPU/GPU clock states are not controlled.

Each sample requires zero pending/dropped callbacks, contiguous unique buffer
IDs, completed status and valid positive GPU start/end timestamps. Missing GPU
times reject the sample, never become measured zero. CPU scheduling timestamps
may both be unavailable and remain null. Native work/signal buffer counts must
match host work/signal flush counts, total buffers must match flushes, and sum
of dispatches must match logical kernel launches. Empty requests may have zero
buffers; they do not manufacture device intervals. Journals have fixed bounds.

## Reproduce

```sh
python3 -B scripts/completion_attribution/prepare.py \
  --runtime-repo PINNED_CUBECL_CHECKOUT --out NEW_TEMP_DIR
# In NEW_TEMP_DIR/cuberel (isolated diagnostic lock replaces 21 Git packages):
cargo build --offline --release --all-features --example sql_acceptance \
  --target-dir TEMP_TARGET
# Back in the canonical Cuberel repository:
python3 -B scripts/completion_attribution/verify_build.py \
  --prepared NEW_TEMP_DIR --stock-repo . \
  --stock-binary IMMUTABLE_BITMAP_BASELINE --probe-binary FROZEN_PROBE
python3 -B scripts/completion_attribution/study.py \
  --stock IMMUTABLE_BITMAP_BASELINE --probe FROZEN_PROBE \
  --manifest benchmarks/sql-completion-attribution.json \
  --build-identity NEW_TEMP_DIR/verified-build.json \
  --out NEW_STUDY_DIR --repeats 5 --warm 30
python3 -B scripts/completion_attribution/summarize.py --out NEW_STUDY_DIR
```

Keep both binaries immutable before/after sampling. The verifier checks exact
product-source equivalence, pinned runtime/harness digests and unchanged registry
package versions/checksums for all 21 Git-to-path replacements. Archive both
patches, recipes, source/lock/build/script hashes, safe environment, commands,
full plans/stdout/stderr/exits, host/native JSONL and all summaries.

After relocation use the frozen archive's scripts:
`study.py --out STUDY_DIR --analyze-only`, then `summarize.py --out STUDY_DIR`.
No original binaries are required for offline validation. An invalid native
record prevents COMPLETE, even if host traces and SQL results pass. Script
hashes bind the reused host validator, native parser and work-counter contract.

The [measured report and raw evidence](../../docs/experiments/benchmarks/sql-completion-attribution.md)
record all four cases and matched perturbation controls.
