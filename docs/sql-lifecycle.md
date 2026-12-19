# Shared SQL resources and stream lifecycle

`AdapterOptions::with_executor` creates one shared resource group for all its
clones, queries and partitions. Its defaults are 256 MiB logical device bytes,
512 MiB logical host bytes, 72 in-flight/waiting requests (four full
aggregate windows, each with a base window kept for another stream) and 64
polled streams.
The device gate is FIFO and admits `max_device_requests` (default 4) blocking
requests at a time. Each running request takes one of as many lanes, a device
stream of its own, so requests of different partitions or queries overlap on the
device while the group uses a bounded set of streams and their memory pools (see
[Concurrent device requests](#concurrent-device-requests)). To share the same
limits across independently registered adapters, pass a cloned controller:

```rust,ignore
use cuberel::datafusion::{AdapterOptions, SharedLimits, SharedResources};
let resources = SharedResources::new(SharedLimits {
    max_device_bytes: 128 * 1024 * 1024,
    max_host_bytes: 256 * 1024 * 1024,
    max_requests: 8,
    max_streams: 32,
    max_device_requests: 2,
    ..Default::default()
});
let options = AdapterOptions::with_resources(executor.clone(), resources.clone());
// Register options.clone() in each participating session.
let snapshot = resources.snapshot();
```

Separately created controllers are independent, even for the same device. Direct
Executor calls and other applications are outside this accounting domain; this
does not reserve all physical device memory or replace DataFusion's memory pool.

## Admission, accounting and backpressure

An unpolled stream reserves nothing and submits nothing. On first poll it reserves
a stream slot and a small bounded scalar/metadata workspace. It pulls one child
batch, then atomically reserves input retention, conservative host workspace and
a request slot before waiting for the device gate. There is no prefetch producer.
The next child batch is not pulled while the current output awaits the consumer.
GROUP BY is the exception to one step at a time: it has no output before EOF, so
it gathers its next request while one is in flight on a task of its own
(`src/datafusion/readahead.rs`). `readahead_overlap_ns` and `readahead_wait_ns`
count the host time that overlapped a request and the time spent waiting for one.
With `AdapterOptions::with_request_readahead` (default off) hash join probes do the
same. Joins that mark build rows on the device emit nothing before the end of
their input either. The others return each request's output before submitting the
next, so nothing new reaches the device while the consumer holds that output, and
they return only between child batches: a child poll left unfinished could hold a
permit that nobody drives. That keeps unbounded probe sides and joins with a
limit out, and a probe selected on the device straight from a memory scan has no
host time to overlap. Each stream still has one request in flight. The
batches gathered ahead are charged to `SharedLimits::max_readahead_bytes` (64 MiB
by default; 0 turns reading ahead off), not to the host limit. Without room the
stream waits for its request and gathers the rest as usual, so reading ahead
never fails a query. `readahead_requests` counts requests gathered ahead at least
in part, `readahead_denied` the refusals.
Aggregate streams similarly retain only bounded scalar state between requests.

Byte/slot exhaustion returns `SharedResourceError` immediately, with the resource,
required amount and limit. It does not retain an unadmitted batch in an unbounded
wait queue. Byte waits while holding inputs/outputs could deadlock nested device
fragments or a collecting consumer. Caller-visible failure also preserves batch
and checked-error boundaries: no automatic CPU retry, splitting or rebatching.
Nested child streams are polled before acquiring the device gate.

Input Arrow allocations are deduplicated by allocation base within the group;
clones/slices and repeated columns do not multiply the charge. A slice retains
its original allocation capacity. Externally owned Arrow buffers expose only
their visible extent, so that is the available conservative logical charge.
Host workspace reserves 4096 bytes plus 1024 bytes per input/output column and
32 bytes per input/output column per input row, covering bounded adapter
metadata, plane expansion, upload/readback copies and packing.
This intentionally overestimates many aggregate-only workloads.

After typed preflight, M2's conservative ResourceEstimate reserves shared device
bytes before upload. Per-executor ResourceBudget still applies independently.
The estimate includes input, validity, masks, scan/selection, errors, aggregate
states and output capacity, without credit for asynchronous temporary retirement.
Waiting requests hold host reservations but have not allocated device buffers.

Ready/delivered output uses a different lifetime: its actual Arrow buffer charge
is transferred atomically from workspace credit and attached to immutable buffer
owners. Dropping the stream does not release bytes still retained by a consumer's
batch/array clone or slice. Concrete Arrow types, offsets, metadata and validity
are preserved without copying the output values. A reservation conservatively
covers its output batch until the last attached buffer owner disappears.

Upstream source caches, CPU operators/exchanges, allocator bookkeeping, backend
staging/caches, driver metadata and physical memory peaks are not included. The
group bounds adapter-owned retained buffers/workspaces, not whole-process RSS.

## Concurrent device requests

`SharedLimits::max_device_requests` (default 4, at least 1) is the number of
gate permits. A request reaches the gate only after its admission and its child
poll, from the future its own stream is polling, and its blocking worker holds
the permit only while running device work: a worker never waits on another
stream, so permits cannot deadlock. A request parked at the FIFO gate while its
consumer stalls could take a permit that a request the consumer waits on needs.
So a request with another gathered behind it runs on a task of its own, which
passes the gate whether or not its stream is polled.

The worker takes a lane, one of `max_device_requests` fixed CubeCL stream ids,
and runs its device work there, returning the lane before the permit. Without
lanes each blocking thread would get its own stream and memory pool, and
consecutive requests would move between streams. Device bytes are admitted
before the gate, so the byte limits bound all running requests together;
CubeCL keeps up to one memory pool per lane. Buffers that later requests share
(join build tables, cached inputs) are completed before they are shared.
`max_device_requests: 1` restores one request at a time.

TPC-H SF 1 on Metal (G8): with 4 partitions, 4 lanes cut the 22-query sum
from 1660 to 1525 ms (3 runs, medians); with 1 partition the sum is unchanged.
A gate of 4 without lanes regressed Q6, a single windowed aggregate (37 to
80 ms in some runs), from requests moving between per-thread streams.

## Cancellation and errors

Drop stops pulling input and cancels admission waits. A queued worker checks the
cancellation flag before work. Once running, it owns the input, byte reservations
and gate until complete/materialize finishes. Dropping/aborting its awaiting future
does not release those resources or preempt GPU kernels. A bounded detached worker
finishes cleanup; Drop does not synchronously wait on the async executor thread.

Worker errors and unwinding panics drain the backend before releasing admission.
If the drain itself fails/panics, the group is poisoned and rejects future work;
it cannot claim that unsafe capacity is reusable. A hung backend can retain its
bounded worker/reservations indefinitely; no fixed cancellation deadline is
promised. Ordinary checked/budget failures release resources and permit reuse.
Aborting panics/process OOM are outside Rust unwind recovery.

No global aggregate row is emitted before EOF or after a later batch error.
Filter/project consumers can already have received earlier successful batches.
`snapshot()` exposes live/peak logical host/device/request counts, polled streams,
successful completed requests, canceled/failed streams, rejections and poison state.
An abandoned polled stream counts as canceled even if it had consumed its last
batch without polling EOF. These are group counters, not per-query driver metrics.

Tests include allocation deduplication, sliced nullable output ownership,
pre-upload byte rejection, separate-adapter sharing, slow consumers, canceled
waiters, latched detached workers, panic drain/reuse, and real CPU/native Metal
filter/global/exchange paths. A worker latch verifies ownership without relying
on a particular kernel duration or unsafe memory access.

An optional [batch policy](sql-batch-policy.md) checks actual worker input rows
before workspace reservation/upload. It does not rebatch input or weaken byte
admission, output ownership or cancellation/drain guarantees.
