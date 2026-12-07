# P1-F6b: fixed two-request global aggregate completion

Build on the separately frozen F6a bitmap baseline `f3b26b2`. Explicit SQL
`AggregateCompletionMode::Windowed` stages at most two original RecordBatches;
`PerBatch` remains default. Input shapes and kernel algorithms do not change.
Filter/project keeps its existing execution. Device profiling retains the old
per-batch boundaries; Off/Host can use window scheduling.

Each input's full Arrow backing and conservative host workspace are admitted
before retaining it across the next child poll. The shared device permit is
never held while polling input. One blocking worker owns both batches/leases,
the single shared permit and their pending states through checked completion or
drain, even after cancellation drops the awaiting stream. Each request's full
device estimate is admitted before its first upload/allocation. Count all
retained requests simultaneously; do not enlarge caps or hide estimates.

Error-free aggregate-only integer states using Batched readback synchronize
all retained backing resources, then read row/count/low/high scalar planes in
one API call per window. Kernels initialize neutral payloads too: unconditional
payload reads for zero counts are permitted, but count/range checks precede any
published result and NULL identities remain exact. Checked expression or
selection dependencies use original ordered materialization. F32 payload plans
never enter the scalar fast path. No persistent success cache or sticky-fault
shortcut is introduced. Every scalar remains checked on every materialization.

Later child/admission/preparation errors are deferred until earlier submitted
batches are checked; an earlier SQL error keeps precedence. Cancellation stops
new child polls/submissions; submitted work drains before leases/permit release.
Backend drain failure poisons the group. Partial host scalar states never become
SQL output; only EOF produces the final row. Count/SUM range proof is unchanged.

The fixed 1M/8M fixtures retain input, allocation, launch and scalar-descriptor
counts. At 256K, MultiRow per-batch estimate remains 2,175,000 B; two-request peak
is 4,350,000 B. Requests peak 1→2; host peak rises by one workspace
`11264 + 224 * batch_rows` (1M126,118,680 B,8M186,673,944 B), under original
256 MiB/64 MiB caps. (F6b numbers; the global aggregate workspace is now the
tighter bound below.) Empty EOF batches need no scalar read. With even N nonempty
batches followed by an empty batch, read API calls 3N→N/2; 9N descriptors and
36N bytes remain. Arbitrary zero-count inputs can read more initialized neutral
payload words than the prior conditional payload path; report actual bytes.
Tighter user caps can reject explicit Windowed requests; no implicit fallback
raises budgets or retries consumed input.

Tests must independently cover CPU/native Metal, modes, odd/even/empty/tail/
NULL/extreme states, source partitions, conservative simultaneous admission,
checked-error order including deferred child errors, cancel/panic/drain/poison,
resource reuse, and capture/tracing off/on. Current SQL support remains bounded
integer global aggregates. No native bridge or dependency version upgrade.

Predeclared timing: F5→F6a bitmap only; F6a→F6b completion; final same-binary
PerBatch/Windowed. Each uses unchanged five fixtures/caps/source batches,
MultiRow/Compact/Batched input/readback, separate Off/Host, five fresh repeats,
first+30warm (125/3875), preceded by25/75 smoke. Preserve exact commands, modes,
physical/resource counters, all unfavorable observations and hashes. Run
sequentially after validation; keep cohorts separate. CPU-win still requires
both primary Off fixtures >=10% faster in every paired repeat and faster,
disjoint process-p50 ranges. No crossover or gain is assumed in advance.

## Extended window (explicit opt-in, 2026-12-06)

`AdapterOptions::with_aggregate_window_requests(n)` (clamped to `2..=16`, default
2; `sql_acceptance --aggregate-window-requests n`) lets one Windowed completion
retain up to `n` original batches. With the default every count above is
unchanged and no extra estimate runs. Beyond two requests the stream only polls
its next child batch while the shared limits still have room for:

- host bytes of one more request as large as the largest this stream admitted
  (exact bytes added at admission: newly retained buffers plus workspace);
- device bytes for every request of the grown window at the largest per-request
  device estimate seen (before any window ran, the first held batch's host-only,
  allocation-free estimate); and
- one more request slot;
- **fair reserve (2026-12-07)**: in addition, after the grown window the
  shared limits must still hold request slots for a base window (two requests)
  for every other active stream and for one stream that has not started yet,
  and, for every other active stream, host bytes for one more request and
  device bytes for a base window at this stream's largest sizes. Admission
  rejects instead of waiting, so without it one stream's large window could
  make a concurrent or later query fail. A stream yet to start reserves only
  slots: its bytes cannot be predicted, and a stream's largest request can
  carry whole shared input buffers (for example the first slice of one large
  Arrow array) that later requests never add again; reserving bytes at that
  size collapsed the 8M window to two in screening. `SharedLimits::default()`
  had 18 request slots (was 16): one largest window plus that base window, so a
  single stream under default limits still reaches 16 requests per window.
  Under 16 slots it stopped at 14, which cost one extra window (+10% at
  1M / 64K, +3.3% at 8M in screening).
- **default slots (2026-12-07)**: `SharedLimits::default()` now has 72 request
  slots, 4 × (16 + 2): four concurrent streams can each grow to a full window
  while a newcomer's base window still fits. With 18, four concurrent 8M
  queries held most streams at small windows and issued about 3.5 times the
  windows of four sequential queries
  ([evidence](benchmarks/sql-shared-request-slots.md)). Slots are logical;
  the byte caps are unchanged.

The prediction only gates the next child poll. Every batch is still admitted
before it is retained across another poll, all retained requests are counted
simultaneously, caps are never enlarged, and nothing is held unadmitted. A later
batch larger than predicted is rejected by admission exactly as an explicit
window under tight caps is: no fallback, retry or consumed-input replay. The
device permit is still never held while polling; one blocking worker still owns
the window through checked completion or drain; uploads still precede launches
and launches follow source order; earlier checked SQL errors keep precedence
over later child/admission/preparation errors.

Window size changes launch-to-sync batching, read API calls (one per window) and
host/device peaks (bounded by the caps); input, launch, allocation counts and
scalar descriptors per batch are unchanged. It is a separate explicit
configuration: measurements must state it and compare against the same caps.

## Global aggregate host workspace (2026-12-06)

Global aggregate requests (PerBatch and Windowed) now admit
`aggregate_workspace(rows, inputs, outputs) = 4096 + 1024 * (inputs + outputs)
+ 12 * rows * inputs` instead of the shared projection bound
`4096 + 1024 * (inputs + outputs) + 32 * rows * (inputs + outputs)`. Projections
keep the old bound. The 12 B/row per input is the most the adapter allocates
while staging one request:

- Dense validity: the Arrow bitmap expanded to 4 B/row, then copied into the
  dense U32 flag plane (4 B/row); Compact allocates at most the same 4 B/row
  for a Dense-kind bitmap and `rows / 8` otherwise;
- the value plane: shared with the Arrow buffer when the extent matches,
  otherwise copied (4 B/row).

Each plane rounds up to 16 bytes; that rounding, plan metadata and readback fit
in the per-column/per-output constants. Aggregate outputs are never row-sized:
every readback is a 4-byte scalar word per row/count/low/high plane.
`window_tests.rs::*_aggregate_workspace_bounds_staged_host_bytes` checks the
bound against the encode/expand byte counters (shared values counted as copied)
on CPU and native Metal for Dense/Compact, Separate/Batched, serial and
parallel encoding, offset slices and NULLs; the unshared Dense case reaches the
full `12 * rows * inputs` term exactly.

Effect at 256K rows with two inputs and five outputs: 58,731,520 → 6,302,720 B
per request. Caps, admission order and device estimates are unchanged, so the
default two-request window is the same except for lower host accounting. With
`--aggregate-window-requests 16` under 256 MiB/64 MiB caps, 8M/256K now grows
to 16 requests (host peak 170,054,424 B, device peak 34,800,000 B; read API
calls 16 → 2) instead of stopping at two.

## Grouped aggregate state and compact launch ids (2026-12-06)

Each multi-row integer request now allocates its error planes and every
reduction level's state words with one `empty_tensors` call on native CPU/Metal
(one shared backing, each plane aligned to the device memory alignment) instead
of one synchronous `empty` call per plane. Other runtimes, or a backing larger
than one page, keep one allocation per plane.

- The device estimate charges every plane's alignment padding as partial
  bytes; at 256K MultiRow the per-request estimate is 2,176,512 B (was
  2,175,000 B). `allocation_bytes` counts the padded backing and residency
  charges a grouped backing whole once two of its planes are live, so the
  exact estimate/allocation/residency equalities in the budget tests still hold.
- Allocation calls per request fall from `1 + levels * words` (plus error
  planes) to one: 8M/256K 416 → 64, 1M/64K 208 → 32. Input, launch, readback and
  scalar descriptor counts are unchanged.

The integer kernel's full id (expression identity, layout, specs, state shape)
is built once on the submitting worker and interned process-wide into an exact
`u64` index (`kernel_key::intern`), keeping kernel type, cube dim, address type
and execution mode. The device thread only clones, hashes and drops that small
id. Equal full ids share an index and distinct ids never do; the map is global
so executors sharing a client cannot alias. Expression kernels keep their full
ids: interning them added about 10 ms to the first projection query.
