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
256 MiB/64 MiB caps. Empty EOF batches need no scalar read. With even N nonempty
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
- one more request slot.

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
