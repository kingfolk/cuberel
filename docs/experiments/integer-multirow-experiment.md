# P1-F5 predeclared fixed-fixture experiment

2026-12-05. F4 baseline `7c64dc0`, immutable executable SHA-256
`22920f85d74789c4ad02ca3b7a5fa402ed4c44cf42816a39ad52447a4cede79f`.
See the [algorithm contract](integer-multirow-contract.md). All three studies
are declared before performance sampling; no percentage or CPU win is assumed.

## Fixed resource arithmetic


Use `benchmarks/sql-integer-multirow.json`. All three formal studies above use
five repeats × five cases × five variants × 31 samples: 125 processes / 3,875
samples each, 375 / 11,625 total. One-repeat/two-warm smoke studies precede them.
Both Metal sides use the explicit Batched/Compact settings, including the F4
baseline; only the candidate receives its requested reduction-mode flag.

For aggregate rows R, batch B in {65536,262144}, N=R/B: value bytes=8R;
bitmap bytes=2N*ceil(B/32)*4 for NULL 20%, otherwise zero. Parent/candidate input
payload and descriptors are equal. Fixture aggregate arguments share y validity
and have a separate predicate row count. Pairwise has 11 words per block and
three levels, with per-batch partial bytes
44*(ceil(B/64)+ceil(B/4096)+ceil(B/262144)). MultiRow has six words per block and
two levels, with per-batch partial bytes 24*(ceil(B/512)+1). Exact allocation bytes
are payload + N*partial; per-request/peak device bytes are payload/N + partial.
Allocation calls are 34N versus 13N, launches 11N versus 2N. Host graph partials
are N on both sides and merge dispatches 10N versus N. Other graph/profile byte
counts match. Readback remains 3N calls, 36N bytes, 9N descriptors. Count reads
stay zero, fused N/unfused 1, input/completed requests N+1 (empty fixture included).
Both caps and logical host peaks match; no increased budget or hidden rebatching.

Primary nullable expected: payload 8,650,752; allocation bytes 9,383,088 →
8,700,000; max request 2,345,772 → 2,175,000; allocation calls 136 → 52;
launches 44 → 8. At 8M, launches 352 → 64. For 1M/64K MultiRow allocation is
8,700,288, max request 543,768, calls 208, launches 32. No-NULL 1M MultiRow
allocation is 8,437,856 and max request 2,109,464.

Projection is an unchanged control: payload 802,816, five input descriptors,
one upload, 16 allocations / 3,432,580 bytes, max/peak device 3,432,580, 11
launches, seven readback calls/descriptors / 629,140 bytes, one count read,
two requests, fused zero/unfused two, 26,214 output rows. No new reduction runs.
Every required counter MUST be present and nonnegative integer; wrong mode,
command, omitted metric, malformed byte field or formula mismatch rejects the
cohort. No optional blank becomes a measured zero.


## CPU-win interpretation

Report all three studies without selecting a favorable cohort. For an F5 bounded
CPU-win claim, both the F4-to-MultiRow study and the same-binary study MUST pass
the P1 primary-case gate independently (both 1M/8M, >=10% every paired repeat,
favorable disjoint process-p50 ranges). The dormant Pairwise study is a refactor
control, not a candidate expected to beat CPU. First/p95 and CPU-favorable controls
remain visible regardless of this warm-query gate. A pass applies only to this
explicit configuration and these fixtures; it does not establish a general GPU
advantage or justify automatic placement/default changes.
