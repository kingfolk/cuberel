# P1-F6 frozen, separately attributed comparisons

The [bitmap contract](bulk-bitmap-contract.md) and
[completion-window contract](aggregate-window-contract.md) are declared before
accepted timing samples. The shared five-case matrix is
`benchmarks/sql-f6.json`; use the SQL executor with ordinary host Arrow input.

Freeze three immutable executables: F5 timeline source `aa21ffb` (merged tree
`9a22b34`, SHA `d3ea44dac5a01da489a6bf0f623c8c28a37ab96f7bd9658f460ae37d57bd7b3c`),
bitmap source `f3b26b2` (SHA `630eb36fc7f3ee19a7b6fcbeecf8bb37cbdee4814955669d749708da8570b909`),
and the final validated window source. Record exact source, test and binary hashes.

Run these three independent studies, in this order, with no pooling or timing
selection: F5→bitmap (both PerBatch); bitmap→final Windowed; identical final binary
explicit PerBatch→Windowed. All Metal variants use MultiRow, Compact, Batched
upload/readback, original source batches and 256 MiB host / 64 MiB device caps.
CPU uses the matched DataFusion source/session batch size and original caps.
Older binaries lack completion CLI/CSV fields, so only those archived versions
omit them; final candidate and both final same-binary modes must be explicit.

For each study: first one-repeat/2-warm smoke (25 processes/75 samples), then
five fresh-process repeats with first+30warm (125/3875), using existing rotated/
reversed CPU/Metal Off/Host order. All builds/tests finish before sequential
performance work. Retain CLI errors, raw stdout/stderr, argv, sanitized environment,
exit status, plan diagnostics, counters, first/warm observations and thermal
warnings. Capture and host timeline must be disabled in actual performance plans.

Use Off full SQL latency for performance decisions. Preserve every first/p95,
projection/no-NULL/batch-size regression and Host perturbation. Percentages are
medians of paired per-process changes; report complete ranges. Host scopes are
observations of nested/runtime operations; neither differences nor sums of
scope medians prove pure GPU/driver cost or independently recoverable savings.

All physical F5 MultiRow work remains fixed except the declared window read
scheduling and simultaneous resource reservations. Check exact formulas, source
rows/empty requests/fusion/outputs, read descriptors/bytes, separate Host scopes,
resource caps and drain, then independently relocate/recompute the raw evidence.
Neither an improved counter nor one favorable repeat establishes a CPU win.
The existing P1 gate requires candidate Off <=90% of matched CPU in every paired
repeat and max(candidate) < min(CPU), for both primary fixtures. State actual
results; no GPU/CPU crossover, default change or F7 acceptance is assumed.
