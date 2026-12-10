# Dictionary predicate bitmaps (LingoDB adoption 1/6)

Predicates over one immutable snapshot string dictionary still use DataFusion to evaluate SQL semantics once per distinct value and NULL. At most 16 matching code ranges retain the existing comparison path. More dispersed matches now use a packed U32 bitmap instead of declining device placement. This expands eligible work; no universal speedup is implied.

## Expression and ABI

`Expr::in_bitmap(words)` accepts an I32 expression. Code `c >= 0` tests bit `c % 32` of word `c / 32`. Negative and out-of-table codes are valid false; NULL stays NULL. Empty input words normalize to one zero word. Every load uses a safe word index, including invalid row payloads. The operand type and U32 addressable byte limit are checked during preparation; the device page and binding limits are checked before allocation.

Prepared programs own immutable table payloads. ABI v6 adds read-only bitmap buffers with lengths independent of row count. Kernel identities include table indices and lengths, excluding contents. Same-shaped predicates reuse compiled code with different runtime bindings. `same_program` and fusion deduplication include the actual table contents; rebinding to a fused union remaps table IDs as well as fields. Programs without lookup tables retain their prior ABI and kernel identities.

Ordinary/selected expressions, fused pairwise and multi-row global aggregates, and fused/unfused GROUP BY accept these tables. A request uploads each table its executed program/union needs and retains its handle through the existing completion/error boundary. No cross-request device table cache is introduced.

## Resources and limits

`ResourceEstimate::lookup_bytes` charges the exact uploaded word bytes, including the empty-table zero word. Empty row batches upload no tables. Global/pipeline admission includes lookup bytes before upload; SQL grouped requests conservatively charge each program's tables and complete each piece before the next. Lookup buffers remain read-only and obey existing allocation-wide output alias checks.

The dictionary limit remains 2^24 distinct values, so one predicate bitmap is at most 2 MiB. The range collector stops growing once bitmap selection is known, avoiding an O(D) vector of isolated intervals. Planning still scans all dictionary results to reject unsupported NULL results; bitmap construction and upload have real costs.

Volatility, dictionary identity, snapshot immutability, NULL behavior and output type checks retain their prior contracts. Bitmap contents are not SQL text or generated Rust source. Utf8, LargeUtf8 and Utf8View retain their original Arrow output types.

## Validation

Focused regression files are `tests/bitmap_lookup.rs` and `tests/datafusion_bitmap_predicates.rs`. They cover bit boundaries, negative/large/NULL codes, empty tables, same-shaped changed bindings, Required fused filtering/aggregation, budget rejection before allocation, sliced snapshot arrays, SQL three-valued predicates, same-session predicate replacement and fused/unfused grouping. Both CPU and native Metal are required when their features are enabled.

The implementation stack follows the [source study](lingodb-runtime-optimizations.zh-CN.md). Performance results and exact validation commands are recorded with the PR after execution.

Completed validation and the fixed 132-sample screen are recorded in the [evidence report](benchmarks/lingodb-01-dictionary-bitmaps-2026-12-09/README.md).
