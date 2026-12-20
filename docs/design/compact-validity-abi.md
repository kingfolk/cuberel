# Compact input validity ABI foundation

The public dense reference `BindingLayout::new` stays ABI v4 and preserves its
hash sequence and codegen version 9. A snapshot-specific compact layout uses
`COMPACT_INPUT_ABI_VERSION` (v5), representation in its structural identity and
expression codegen version 10. Row counts, handles, scalar values and bitmap
contents do not enter the identity. All-valid versus bitmap is a physical layout
choice, independent of the program's logical nullable output type.

A bitmap input stores native-endian U32 words: logical row i reads bit i % 32
from word i / 32. Physical length is ceil(rows / 32), with unused tail bits zero.
The following transport layer normalizes each source bitmap's own offset before
upload; numeric values independently use their slice extent. All-valid input
omits its validity binding and produces true validity in the scalar emitter.
Output validity, masks, selected indices, checked-error planes and aggregate
states remain dense. Nullable output schema and checked effect boundaries remain.

Buffer preflight/narrowing/registration use each slot's physical length, rather
than assigning row_count words to a bitmap. The existing U32 byte-end, alignment,
service and allocation-wide output-alias checks remain. Fused kernels must use
the identical snapshot layout for declaration, registration and identity; this
is wired by the following input layer. No reduction tree or F32 policy changes.

Independent CPU/native Metal tests read bits 0/31/32/127/128, verify NULL payload
canonicalization, all-valid inputs and distinct dense/compact identities. Pure
layout tests accept five words at 129 rows and reject row-sized/truncated bitmap
metadata; a legacy hash fixture verifies the unchanged v4 sequence.
