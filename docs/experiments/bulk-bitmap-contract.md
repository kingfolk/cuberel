# P1-F6a: owned bulk compact-validity encoding

Base: F5 merged main `9a22b3482a1fcbd7b4e51a44654adaaeda77feab`.
This first F6 layer changes only host construction of the existing compact
validity plane. It does not complete the later cross-batch F6 delivery.

Byte-aligned bitmap views on little-endian hosts copy complete U32 words in
one owned aligned Bytes extension. The final partial word is separately masked;
no prefix, dirty tail, beyond-view byte or borrowed pointer escapes. Other bit
offsets, big-endian hosts and dense flag packing use a fixed 1024-byte stack block
with native-endian words. Full shifted words use one little-endian U32 load
plus the checked fifth byte, instead of a per-byte assembly loop. All-valid omission, exact length, 16-byte owned alignment,
input ABI/kernel identity, backing/admission accounting, physical input batch
sizes, upload/launch/readback counts, effects and lifetimes remain unchanged.
Dense default behavior stays unchanged. No full-size temporary bitmap is added.

Independent tests cover zero/short/long tails, arbitrary bit/byte offsets,
minimal source buffers, dirty prefix/tails, block boundaries, ownership and
alignment; existing CPU/native Metal compact Arrow/semantic/resource tests apply.

Before timings freeze source/binary and verify against F5's preserved timeline
binary SHA `d3ea44dac5a01da489a6bf0f623c8c28a37ab96f7bd9658f460ae37d57bd7b3c`.
Both use MultiRow, Batched upload/readback, Compact validity, profiling Off/Host
separately, capture/timeline disabled and the original 256 MiB/64 MiB caps.
Use the same five fixtures/rotated order, five fresh repeats and first+30 warm
(125 processes / 3875 samples), preceded by 25/75 smoke and exact checks.
This is a complete-query A/B; physical work/bytes/peaks must match. Preserve all
regressions. Do not infer an end-to-end gain from a smaller encoding scope.
Later F6 completion-window comparisons must retain a separate frozen bitmap
baseline and report their own resource and request/read-scheduling changes.
