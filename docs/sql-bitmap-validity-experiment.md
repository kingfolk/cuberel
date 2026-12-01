# Bitmap validity expansion experiment contract

Replace ArrowAdapter's per-row `Array::is_valid` with Arrow 59.2's public
`NullBuffer.inner().bit_chunks()` reader. Expand each logical 64-bit word into
64 dense U32 0/1 entries and only the declared tail bits. Keep safe Rust and a
single final validity Vec. The no-actual-NULL path still borrows values without
allocating a validity plane. No device ABI, packed validity, upload ownership,
kernel, batch/placement policy, readback, synchronization or budget change.

Preserve independent value/bitmap offsets, nested slices, offsets past a word,
empty/all-NULL/all-valid arrays, initialized NULL payload bits and error order.
Exercise F32 and I32 independently against logical expected rows, including
non-byte-aligned tails and word boundaries. Run the all-feature CPU/native Metal
semantic/resource suites; do not skip or substitute a backend.
`profile_validity_expand_ns` still covers the whole expansion allocation/work;
its byte count remains exactly four per expanded row. No allocation or logical
upload/read/kernel counter is changed by the algorithm.

## Predeclared complete-query comparison

Use `benchmarks/sql-bitmap-validity.json`: exactly the five owned-input cases,
including the no-NULL control and full projection output, with unchanged
thresholds, NULL percentages, partitions, Batched readback and 256 MiB host /
64 MiB device caps. Five fresh-process repeats, thirty warm queries plus first,
CPU reference plus baseline/candidate Metal Off/Host: 125 processes and 3,875
samples, sequential after all builds/tests. Reverse/rotate the existing runner
order to counterbalance baseline first (three) and candidate first (two).
Keep all samples and unfavorable cases; caches are not cleared.

The baseline is the immutable owned-input binary from source `fe02db3`, SHA-256
`112bc034e793de8bed85550fa19d20544bb9519a402533fca736306ae0a87dd3`.
Merged main `585425f` has identical product Rust, examples and Cargo files.
Record that source diff, the original binary identity and exact candidate
revision, hashes, lock/toolchain/build flags, safe environment and commands.
Select `--baseline-key candidate` from the original owned-input `binaries.json`;
never silently substitute the older pre-copy baseline. Older archived runs keep
the default `stock` identity key.

Retain the existing independent full result/schema/NULL/placement/cap/drain
checks, every raw plan/stdout/stderr/exit/command, and exact equality of Metal
logical work and Host bytes/stage counters. Reject failed/incomplete/mismatched
runs. Freeze the companion scripts so archive validation regenerates every
command, sample, process summary and table without original executable paths.

Report Off whole-query process p50/p95/first medians and p50 ranges, and paired
per-repeat percentage changes, never pooled samples. Report Host expansion
observations and profiling perturbation separately; overlapping scope medians
cannot be summed or subtracted into a predicted complete-query saving. The
hypothesis is reduced expansion cost with a query benefit for nullable inputs;
no fixed speedup or CPU win is assumed. The no-NULL case is a noise/control
observation, not a mechanism speedup. Report remaining CPU gaps honestly.


## Single no-NULL follow-up, declared after the formal matrix

The formal matrix observed a +3.1% median paired Off increase in the no-NULL
control (four of five pairs slower; range -2.8% to +6.5%), although expansion is
skipped in both binaries. Keep that result unchanged. Run exactly one separate
five-repeat, thirty-warm comparison of the same control and immutable binaries,
with all five variants and the same order, caps and validation. The follow-up
manifest is `benchmarks/sql-bitmap-validity-no-null-followup.json`. Record it
separately (25 processes / 775 samples), regardless of its outcome. This probes
repeatability; it does not prove a cause or replace the formal control. No
further rerun will be used to seek a favorable control result.

The [measured report and raw evidence](benchmarks/sql-bitmap-validity.md) retain
the formal matrix and the single follow-up independently.
