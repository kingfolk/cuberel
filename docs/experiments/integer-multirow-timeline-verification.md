# F5 final timeline-integration verification: 2026-12-06

Main advanced again to query timeline/flamechart `6920ce4` after the complete
F4 and capture-enabled-main comparison cohorts. Preserve both cohorts and their
frozen-source claims. They are versioned measurements, not a claim about every
future main revision. PRs #69–#71 are drafts while this integration is verified.

The F5 integer kernel, grouped layout, row/error semantics and resource formulas
remain unchanged. Integrate already-merged main, preserve trace hooks and verify
Pairwise/MultiRow with tracing off/on (same values/counters, bounded spans, clean
seal and drain), alongside existing lifecycle/resource/regression checks. Do not
include or merge unrelated open PRs merely to follow moving main.

After the final integrated build is frozen, run one additional same-binary
Pairwise-versus-MultiRow check with matched DataFusion CPU. Use the existing five
fixtures, five fresh repeats, first plus 30 warm, CPU and Metal Off/Host in the
existing rotated/reversed order: 125 processes / 3,875 samples. Precede it with
one-repeat/two-warm smoke (25 processes / 75 samples) and CLI boundary checks.
Batched uploads/Compact input/Batched readback, original 256 MiB/64 MiB caps,
resource formulas and exact result validation stay. Capture and host timeline
must be disabled in the performance plans; trace-on tests are correctness only.
No builds/tests or competing benchmark jobs overlap the timing processes.

This is a final integration/regression confirmation, not a replacement or pooled
selection of the two prior full three-study cohorts. Report every regression,
first/p95/process range and the candidate-Off versus CPU gate honestly. It does
not establish a new CPU-win claim by itself: that requires the predeclared full
matched-study gates. No gain, CPU crossover or default change is assumed.
