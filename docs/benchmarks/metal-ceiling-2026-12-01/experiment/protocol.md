# 2026-12-01 M1 feasibility experiment

Baseline cuberel ffabee4, CubeCL 5037c063, exact sql_acceptance fixture.
No benchmark result is a general SQL claim. CPU reference is DataFusion 55.2.
Measure current implementation with 64K/256K/1M requests and both CPU and GPU.
Native prototype: same predicate x < 50, x/y independent nullable arrays,
I64 sum, count(*), count(y), I32 min/max, bitmap offset 3. No generated pattern
or expected result may be used by timed evaluators. CPU independent scalar oracle.
Prototype variants: dense/bitmap, reusable resident input/repeated input memcpy,
one command buffer vs sequential chunks, register-loop plus SIMD reduction.
Timers include encoding/submission/wait/result CPU merge; copies included in
copy modes. Compilation, input fixture, oracle, validation excluded, as stock.
Native prototype omits SQL planning, adapter resource/cancellation policies;
label its boundaries, do not call a faster microbenchmark a production win.
If integrating prototype under SQL harness preserve query planning and Arrow
output timer and validate against harness oracle; label experimental semantics.
Keep all first and warm samples, rotate order, repeated fresh processes,
run all performance jobs sequentially, retain failures and uncertainty.
