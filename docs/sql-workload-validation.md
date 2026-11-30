# SQL workload candidates for CPU/GPU validation

This document records real analytical workloads and future Cuberel experiments.
It covers both GPU opportunities and CPU-favorable controls. External results
establish feasibility on their reported systems, not a Metal/M1 speedup. Proposed
queries below are illustrative, not statements already supported by Cuberel.
No new operators or performance policy are enabled by this document.

## Published workload evidence

| Workload | Published evidence | What to validate locally |
|---|---|---|
| Global order-to-cash analytics | IBM reports a Nestle proof of concept over TB-scale data across 44 tables, with a GPU-accelerated Presto refresh reduced from about 15 to 3 minutes | Bounded fact/dimension joins followed by grouped revenue/count metrics; measure complete query, not just join kernels |
| A/B experiment event processing | Snap reports faster join/repartition-heavy Spark jobs, including 1.5–3x runtime improvements in its tests with the same machine count; simple sums and I/O-bound jobs benefited less | Join events with experiment assignments, group by experiment/variant, and calculate several metrics in one device pipeline |
| Web/log analytics | Sirius reports strong hot-run results on ClickBench using a GH200 and GPU-cached data; string contains and some top-N queries remained bottlenecks | Repeated filters, substring predicates and grouped counts over the same event columns, explicitly separating first load from resident reuse |
| Batched text transformation | RAPIDS libcudf implements UTF-8 string filters/transforms using offsets and contiguous bytes, with allocation and output construction affecting performance | Exact byte/NULL/offset semantics, predicate-only processing first, then bounded variable-length output |

Primary sources:

- [IBM and Nestle proof of concept](https://newsroom.ibm.com/2026-03-16-ibm-and-nvidia-announce-expanded-collaboration-at-gtc-2026-to-advance-ai-for-the-enterprise)
- [Snap engineering report](https://eng.snap.com/snap-nvidia-gcp)
- [Sirius ClickBench methodology and limitations](https://developer.nvidia.com/blog/nvidia-gpu-accelerated-sirius-achieves-record-setting-clickbench-record/)
- [RAPIDS string representation and transformations](https://developer.nvidia.com/blog/mastering-string-transformations-in-rapids-libcudf/)
- [GPU string LIKE/regex API](https://docs.rapids.ai/api/cudf/nightly/libcudf/api_docs/strings_contains/)

These implementations use NVIDIA hardware/libraries; cuDF is not directly a
Metal implementation. Published cluster cost savings are not per-query speedups
on a shared-memory laptop. Schemas, data distributions, hardware, warm/cold
conditions, result export and comparison engines must be fixed independently.

## Candidate queries and capability prerequisites

### Order and experiment analytics

```sql
SELECT c.region, p.category, SUM(o.amount) AS revenue, COUNT(*) AS orders
FROM orders o
JOIN customers c ON o.customer_id = c.id
JOIN products p ON o.product_id = p.id
WHERE o.event_day >= 20000
GROUP BY c.region, p.category;
```

Begin with bounded I32 keys and amounts, unique dimension build keys, explicit
join NULL rules and a declared aggregate overflow contract. Sweep fact-table
rows, dimension cardinality, selectivity, group count and key skew. Use fixed
seeds and independent CPU/oracle results. A larger relation or high cardinality
does not guarantee a GPU win; random access, hash collisions and skew can dominate.
Group-by/join support and their resource contracts are prerequisites.

For an A/B variant, join events to experiment assignments and group by experiment
and variant with multiple counts/sums. Only introduce statistical expressions
once their numeric and NULL behavior is defined. The hypothesis is that a chain
of joins/filtering/aggregation amortizes scheduling and retains intermediates;
it is not that an isolated SUM becomes faster merely by being on a GPU.

### Log analytics and string keys

```sql
SELECT country, browser, COUNT(*) AS visits
FROM events
WHERE url LIKE '%/checkout%'
GROUP BY country, browser;
```

Start with repeated categorical keys and dictionary encoding. Dictionaries from
different batches/tables must share a verified mapping before IDs are compared.
Hash equality alone is insufficient; collisions require full-key verification.
Test both low and high cardinality, duplicate-heavy data and long-tail key skew.
Separate one-time dictionary construction from reuse, and include it in the
ordinary host-input end-to-end result.

For UTF-8 input use offsets, contiguous bytes and validity. Distinguish empty
strings from NULL, sliced offsets from zero-origin buffers, byte length from
character length, and binary equality from language-dependent collation. First
support bounded equality/IN/prefix predicates under a precise contract. General
LIKE, regex, Unicode case conversion, ordering and strings-producing expressions
need their own semantics and output-size budgets. Length skew and divergent
patterns can reduce GPU utilization.

String output generally needs a length pass, prefix offsets and a write pass;
do not allocate one heap object per row in a kernel. Measure character/offset/
validity bytes and returned output size, not just rows. Predicate-only workloads
with small results are a different cost profile from exporting all transformed
strings. Current Cuberel does not implement these string paths.

### More compute per row

Future examples include many derived features or point-in-polygon/distance
analysis. These offer more independent computation per input row, but require
new types/operators, exact semantic contracts and appropriate CPU algorithms.
An indexed spatial CPU query must not be compared solely with a GPU full scan
and then labeled a hardware-only difference. These are longer-term candidates,
not a dependency of the next input-copy optimization.

## CPU-favorable controls

| Control | Why CPU may win | Required comparison |
|---|---|---|
| Small input and cheap filter/SUM | GPU submission/completion may cost more than the useful computation | Size sweep, including tiny and empty inputs; report the crossover only if observed |
| Highly selective indexed lookup | CPU can avoid scanning most data | Use an engine with the actual index; DataFusion's current MemTable fixture is not an indexed baseline |
| Cold storage/network-bound query | Faster kernels do not remove input I/O latency | Include file/network read, decode and final export; report loaded-input measurements separately |
| Large host string result | Variable-length allocation/copy/export can dominate | Match output bytes and include completed Arrow export |
| Complex collation/regex or highly skewed string lengths | Serial dependencies, branching and load imbalance can erase parallel benefit | Match exact semantics with an optimized CPU implementation; unsupported cases stay visible |
| Hash skew, oversized join/group state | Contention, irregular access or memory spill can dominate | Fix key distributions, caps and spill behavior; report rejected/unsupported cases |

CPU-favorable is a hypothesis, not a routing rule. The GPU may still win some
controls, and the CPU may win the proposed GPU opportunities.

## Validation protocol for future work

1. Declare the schema, supported SQL, row/byte sizes, seeds, distributions,
   selectivity, string-length/cardinality/skew and resource caps before sampling.
   Use a bounded subset first; this document does not authorize an automatic
   full expensive matrix.
2. Compare ordinary host-input queries and device-resident reuse separately.
   Both include completed execution and required result export. Never silently
   exclude ingestion/dictionary construction or relabel CPU fallback as GPU work.
3. Compare the candidate with a matched previous Cuberel binary and current
   DataFusion CPU under single- and multi-partition configurations where relevant.
   A win over one configured CPU plan does not establish a win over every CPU plan.
4. Use sequential fresh processes, rotating order, at least five repeats and
   thirty warm samples for the initial bounded study. Preserve first queries,
   every sample and process p50/p95/ranges; do not pool modes or discard outliers.
5. Verify independent values/schema/order/NULL/overflow behavior, actual placement,
   bytes/work counters and resource drain. Archive source/lock/binary identities,
   commands, plans and raw samples. Profile separately and report perturbation.
6. Distinguish measured facts, source-derived mechanisms and hypotheses. Claim a
   performance win only for the observed workload/configuration and complete-query
   boundary. Record CPU wins, unsupported cases, failures and limits alongside it.

The [current M1 runtime baseline](benchmarks/sql-runtime-attribution.md) still
shows CPU winning its simple aggregate fixtures. The subsequent
[owned-input experiment](benchmarks/sql-owned-input.md) reduces input-copy cost
and complete-query latency but still loses to CPU. Dense-U32 NULL expansion is
the next independent performance experiment.
String and relational capability work can proceed under their own contracts;
this list does not expand the current SQL allow-list.
