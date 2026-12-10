# Segmented join screening

Parent e9c639c vs candidate b1f9cb4. SF1, Q18 affected large build and Q12 narrower control; Metal, profiling Off, immutable binaries; A/B/B/A/A/B, three fresh processes per variant, first + 10 warm per query: 132 validated samples. Every result matched an independent untimed CPU oracle; each sample used device joins. The timed region includes SQL planning/collect; no matched CPU performance comparison was made. No universal speedup claim.

| Query | Variant | first median ms (3) | warm median ms (30) | warm p95 ms (nearest rank) |
|---|---|---:|---:|---:|
| Q18 | parent | 788.425 | 396.635 | 493.407 |
| Q18 | candidate | 713.822 | 390.163 | 425.255 |
| Q12 | parent | 553.112 | 84.658 | 89.963 |
| Q12 | candidate | 534.001 | 88.269 | 96.154 |

Q12 regressed in the pooled warm samples; per-process drift is visible in the CSVs. Q18 improvement is small relative to sample variation. First-run medians improved in this screen. Preserve all samples and avoid attributing other engine activity or compilation variance solely to this change.

The aborted 0c65f62 attempt is preserved separately: parent1 completed22 samples, candidate1 failed before any timed sample with required561100788 >536870912 host bytes. The budget was unchanged for the repair. b1f9cb4 changes batch-wide reservation tokens to per-allocation tokens, allowing unrelated retained columns to release their reservations. metadata.json records hashes, commands, execution order and load.
