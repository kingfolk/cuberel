generated SF 1 in 15242 ms: nation=25 region=5 part=200000 supplier=10000 partsupp=800000 customer=150000 orders=1500000 lineitem=6001215
| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 1693.7 | 1599.3 | — | 6 | 0 / 6001215 | semantic_mismatch×2, unsupported_aggregate×1, unsupported_type×1 |
| Q2 | ok (100 rows) | 109.4 | 216.0 | — | 23 | 0 / 1820060 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 184.3 | 268.2 | — | 11 | 0 / 7651215 | semantic_mismatch×3, unsupported_aggregate×1, unsupported_type×1 |
| Q4 | ok (5 rows) | 283.0 | 404.7 | — | 8 | 0 / 7501215 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q5 | ok (5 rows) | 594.9 | 499.6 | — | 16 | 0 / 7661245 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q6 | ok (1 rows) | 375.5 | 390.7 | — | 4 | 0 / 6001215 | semantic_mismatch×2, unsupported_type×1 |
| Q7 | ok (4 rows) | 1054.0 | 976.6 | — | 18 | 0 / 7661265 | semantic_mismatch×3, unsupported_aggregate×1, unsupported_type×2 |
| Q8 | ok (2 rows) | 263.3 | 322.4 | — | 22 | 0 / 7861270 | semantic_mismatch×3, unknown_aggregate_bound×1, unsupported_operator×2 |
| Q9 | ok (175 rows) | 885.0 | 844.8 | — | 16 | 0 / 8511240 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q10 | ok (20 rows) | 532.9 | 435.9 | — | 12 | 0 / 7651240 | semantic_mismatch×2, unsupported_aggregate×1, unsupported_type×1 |
| Q11 | ok (1048 rows) | 150.6 | 85.0 | — | 19 | 0 / 1620050 | semantic_mismatch×3, unknown_aggregate_bound×2, unsupported_cast×1, unsupported_type×1 |
| Q12 | ok (2 rows) | 446.9 | 359.9 | — | 7 | 0 / 7501215 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_type×1 |
| Q13 | ok (42 rows) | 519.7 | 607.4 | — | 9 | 0 / 1650000 | unknown_aggregate_bound×2, unsupported_operator×1, unsupported_type×2 |
| Q14 | ok (1 rows) | 144.4 | 108.8 | — | 7 | 0 / 6201215 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1 |
| Q15 | ok (1 rows) | 178.5 | 135.7 | — | 14 | 0 / 12012430 | semantic_mismatch×5, unknown_aggregate_bound×1, unsupported_type×2 |
| Q16 | ok (18314 rows) | 326.2 | 144.3 | — | 11 | 0 / 1010000 | semantic_mismatch×1, unsupported_aggregate×2, unsupported_operator×1, unsupported_type×1 |
| Q17 | ok (1 rows) | 1017.7 | 1059.7 | — | 10 | 0 / 12202430 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_cast×1, unsupported_operator×1, unsupported_type×1 |
| Q18 | ok (57 rows) | 4428.8 | 4856.5 | — | 11 | 0 / 13652430 | semantic_mismatch×1, unsupported_aggregate×1, unsupported_type×1 |
| Q19 | ok (1 rows) | 357.7 | 410.7 | — | 7 | 0 / 6201215 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q20 | ok (186 rows) | 478.3 | 421.2 | — | 15 | 0 / 7011240 | semantic_mismatch×3, unsupported_aggregate×1, unsupported_operator×1 |
| Q21 | ok (100 rows) | 1225.0 | 1287.3 | — | 18 | 0 / 19513670 | semantic_mismatch×4, unknown_aggregate_bound×1, unsupported_type×1 |
| Q22 | ok (7 rows) | 105.2 | 30.8 | — | 12 | 0 / 1800000 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×2, unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| semantic_mismatch | 46 | FilterExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q10 Q11 Q12 Q14 Q15 Q16 Q17 Q18 Q19 Q20 Q21 Q22)<br>AggregateExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q6 Q15 Q22)<br>ProjectionExec: floating arithmetic profile is not verified (Q1 Q14 Q20) |
| unsupported_type | 23 | ProjectionExec: input Utf8View (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>ProjectionExec: input Int64 (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: input Decimal128(38, 4) (Q6 Q15 Q19)<br>AggregateExec: GROUP BY key must be Int32 (Q17 Q18)<br>ProjectionExec: input Decimal128(15, 2) (Q2) |
| unknown_aggregate_bound | 15 | AggregateExec: HashJoinExec (Q2 Q4 Q5 Q8 Q11 Q12 Q13 Q14 Q17 Q19 Q21 Q22)<br>AggregateExec: AggregateExec (Q13 Q15) |
| unsupported_operator | 11 | ProjectionExec: / (Q8 Q14 Q17)<br>FilterExec: o_comment@2 NOT LIKE %special%requests% (Q13)<br>FilterExec: p_name@1 LIKE %green% (Q9)<br>FilterExec: p_name@1 LIKE forest% (Q20)<br>FilterExec: p_type@2 LIKE %BRASS (Q2)<br>FilterExec: s_comment@1 LIKE %Customer%Complaints% (Q16)<br>… 3 more |
| unsupported_aggregate | 9 | AggregateExec: GROUP BY needs exactly one plain key (Q1 Q3 Q7 Q9 Q10 Q16 Q18 Q20) |
| unsupported_cast | 2 | ProjectionExec: only metadata-free identity casts (Q11 Q17) |
