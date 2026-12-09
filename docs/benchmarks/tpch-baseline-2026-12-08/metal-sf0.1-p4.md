generated SF 0.1 in 7107 ms: nation=25 region=5 part=20000 supplier=1000 partsupp=80000 customer=15000 orders=150000 lineitem=600572
| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 24.3 | 43.7 | — | 9 | 0 / 600572 | semantic_mismatch×2, unsupported_aggregate×2, unsupported_type×1 |
| Q2 | ok (44 rows) | 82.0 | 75.8 | — | 30 | 0 / 182060 | partition_contract×1, semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 14.4 | 60.1 | — | 16 | 0 / 765572 | semantic_mismatch×3, unsupported_aggregate×2, unsupported_type×1 |
| Q4 | ok (5 rows) | 33.3 | 39.2 | — | 13 | 0 / 750572 | partition_contract×1, semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q5 | ok (5 rows) | 52.5 | 20.4 | — | 22 | 0 / 766602 | partition_contract×1, semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q6 | ok (1 rows) | 6.0 | 6.8 | — | 6 | 0 / 600572 | partition_contract×1, semantic_mismatch×2, unsupported_type×1 |
| Q7 | ok (4 rows) | 50.4 | 63.7 | — | 26 | 0 / 766622 | semantic_mismatch×3, unsupported_aggregate×2, unsupported_type×2 |
| Q8 | ok (2 rows) | 28.2 | 46.2 | — | 31 | 0 / 786627 | partition_contract×1, semantic_mismatch×3, unknown_aggregate_bound×1, unsupported_operator×2 |
| Q9 | ok (175 rows) | 40.7 | 23.2 | — | 23 | 0 / 851597 | unsupported_aggregate×2, unsupported_operator×1, unsupported_type×2 |
| Q10 | ok (20 rows) | 64.7 | 45.1 | — | 18 | 0 / 765597 | semantic_mismatch×2, unsupported_aggregate×2, unsupported_type×1 |
| Q11 | ok (2541 rows) | 39.1 | 10.7 | — | 26 | 0 / 162050 | partition_contract×2, semantic_mismatch×3, unknown_aggregate_bound×2, unsupported_cast×1, unsupported_type×1 |
| Q12 | ok (2 rows) | 22.0 | 94.0 | — | 12 | 0 / 750572 | partition_contract×1, semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_type×1 |
| Q13 | ok (37 rows) | 23.0 | 32.4 | — | 15 | 0 / 165000 | partition_contract×2, unknown_aggregate_bound×2, unsupported_operator×1, unsupported_type×2 |
| Q14 | ok (1 rows) | 18.4 | 23.1 | — | 10 | 0 / 620572 | partition_contract×1, semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1 |
| Q15 | ok (1 rows) | 23.4 | 28.8 | — | 22 | 0 / 1202144 | partition_contract×3, semantic_mismatch×5, unknown_aggregate_bound×1, unsupported_type×2 |
| Q16 | ok (2762 rows) | 46.8 | 40.1 | — | 18 | 0 / 101000 | semantic_mismatch×1, unsupported_aggregate×4, unsupported_operator×1, unsupported_type×1 |
| Q17 | ok (1 rows) | 24.2 | 24.9 | — | 16 | 0 / 1221144 | partition_contract×2, semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_cast×1, unsupported_operator×1, unsupported_type×1 |
| Q18 | ok (5 rows) | 33.2 | 38.9 | — | 19 | 0 / 1366144 | partition_contract×1, semantic_mismatch×1, unsupported_aggregate×2, unsupported_type×1 |
| Q19 | ok (1 rows) | 33.6 | 15.5 | — | 10 | 0 / 620572 | partition_contract×1, semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q20 | ok (9 rows) | 25.0 | 27.1 | — | 21 | 0 / 701597 | semantic_mismatch×3, unsupported_aggregate×2, unsupported_operator×1 |
| Q21 | ok (47 rows) | 48.8 | 34.9 | — | 25 | 0 / 1952741 | partition_contract×1, semantic_mismatch×4, unknown_aggregate_bound×1, unsupported_type×1 |
| Q22 | ok (7 rows) | 8.1 | 9.5 | — | 18 | 0 / 180000 | partition_contract×2, semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×2, unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| semantic_mismatch | 46 | FilterExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q10 Q11 Q12 Q14 Q15 Q16 Q17 Q18 Q19 Q20 Q21 Q22)<br>AggregateExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q6 Q15 Q22)<br>ProjectionExec: floating arithmetic profile is not verified (Q1 Q14 Q20) |
| unsupported_type | 23 | ProjectionExec: input Utf8View (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>ProjectionExec: input Int64 (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: input Decimal128(38, 4) (Q6 Q15 Q19)<br>AggregateExec: GROUP BY key must be Int32 (Q17 Q18)<br>ProjectionExec: input Decimal128(15, 2) (Q2) |
| partition_contract | 21 | AggregateExec: requires Single or complete Final/Partial region (Q2 Q4 Q5 Q6 Q8 Q11 Q12 Q13 Q14 Q15 Q17 Q18 Q19 Q21 Q22) |
| unsupported_aggregate | 18 | AggregateExec: GROUP BY needs exactly one plain key (Q1 Q3 Q7 Q9 Q10 Q16 Q18 Q20) |
| unknown_aggregate_bound | 15 | AggregateExec: HashJoinExec (Q2 Q4 Q5 Q8 Q11 Q12 Q13 Q14 Q17 Q19 Q21 Q22)<br>AggregateExec: AggregateExec (Q13 Q15) |
| unsupported_operator | 11 | ProjectionExec: / (Q8 Q14 Q17)<br>FilterExec: o_comment@2 NOT LIKE %special%requests% (Q13)<br>FilterExec: p_name@1 LIKE %green% (Q9)<br>FilterExec: p_name@1 LIKE forest% (Q20)<br>FilterExec: p_type@2 LIKE %BRASS (Q2)<br>FilterExec: s_comment@1 LIKE %Customer%Complaints% (Q16)<br>… 3 more |
| unsupported_cast | 2 | ProjectionExec: only metadata-free identity casts (Q11 Q17) |
