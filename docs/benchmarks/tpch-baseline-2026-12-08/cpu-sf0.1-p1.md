generated SF 0.1 in 7026 ms: nation=25 region=5 part=20000 supplier=1000 partsupp=80000 customer=15000 orders=150000 lineitem=600572
| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 178.9 | 233.3 | — | 6 | 0 / 600572 | semantic_mismatch×2, unsupported_aggregate×1, unsupported_type×1 |
| Q2 | ok (44 rows) | 56.9 | 76.3 | — | 23 | 0 / 182060 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 66.3 | 63.5 | — | 11 | 0 / 765572 | semantic_mismatch×3, unsupported_aggregate×1, unsupported_type×1 |
| Q4 | ok (5 rows) | 90.0 | 6.0 | — | 8 | 0 / 750572 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q5 | ok (5 rows) | 73.6 | 33.1 | — | 16 | 0 / 766602 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q6 | ok (1 rows) | 11.0 | 46.7 | — | 4 | 0 / 600572 | semantic_mismatch×2, unsupported_type×1 |
| Q7 | ok (4 rows) | 102.7 | 112.1 | — | 18 | 0 / 766622 | semantic_mismatch×3, unsupported_aggregate×1, unsupported_type×2 |
| Q8 | ok (2 rows) | 58.1 | 8.3 | — | 22 | 0 / 786627 | semantic_mismatch×3, unknown_aggregate_bound×1, unsupported_operator×2 |
| Q9 | ok (175 rows) | 117.0 | 32.2 | — | 16 | 0 / 851597 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q10 | ok (20 rows) | 33.9 | 105.0 | — | 12 | 0 / 765597 | semantic_mismatch×2, unsupported_aggregate×1, unsupported_type×1 |
| Q11 | ok (2541 rows) | 3.7 | 64.6 | — | 19 | 0 / 162050 | semantic_mismatch×3, unknown_aggregate_bound×2, unsupported_cast×1, unsupported_type×1 |
| Q12 | ok (2 rows) | 17.9 | 69.3 | — | 7 | 0 / 750572 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_type×1 |
| Q13 | ok (37 rows) | 12.4 | 22.0 | — | 9 | 0 / 165000 | unknown_aggregate_bound×2, unsupported_operator×1, unsupported_type×2 |
| Q14 | ok (1 rows) | 4.6 | 3.0 | — | 7 | 0 / 620572 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1 |
| Q15 | ok (1 rows) | 4.7 | 10.4 | — | 14 | 0 / 1202144 | semantic_mismatch×5, unknown_aggregate_bound×1, unsupported_type×2 |
| Q16 | ok (2762 rows) | 35.1 | 18.0 | — | 11 | 0 / 101000 | semantic_mismatch×1, unsupported_aggregate×2, unsupported_operator×1, unsupported_type×1 |
| Q17 | ok (1 rows) | 104.2 | 129.4 | — | 10 | 0 / 1221144 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_cast×1, unsupported_operator×1, unsupported_type×1 |
| Q18 | ok (5 rows) | 163.4 | 142.4 | — | 11 | 0 / 1366144 | semantic_mismatch×1, unsupported_aggregate×1, unsupported_type×1 |
| Q19 | ok (1 rows) | 98.9 | 9.3 | — | 7 | 0 / 620572 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q20 | ok (9 rows) | 110.4 | 11.2 | — | 15 | 0 / 701597 | semantic_mismatch×3, unsupported_aggregate×1, unsupported_operator×1 |
| Q21 | ok (47 rows) | 100.1 | 62.2 | — | 18 | 0 / 1952741 | semantic_mismatch×4, unknown_aggregate_bound×1, unsupported_type×1 |
| Q22 | ok (7 rows) | 5.4 | 3.2 | — | 12 | 0 / 180000 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×2, unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| semantic_mismatch | 46 | FilterExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q10 Q11 Q12 Q14 Q15 Q16 Q17 Q18 Q19 Q20 Q21 Q22)<br>AggregateExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q6 Q15 Q22)<br>ProjectionExec: floating arithmetic profile is not verified (Q1 Q14 Q20) |
| unsupported_type | 23 | ProjectionExec: input Utf8View (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>ProjectionExec: input Int64 (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: input Decimal128(38, 4) (Q6 Q15 Q19)<br>AggregateExec: GROUP BY key must be Int32 (Q17 Q18)<br>ProjectionExec: input Decimal128(15, 2) (Q2) |
| unknown_aggregate_bound | 15 | AggregateExec: HashJoinExec (Q2 Q4 Q5 Q8 Q11 Q12 Q13 Q14 Q17 Q19 Q21 Q22)<br>AggregateExec: AggregateExec (Q13 Q15) |
| unsupported_operator | 11 | ProjectionExec: / (Q8 Q14 Q17)<br>FilterExec: o_comment@2 NOT LIKE %special%requests% (Q13)<br>FilterExec: p_name@1 LIKE %green% (Q9)<br>FilterExec: p_name@1 LIKE forest% (Q20)<br>FilterExec: p_type@2 LIKE %BRASS (Q2)<br>FilterExec: s_comment@1 LIKE %Customer%Complaints% (Q16)<br>… 3 more |
| unsupported_aggregate | 9 | AggregateExec: GROUP BY needs exactly one plain key (Q1 Q3 Q7 Q9 Q10 Q16 Q18 Q20) |
| unsupported_cast | 2 | ProjectionExec: only metadata-free identity casts (Q11 Q17) |
