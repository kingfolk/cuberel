generated SF 0.1 in 1211 ms: nation=25 region=5 part=20000 supplier=1000 partsupp=80000 customer=15000 orders=150000 lineitem=600572
| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 26.2 | 26.1 | — | 6 | 0 / 600572 | semantic_mismatch×2, unsupported_type×2 |
| Q2 | ok (44 rows) | 6.2 | 6.3 | — | 23 | 0 / 182060 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 5.6 | 5.6 | — | 11 | 0 / 765572 | semantic_mismatch×3, unknown_aggregate_bound×1, unsupported_type×1 |
| Q4 | ok (5 rows) | 5.4 | 4.8 | — | 8 | 0 / 750572 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q5 | ok (5 rows) | 7.9 | 7.7 | — | 16 | 0 / 766602 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q6 | ok (1 rows) | 6.5 | 6.5 | — | 4 | 0 / 600572 | semantic_mismatch×2, unsupported_type×1 |
| Q7 | ok (4 rows) | 14.6 | 14.7 | — | 18 | 0 / 766622 | semantic_mismatch×3, unknown_aggregate_bound×1, unsupported_type×2 |
| Q8 | ok (2 rows) | 8.3 | 8.3 | — | 22 | 0 / 786627 | semantic_mismatch×3, unknown_aggregate_bound×1, unsupported_operator×2 |
| Q9 | ok (175 rows) | 10.9 | 10.9 | — | 16 | 0 / 851597 | unknown_aggregate_bound×1, unsupported_operator×1, unsupported_type×2 |
| Q10 | ok (20 rows) | 8.8 | 8.8 | — | 12 | 0 / 765597 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q11 | ok (2541 rows) | 3.5 | 4.1 | — | 19 | 0 / 162050 | semantic_mismatch×3, unknown_aggregate_bound×2, unsupported_cast×1, unsupported_type×1 |
| Q12 | ok (2 rows) | 9.2 | 9.1 | — | 7 | 0 / 750572 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_type×1 |
| Q13 | ok (37 rows) | 11.1 | 11.0 | — | 9 | 0 / 165000 | unknown_aggregate_bound×2, unsupported_operator×1, unsupported_type×2 |
| Q14 | ok (1 rows) | 2.9 | 2.9 | — | 7 | 0 / 620572 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×1 |
| Q15 | ok (1 rows) | 4.7 | 5.4 | — | 14 | 0 / 1202144 | semantic_mismatch×5, unknown_aggregate_bound×1, unsupported_type×2 |
| Q16 | ok (2762 rows) | 4.3 | 4.3 | — | 11 | 0 / 101000 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_aggregate×1, unsupported_operator×1, unsupported_type×1 |
| Q17 | ok (1 rows) | 10.0 | 10.1 | — | 10 | 0 / 1221144 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_cast×1, unsupported_operator×1, unsupported_type×1 |
| Q18 | ok (5 rows) | 26.3 | 29.9 | — | 11 | 0 / 1366144 | semantic_mismatch×1, unknown_aggregate_bound×1, unsupported_type×1 |
| Q19 | ok (1 rows) | 8.8 | 8.7 | — | 7 | 0 / 620572 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_type×1 |
| Q20 | ok (9 rows) | 7.9 | 8.1 | — | 15 | 0 / 701597 | semantic_mismatch×4, unsupported_operator×1 |
| Q21 | ok (47 rows) | 19.6 | 19.1 | — | 18 | 0 / 1952741 | semantic_mismatch×4, unknown_aggregate_bound×1, unsupported_type×1 |
| Q22 | ok (7 rows) | 3.1 | 3.7 | — | 12 | 0 / 180000 | semantic_mismatch×2, unknown_aggregate_bound×1, unsupported_operator×2, unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| semantic_mismatch | 47 | FilterExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q10 Q11 Q12 Q14 Q15 Q16 Q17 Q18 Q19 Q20 Q21 Q22)<br>AggregateExec: float total-order/NaN and boolean comparisons are not IEEE I32 comparisons (Q6 Q15 Q20 Q22)<br>ProjectionExec: floating arithmetic profile is not verified (Q1 Q14 Q20) |
| unsupported_type | 24 | ProjectionExec: input Utf8View (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>ProjectionExec: input Int64 (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: input Decimal128(38, 4) (Q6 Q15 Q19)<br>AggregateExec: GROUP BY key must be Int32 or a string column (Q17 Q18)<br>AggregateExec: string GROUP BY key without a snapshot dictionary (Q1)<br>ProjectionExec: input Decimal128(15, 2) (Q2) |
| unknown_aggregate_bound | 21 | AggregateExec: HashJoinExec (Q2 Q3 Q4 Q5 Q7 Q8 Q9 Q10 Q11 Q12 Q13 Q14 Q17 Q18 Q19 Q21 Q22)<br>AggregateExec: AggregateExec (Q13 Q15 Q16) |
| unsupported_operator | 11 | ProjectionExec: / (Q8 Q14 Q17)<br>FilterExec: o_comment@2 NOT LIKE %special%requests% (Q13)<br>FilterExec: p_name@1 LIKE %green% (Q9)<br>FilterExec: p_name@1 LIKE forest% (Q20)<br>FilterExec: p_type@2 LIKE %BRASS (Q2)<br>FilterExec: s_comment@1 LIKE %Customer%Complaints% (Q16)<br>… 3 more |
| unsupported_cast | 2 | ProjectionExec: only metadata-free identity casts (Q11 Q17) |
| unsupported_aggregate | 1 | AggregateExec: no DISTINCT/FILTER/ORDER BY/limit/modifiers (Q16) |
