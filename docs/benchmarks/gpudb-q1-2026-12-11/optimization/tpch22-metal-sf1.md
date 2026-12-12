| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 236.4 | 44.9 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q2 | ok (100 rows) | 20.9 | 46.7 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×8 | 11 | 3526396 / 1820060 | unsupported_type×1 |
| Q3 | ok (10 rows) | 35.9 | 80.0 | CubeExec×3, CubeHashJoinExec×2 | 6 | 11620296 / 7651215 | placement_policy×1, unsupported_type×1 |
| Q4 | ok (5 rows) | 36.7 | 60.2 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7610956 / 7501215 | unsupported_type×1 |
| Q5 | ok (5 rows) | 78.1 | 86.3 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 8719051 / 7661245 | unsupported_type×1 |
| Q6 | ok (1 rows) | 55.1 | 36.6 | CubeAggregateExec×1 | 2 | 6001215 / 6001215 | unsupported_type×1 |
| Q7 | ok (4 rows) | 161.3 | 269.7 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 11314091 / 7661265 | unsupported_type×1 |
| Q8 | ok (2 rows) | 49.2 | 82.9 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×7 | 10 | 8381582 / 7861270 | unsupported_type×1 |
| Q9 | ok (175 rows) | 126.5 | 167.8 | CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 9 | 9259427 / 8511240 | unsupported_type×2 |
| Q10 | ok (20 rows) | 65.7 | 116.0 | CubeExec×2, CubeHashJoinExec×3 | 7 | 9244790 / 7651240 | placement_policy×1, unsupported_type×1 |
| Q11 | ok (1048 rows) | 13.4 | 52.3 | CubeAggregateExec×1, CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×4 | 11 | 3231730 / 1620050 | range_unproven×1, unsupported_type×2 |
| Q12 | ok (2 rows) | 66.4 | 66.8 | CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7532203 / 7501215 | unsupported_type×1 |
| Q13 | ok (42 rows) | 82.3 | 115.0 | CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 7 | 3017841 / 1650000 | unsupported_type×2 |
| Q14 | ok (1 rows) | 14.2 | 47.1 | CubeAggregateExec×1, CubeExec×1, CubeHashJoinExec×1 | 3 | 6153181 / 6201215 | unsupported_type×1 |
| Q15 | ok (1 rows) | 24.9 | 54.8 | CubeGroupAggregateExec×2, CubeHashJoinExec×1 | 9 | 12002431 / 12012430 | range_unproven×2, unsupported_type×2 |
| Q16 | ok (18314 rows) | 19.3 | 36.5 | CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 8 | 1036574 / 1010000 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q17 | ok (1 rows) | 142.2 | 87.3 | CubeAggregateExec×1, CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 5 | 12403017 / 12202430 | unsupported_type×2 |
| Q18 | ok (57 rows) | 771.7 | 406.7 | CubeHashJoinExec×3 | 8 | 7501272 / 13652430 | placement_policy×2, range_unproven×1 |
| Q19 | ok (1 rows) | 66.7 | 104.9 | CubeAggregateExec×1, CubeExec×2, CubeHashJoinExec×1 | 3 | 6329707 / 6201215 | unsupported_type×1 |
| Q20 | ok (186 rows) | 61.0 | 132.6 | CubeExec×2, CubeHashJoinExec×4 | 9 | 7360283 / 7011240 | placement_policy×1, unsupported_type×2 |
| Q21 | ok (100 rows) | 200.2 | 395.8 | CubeExec×4, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 29652727 / 19513670 | unsupported_type×1 |
| Q22 | ok (7 rows) | 17.8 | 28.6 | CubeHashJoinExec×1 | 11 | 1500000 / 1800000 | semantic_mismatch×1, unsupported_operator×1, unsupported_type×4 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 31 | ProjectionExec: fragment output Utf8View without a device filter (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>FilterExec: string column without a snapshot dictionary (Q9 Q13 Q16 Q20 Q22)<br>ProjectionExec: fragment output Int64 without a device filter (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: fragment output Decimal128(38, 4) without a device filter (Q6 Q15 Q19)<br>ProjectionExec: fragment output Float64 without a device filter (Q14 Q17 Q20)<br>ProjectionExec: fragment output Decimal128(15, 2) without a device filter (Q2)<br>… 3 more |
| placement_policy | 5 | AggregateExec: eligible GROUP BY kept on CPU: groups bound above max device groups (Q3 Q10 Q18 Q20) |
| range_unproven | 4 | FilterExec: decimal column values are not proven to fit I64 (Q11 Q15 Q18)<br>AggregateExec: decimal column values are not proven to fit I64 (Q15) |
| unsupported_operator | 2 | AggregateExec: substr(c_phone@0, 1, 2) (Q22)<br>FilterExec: p_size@3 IN (SET) ([49, 14, 23, 45, 19, 3, 36, 9]) (Q16) |
| semantic_mismatch | 1 | AggregateExec: output type/nullability differs (Q22) |
| unsupported_aggregate | 1 | AggregateExec: no DISTINCT/FILTER/ORDER BY/limit/modifiers (Q16) |
