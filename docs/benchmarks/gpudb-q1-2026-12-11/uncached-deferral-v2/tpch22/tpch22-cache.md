| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 240.2 | 9.5 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 240.1 | 8.9 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q2 | ok (100 rows) | 22.3 | 43.6 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×8 | 12 | 3326396 / 1820060 | dictionary_ranges×1, unsupported_type×1 |
| Q2 | ok (100 rows) | 23.1 | 45.1 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×8 | 12 | 3326396 / 1820060 | dictionary_ranges×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 36.9 | 76.6 | CubeExec×3, CubeHashJoinExec×2 | 6 | 11620296 / 7651215 | placement_policy×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 37.0 | 74.4 | CubeExec×3, CubeHashJoinExec×2 | 6 | 11620296 / 7651215 | placement_policy×1, unsupported_type×1 |
| Q4 | ok (5 rows) | 43.6 | 69.3 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7610956 / 7501215 | unsupported_type×1 |
| Q4 | ok (5 rows) | 37.0 | 66.5 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7610956 / 7501215 | unsupported_type×1 |
| Q5 | ok (5 rows) | 76.6 | 56.8 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 8719051 / 7661245 | unsupported_type×1 |
| Q5 | ok (5 rows) | 77.6 | 56.1 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 8719051 / 7661245 | unsupported_type×1 |
| Q6 | ok (1 rows) | 55.9 | 66.5 | CubeAggregateExec×1 | 2 | 6001215 / 6001215 | unsupported_type×1 |
| Q6 | ok (1 rows) | 54.8 | 69.4 | CubeAggregateExec×1 | 2 | 6001215 / 6001215 | unsupported_type×1 |
| Q7 | ok (4 rows) | 190.4 | 154.0 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 11314091 / 7661265 | unsupported_type×1 |
| Q7 | ok (4 rows) | 190.0 | 153.9 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 11314091 / 7661265 | unsupported_type×1 |
| Q8 | ok (2 rows) | 49.7 | 36.9 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×7 | 10 | 8381582 / 7861270 | unsupported_type×1 |
| Q8 | ok (2 rows) | 50.3 | 36.2 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×7 | 10 | 8381582 / 7861270 | unsupported_type×1 |
| Q9 | ok (175 rows) | 118.6 | 106.3 | CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 9 | 9259427 / 8511240 | unsupported_type×2 |
| Q9 | ok (175 rows) | 130.3 | 105.1 | CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 9 | 9259427 / 8511240 | unsupported_type×2 |
| Q10 | ok (20 rows) | 70.1 | 96.9 | CubeExec×2, CubeHashJoinExec×3 | 7 | 9244790 / 7651240 | placement_policy×1, unsupported_type×1 |
| Q10 | ok (20 rows) | 70.6 | 92.1 | CubeExec×2, CubeHashJoinExec×3 | 7 | 9244790 / 7651240 | placement_policy×1, unsupported_type×1 |
| Q11 | ok (1048 rows) | 12.4 | 31.9 | CubeAggregateExec×1, CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×4 | 11 | 3231730 / 1620050 | range_unproven×1, unsupported_type×2 |
| Q11 | ok (1048 rows) | 12.3 | 33.6 | CubeAggregateExec×1, CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×4 | 11 | 3231730 / 1620050 | range_unproven×1, unsupported_type×2 |
| Q12 | ok (2 rows) | 67.0 | 58.7 | CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7532203 / 7501215 | unsupported_type×1 |
| Q12 | ok (2 rows) | 66.8 | 59.8 | CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7532203 / 7501215 | unsupported_type×1 |
| Q13 | ok (42 rows) | 85.0 | 92.6 | CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 7 | 3017841 / 1650000 | unsupported_type×2 |
| Q13 | ok (42 rows) | 83.5 | 92.0 | CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 7 | 3017841 / 1650000 | unsupported_type×2 |
| Q14 | ok (1 rows) | 11.8 | 41.7 | CubeAggregateExec×1, CubeExec×1, CubeHashJoinExec×1 | 3 | 6153181 / 6201215 | unsupported_type×1 |
| Q14 | ok (1 rows) | 15.3 | 39.3 | CubeAggregateExec×1, CubeExec×1, CubeHashJoinExec×1 | 3 | 6153181 / 6201215 | unsupported_type×1 |
| Q15 | ok (1 rows) | 24.3 | 10.8 | CubeGroupAggregateExec×2, CubeHashJoinExec×1 | 9 | 12002431 / 12012430 | range_unproven×2, unsupported_type×2 |
| Q15 | ok (1 rows) | 23.8 | 10.7 | CubeGroupAggregateExec×2, CubeHashJoinExec×1 | 9 | 12002431 / 12012430 | range_unproven×2, unsupported_type×2 |
| Q16 | ok (18314 rows) | 21.9 | 28.9 | CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 8 | 1036574 / 1010000 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q16 | ok (18314 rows) | 22.0 | 29.7 | CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 8 | 1036574 / 1010000 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q17 | ok (1 rows) | 145.7 | 52.3 | CubeAggregateExec×1, CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 5 | 12403017 / 12202430 | unsupported_type×2 |
| Q17 | ok (1 rows) | 146.8 | 52.3 | CubeAggregateExec×1, CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 5 | 12403017 / 12202430 | unsupported_type×2 |
| Q18 | ok (57 rows) | 746.1 | 223.9 | CubeHashJoinExec×3 | 8 | 7501272 / 13652430 | placement_policy×2, range_unproven×1 |
| Q18 | ok (57 rows) | 723.9 | 211.7 | CubeHashJoinExec×3 | 8 | 7501272 / 13652430 | placement_policy×2, range_unproven×1 |
| Q19 | ok (1 rows) | 65.4 | 75.1 | CubeAggregateExec×1, CubeExec×2, CubeHashJoinExec×1 | 3 | 6329707 / 6201215 | unsupported_type×1 |
| Q19 | ok (1 rows) | 65.4 | 91.8 | CubeAggregateExec×1, CubeExec×2, CubeHashJoinExec×1 | 3 | 6329707 / 6201215 | unsupported_type×1 |
| Q20 | ok (186 rows) | 59.0 | 116.8 | CubeExec×2, CubeHashJoinExec×4 | 9 | 7360283 / 7011240 | placement_policy×1, unsupported_type×2 |
| Q20 | ok (186 rows) | 63.1 | 123.7 | CubeExec×2, CubeHashJoinExec×4 | 9 | 7360283 / 7011240 | placement_policy×1, unsupported_type×2 |
| Q21 | ok (100 rows) | 198.2 | 160.3 | CubeExec×4, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 29652727 / 19513670 | unsupported_type×1 |
| Q21 | ok (100 rows) | 190.7 | 161.7 | CubeExec×4, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 29652727 / 19513670 | unsupported_type×1 |
| Q22 | ok (7 rows) | 18.3 | 23.6 | CubeHashJoinExec×1 | 11 | 1500000 / 1800000 | semantic_mismatch×1, unsupported_operator×1, unsupported_type×4 |
| Q22 | ok (7 rows) | 16.7 | 24.4 | CubeHashJoinExec×1 | 11 | 1500000 / 1800000 | semantic_mismatch×1, unsupported_operator×1, unsupported_type×4 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 62 | ProjectionExec: fragment output Utf8View without a device filter (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>FilterExec: string column without a snapshot dictionary (Q9 Q13 Q16 Q20 Q22)<br>ProjectionExec: fragment output Int64 without a device filter (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: fragment output Decimal128(38, 4) without a device filter (Q6 Q15 Q19)<br>ProjectionExec: fragment output Float64 without a device filter (Q14 Q17 Q20)<br>ProjectionExec: fragment output Decimal128(15, 2) without a device filter (Q2)<br>… 3 more |
| placement_policy | 10 | AggregateExec: eligible GROUP BY kept on CPU: groups bound above max device groups (Q3 Q10 Q18 Q20) |
| range_unproven | 8 | FilterExec: decimal column values are not proven to fit I64 (Q11 Q15 Q18)<br>AggregateExec: decimal column values are not proven to fit I64 (Q15) |
| unsupported_operator | 4 | AggregateExec: substr(c_phone@0, 1, 2) (Q22)<br>FilterExec: p_size@3 IN (SET) ([49, 14, 23, 45, 19, 3, 36, 9]) (Q16) |
| dictionary_ranges | 2 | FilterExec: string predicate matches 30 code ranges (Q2) |
| semantic_mismatch | 2 | AggregateExec: output type/nullability differs (Q22) |
| unsupported_aggregate | 2 | AggregateExec: no DISTINCT/FILTER/ORDER BY/limit/modifiers (Q16) |
