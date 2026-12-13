| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 240.1 | 28.5 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 239.4 | 28.2 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q2 | ok (100 rows) | 22.2 | 43.2 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×8 | 12 | 3326396 / 1820060 | dictionary_ranges×1, unsupported_type×1 |
| Q2 | ok (100 rows) | 22.8 | 41.3 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×8 | 12 | 3326396 / 1820060 | dictionary_ranges×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 36.8 | 78.7 | CubeExec×3, CubeHashJoinExec×2 | 6 | 11620296 / 7651215 | placement_policy×1, unsupported_type×1 |
| Q3 | ok (10 rows) | 36.8 | 72.7 | CubeExec×3, CubeHashJoinExec×2 | 6 | 11620296 / 7651215 | placement_policy×1, unsupported_type×1 |
| Q4 | ok (5 rows) | 41.3 | 62.3 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7610956 / 7501215 | unsupported_type×1 |
| Q4 | ok (5 rows) | 38.7 | 53.0 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7610956 / 7501215 | unsupported_type×1 |
| Q5 | ok (5 rows) | 76.6 | 48.9 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 8719051 / 7661245 | unsupported_type×1 |
| Q5 | ok (5 rows) | 76.7 | 51.4 | CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 8719051 / 7661245 | unsupported_type×1 |
| Q6 | ok (1 rows) | 55.6 | 38.1 | CubeAggregateExec×1 | 2 | 6001215 / 6001215 | unsupported_type×1 |
| Q6 | ok (1 rows) | 59.4 | 36.6 | CubeAggregateExec×1 | 2 | 6001215 / 6001215 | unsupported_type×1 |
| Q7 | ok (4 rows) | 163.3 | 139.6 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 11314091 / 7661265 | unsupported_type×1 |
| Q7 | ok (4 rows) | 151.6 | 144.3 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 11314091 / 7661265 | unsupported_type×1 |
| Q8 | ok (2 rows) | 49.9 | 38.2 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×7 | 10 | 8381582 / 7861270 | unsupported_type×1 |
| Q8 | ok (2 rows) | 50.2 | 38.5 | CubeExec×3, CubeGroupAggregateExec×1, CubeHashJoinExec×7 | 10 | 8381582 / 7861270 | unsupported_type×1 |
| Q9 | ok (175 rows) | 128.0 | 106.0 | CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 9 | 9259427 / 8511240 | unsupported_type×2 |
| Q9 | ok (175 rows) | 123.7 | 100.0 | CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 9 | 9259427 / 8511240 | unsupported_type×2 |
| Q10 | ok (20 rows) | 69.7 | 87.4 | CubeExec×2, CubeHashJoinExec×3 | 7 | 9244790 / 7651240 | placement_policy×1, unsupported_type×1 |
| Q10 | ok (20 rows) | 66.6 | 85.7 | CubeExec×2, CubeHashJoinExec×3 | 7 | 9244790 / 7651240 | placement_policy×1, unsupported_type×1 |
| Q11 | ok (1048 rows) | 12.2 | 30.5 | CubeAggregateExec×1, CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×4 | 11 | 3231730 / 1620050 | range_unproven×1, unsupported_type×2 |
| Q11 | ok (1048 rows) | 13.7 | 29.0 | CubeAggregateExec×1, CubeExec×2, CubeGroupAggregateExec×1, CubeHashJoinExec×4 | 11 | 3231730 / 1620050 | range_unproven×1, unsupported_type×2 |
| Q12 | ok (2 rows) | 66.9 | 51.7 | CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7532203 / 7501215 | unsupported_type×1 |
| Q12 | ok (2 rows) | 67.3 | 52.7 | CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 4 | 7532203 / 7501215 | unsupported_type×1 |
| Q13 | ok (42 rows) | 83.8 | 86.9 | CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 7 | 3017841 / 1650000 | unsupported_type×2 |
| Q13 | ok (42 rows) | 85.1 | 90.1 | CubeGroupAggregateExec×1, CubeHashJoinExec×1 | 7 | 3017841 / 1650000 | unsupported_type×2 |
| Q14 | ok (1 rows) | 12.6 | 39.9 | CubeAggregateExec×1, CubeExec×1, CubeHashJoinExec×1 | 3 | 6153181 / 6201215 | unsupported_type×1 |
| Q14 | ok (1 rows) | 12.4 | 40.8 | CubeAggregateExec×1, CubeExec×1, CubeHashJoinExec×1 | 3 | 6153181 / 6201215 | unsupported_type×1 |
| Q15 | ok (1 rows) | 25.0 | 36.2 | CubeGroupAggregateExec×2, CubeHashJoinExec×1 | 9 | 12002431 / 12012430 | range_unproven×2, unsupported_type×2 |
| Q15 | ok (1 rows) | 25.0 | 33.2 | CubeGroupAggregateExec×2, CubeHashJoinExec×1 | 9 | 12002431 / 12012430 | range_unproven×2, unsupported_type×2 |
| Q16 | ok (18314 rows) | 19.8 | 27.7 | CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 8 | 1036574 / 1010000 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q16 | ok (18314 rows) | 20.8 | 26.9 | CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 8 | 1036574 / 1010000 | unsupported_aggregate×1, unsupported_operator×1, unsupported_type×2 |
| Q17 | ok (1 rows) | 144.4 | 52.2 | CubeAggregateExec×1, CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 5 | 12403017 / 12202430 | unsupported_type×2 |
| Q17 | ok (1 rows) | 145.8 | 51.4 | CubeAggregateExec×1, CubeExec×1, CubeGroupAggregateExec×1, CubeHashJoinExec×2 | 5 | 12403017 / 12202430 | unsupported_type×2 |
| Q18 | ok (57 rows) | 724.3 | 217.0 | CubeHashJoinExec×3 | 8 | 7501272 / 13652430 | placement_policy×2, range_unproven×1 |
| Q18 | ok (57 rows) | 788.3 | 203.2 | CubeHashJoinExec×3 | 8 | 7501272 / 13652430 | placement_policy×2, range_unproven×1 |
| Q19 | ok (1 rows) | 66.3 | 82.0 | CubeAggregateExec×1, CubeExec×2, CubeHashJoinExec×1 | 3 | 6329707 / 6201215 | unsupported_type×1 |
| Q19 | ok (1 rows) | 67.8 | 84.5 | CubeAggregateExec×1, CubeExec×2, CubeHashJoinExec×1 | 3 | 6329707 / 6201215 | unsupported_type×1 |
| Q20 | ok (186 rows) | 63.7 | 89.5 | CubeExec×2, CubeHashJoinExec×4 | 9 | 7360283 / 7011240 | placement_policy×1, unsupported_type×2 |
| Q20 | ok (186 rows) | 61.3 | 100.8 | CubeExec×2, CubeHashJoinExec×4 | 9 | 7360283 / 7011240 | placement_policy×1, unsupported_type×2 |
| Q21 | ok (100 rows) | 180.9 | 153.3 | CubeExec×4, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 29652727 / 19513670 | unsupported_type×1 |
| Q21 | ok (100 rows) | 162.4 | 154.6 | CubeExec×4, CubeGroupAggregateExec×1, CubeHashJoinExec×5 | 8 | 29652727 / 19513670 | unsupported_type×1 |
| Q22 | ok (7 rows) | 16.8 | 23.1 | CubeHashJoinExec×1 | 11 | 1500000 / 1800000 | semantic_mismatch×1, unsupported_operator×1, unsupported_type×4 |
| Q22 | ok (7 rows) | 16.5 | 20.7 | CubeHashJoinExec×1 | 11 | 1500000 / 1800000 | semantic_mismatch×1, unsupported_operator×1, unsupported_type×4 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 62 | ProjectionExec: fragment output Utf8View without a device filter (Q1 Q4 Q5 Q7 Q9 Q12 Q16 Q21 Q22)<br>FilterExec: string column without a snapshot dictionary (Q9 Q13 Q16 Q20 Q22)<br>ProjectionExec: fragment output Int64 without a device filter (Q3 Q10 Q11 Q13 Q15)<br>ProjectionExec: fragment output Decimal128(38, 4) without a device filter (Q6 Q15 Q19)<br>ProjectionExec: fragment output Float64 without a device filter (Q14 Q17 Q20)<br>ProjectionExec: fragment output Decimal128(15, 2) without a device filter (Q2)<br>… 3 more |
| placement_policy | 10 | AggregateExec: eligible GROUP BY kept on CPU: groups bound above max device groups (Q3 Q10 Q18 Q20) |
| range_unproven | 8 | FilterExec: decimal column values are not proven to fit I64 (Q11 Q15 Q18)<br>AggregateExec: decimal column values are not proven to fit I64 (Q15) |
| unsupported_operator | 4 | AggregateExec: substr(c_phone@0, 1, 2) (Q22)<br>FilterExec: p_size@3 IN (SET) ([49, 14, 23, 45, 19, 3, 36, 9]) (Q16) |
| dictionary_ranges | 2 | FilterExec: string predicate matches 30 code ranges (Q2) |
| semantic_mismatch | 2 | AggregateExec: output type/nullability differs (Q22) |
| unsupported_aggregate | 2 | AggregateExec: no DISTINCT/FILTER/ORDER BY/limit/modifiers (Q16) |
