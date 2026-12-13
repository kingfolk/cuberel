| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 247.3 | 38.7 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 244.8 | 36.7 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 245.0 | 36.8 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 3 | ProjectionExec: fragment output Utf8View without a device filter (Q1) |
