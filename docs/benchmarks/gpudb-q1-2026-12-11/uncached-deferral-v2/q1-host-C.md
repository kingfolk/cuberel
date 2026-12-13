| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 252.3 | 28.5 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 237.6 | 27.8 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 239.9 | 27.9 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 3 | ProjectionExec: fragment output Utf8View without a device filter (Q1) |
