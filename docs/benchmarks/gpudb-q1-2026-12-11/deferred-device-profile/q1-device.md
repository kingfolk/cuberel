| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 239.2 | 9.4 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 238.4 | 9.5 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 240.0 | 9.0 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 239.5 | 9.2 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 240.6 | 9.0 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |
| Q1 | ok (4 rows) | 238.1 | 9.0 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 6 | ProjectionExec: fragment output Utf8View without a device filter (Q1) |
