| query | result | DataFusion ms | adapter ms | device nodes | CPU operators | device input rows / scanned rows | candidates left on CPU |
|---|---|---|---|---|---|---|---|
| Q1 | ok (4 rows) | 242.8 | 12.7 | CubeGroupAggregateExec×1 | 3 | 6001215 / 6001215 | unsupported_type×1 |

| rejection code | candidates | detail (queries) |
|---|---|---|
| unsupported_type | 1 | ProjectionExec: fragment output Utf8View without a device filter (Q1) |
