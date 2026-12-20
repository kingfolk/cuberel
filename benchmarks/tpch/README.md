# TPC-H queries

The 22 TPC-H queries with the specification's validation parameters, as run by
`examples/tpch.rs` and `tests/tpch.rs`. Q15's view is written as a CTE so each
query is one statement. Data comes from `tpchgen-arrow` (Int64 keys,
Decimal128(15, 2), Date32, Utf8View). See [the TPC-H plan](../../docs/experiments/tpch-plan.md).
