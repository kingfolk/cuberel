# Star Schema Benchmark

The 13 queries of the Star Schema Benchmark (O'Neil et al.), one file each in
`queries/`, and `create.sql` for the Parquet files. Most GPU database papers
measure on SSB, so it lets Cuberel be compared with them.

The date table is called `dwdate` instead of `date`, as in several other
implementations; the queries are otherwise the published ones.

## Data

`from_tpch.sql` derives the five tables from TPC-H's, so no other generator is
needed. The same text runs on DuckDB and on DataFusion:

```sh
scripts/bench_parquet.py export tpch.duckdb tpch          # TPC-H as Parquet
scripts/bench_parquet.py ssb-export tpch ssb              # SSB from it
scripts/bench_parquet.py ssb ssb                          # first and repeat runs
scripts/bench_parquet.py ssb ssb --resident --engines duckdb,gpudb,cuberel
```

`tests/ssb.rs` runs the derivation on DataFusion at TPC-H SF 0.05 and checks
all 13 queries against DataFusion.

How the derived data differs from `ssb-dbgen`'s:

- `lineorder` is TPC-H's `lineitem` joined with `orders` and `partsupp`, so it
  has exactly `lineitem`'s rows (6,001,215 at SF 1), sorted by order and line.
  Money is in whole cents and discount and tax in percent, as `INTEGER`;
  `lo_revenue` is `lo_extendedprice * (100 - lo_discount) / 100` rounded down,
  and `lo_supplycost` is the part's TPC-H supply cost.
- Cities are the first nine characters of the nation, padded with spaces, and
  the last digit of the key, where `ssb-dbgen` picks the digit at random.
- `p_category` takes its second digit from TPC-H's brand, and `p_brand1`
  appends `p_partkey % 40 + 1`. `p_color` is the first word of the name.
- `dwdate` has the days that TPC-H's dates use, which is every day from
  1992-01-01 to 1998-12-31 from SF 1 up. `d_weeknuminyear` is
  `(day of year - 1) / 7 + 1`, and there are no holidays.

The distributions are therefore TPC-H's, not SSB's, and answers differ from
those on `ssb-dbgen` data. Where the schema fixes the number of groups, so do
the row counts: at SF 1, Q2.1 returns 280 rows (7 years by 40 brands), Q3.1
150, Q3.2 600 and Q4.1 35.
