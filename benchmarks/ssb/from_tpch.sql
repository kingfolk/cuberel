-- Star Schema Benchmark tables derived from TPC-H tables in schema `tpch`.
-- The same text runs on DuckDB (scripts/bench_parquet.py ssb-export) and on
-- DataFusion (tests/ssb.rs). See README.md for how this differs from ssb-dbgen.

CREATE TABLE customer AS
SELECT CAST(c_custkey AS INT) AS c_custkey,
       c_name,
       c_address,
       rpad(substr(n_name, 1, 9), 9, ' ') || CAST(c_custkey % 10 AS VARCHAR) AS c_city,
       n_name AS c_nation,
       r_name AS c_region,
       c_phone,
       c_mktsegment
FROM tpch.customer
JOIN tpch.nation ON c_nationkey = n_nationkey
JOIN tpch.region ON n_regionkey = r_regionkey
ORDER BY c_custkey;

CREATE TABLE supplier AS
SELECT CAST(s_suppkey AS INT) AS s_suppkey,
       s_name,
       s_address,
       rpad(substr(n_name, 1, 9), 9, ' ') || CAST(s_suppkey % 10 AS VARCHAR) AS s_city,
       n_name AS s_nation,
       r_name AS s_region,
       s_phone
FROM tpch.supplier
JOIN tpch.nation ON s_nationkey = n_nationkey
JOIN tpch.region ON n_regionkey = r_regionkey
ORDER BY s_suppkey;

CREATE TABLE part AS
SELECT CAST(p_partkey AS INT) AS p_partkey,
       p_name,
       'MFGR#' || substr(p_mfgr, 14, 1) AS p_mfgr,
       'MFGR#' || substr(p_mfgr, 14, 1) || substr(p_brand, 8, 1) AS p_category,
       'MFGR#' || substr(p_mfgr, 14, 1) || substr(p_brand, 8, 1)
           || CAST(p_partkey % 40 + 1 AS VARCHAR) AS p_brand1,
       split_part(p_name, ' ', 1) AS p_color,
       p_type,
       CAST(p_size AS INT) AS p_size,
       p_container
FROM tpch.part
ORDER BY p_partkey;

CREATE TABLE dwdate AS
WITH days AS (
    SELECT o_orderdate AS d FROM tpch.orders
    UNION SELECT l_shipdate FROM tpch.lineitem
    UNION SELECT l_commitdate FROM tpch.lineitem
    UNION SELECT l_receiptdate FROM tpch.lineitem
), parts AS (
    SELECT d,
           CAST(date_part('year', d) AS INT) AS y,
           CAST(date_part('month', d) AS INT) AS m,
           CAST(date_part('day', d) AS INT) AS dd,
           CAST(date_part('dow', d) AS INT) AS w,
           CAST(date_part('doy', d) AS INT) AS doy
    FROM days
)
SELECT y * 10000 + m * 100 + dd AS d_datekey,
       d AS d_date,
       CASE w WHEN 0 THEN 'Sunday' WHEN 1 THEN 'Monday' WHEN 2 THEN 'Tuesday'
              WHEN 3 THEN 'Wednesday' WHEN 4 THEN 'Thursday' WHEN 5 THEN 'Friday'
              ELSE 'Saturday' END AS d_dayofweek,
       CASE m WHEN 1 THEN 'January' WHEN 2 THEN 'February' WHEN 3 THEN 'March'
              WHEN 4 THEN 'April' WHEN 5 THEN 'May' WHEN 6 THEN 'June'
              WHEN 7 THEN 'July' WHEN 8 THEN 'August' WHEN 9 THEN 'September'
              WHEN 10 THEN 'October' WHEN 11 THEN 'November' ELSE 'December' END AS d_month,
       y AS d_year,
       y * 100 + m AS d_yearmonthnum,
       CASE m WHEN 1 THEN 'Jan' WHEN 2 THEN 'Feb' WHEN 3 THEN 'Mar' WHEN 4 THEN 'Apr'
              WHEN 5 THEN 'May' WHEN 6 THEN 'Jun' WHEN 7 THEN 'Jul' WHEN 8 THEN 'Aug'
              WHEN 9 THEN 'Sep' WHEN 10 THEN 'Oct' WHEN 11 THEN 'Nov' ELSE 'Dec' END
           || CAST(y AS VARCHAR) AS d_yearmonth,
       w + 1 AS d_daynuminweek,
       dd AS d_daynuminmonth,
       doy AS d_daynuminyear,
       m AS d_monthnuminyear,
       CAST(floor((doy - 1) / 7) AS INT) + 1 AS d_weeknuminyear,
       CASE WHEN m = 12 THEN 'Christmas' WHEN m IN (6, 7, 8) THEN 'Summer'
            WHEN m IN (1, 2) THEN 'Winter' WHEN m IN (3, 4, 5) THEN 'Spring'
            ELSE 'Fall' END AS d_sellingseason,
       CASE WHEN w = 6 THEN 1 ELSE 0 END AS d_lastdayinweekfl,
       CASE WHEN m <> CAST(date_part('month', d + INTERVAL '1 day') AS INT) THEN 1 ELSE 0 END
           AS d_lastdayinmonthfl,
       CASE WHEN w BETWEEN 1 AND 5 THEN 1 ELSE 0 END AS d_weekdayfl
FROM parts
ORDER BY d_datekey;

CREATE TABLE lineorder AS
WITH lines AS (
    SELECT CAST(l_orderkey AS INT) AS lo_orderkey,
           CAST(l_linenumber AS INT) AS lo_linenumber,
           CAST(o_custkey AS INT) AS lo_custkey,
           CAST(l_partkey AS INT) AS lo_partkey,
           CAST(l_suppkey AS INT) AS lo_suppkey,
           CAST(date_part('year', o_orderdate) * 10000 + date_part('month', o_orderdate) * 100
                + date_part('day', o_orderdate) AS INT) AS lo_orderdate,
           o_orderpriority AS lo_orderpriority,
           CAST(o_shippriority AS INT) AS lo_shippriority,
           CAST(l_quantity AS INT) AS lo_quantity,
           CAST(l_extendedprice * 100 AS INT) AS lo_extendedprice,
           CAST(o_totalprice * 100 AS INT) AS lo_ordtotalprice,
           CAST(l_discount * 100 AS INT) AS lo_discount,
           CAST(ps_supplycost * 100 AS INT) AS lo_supplycost,
           CAST(l_tax * 100 AS INT) AS lo_tax,
           CAST(date_part('year', l_commitdate) * 10000 + date_part('month', l_commitdate) * 100
                + date_part('day', l_commitdate) AS INT) AS lo_commitdate,
           l_shipmode AS lo_shipmode
    FROM tpch.lineitem
    JOIN tpch.orders ON l_orderkey = o_orderkey
    JOIN tpch.partsupp ON ps_partkey = l_partkey AND ps_suppkey = l_suppkey
), gross AS (
    SELECT *, CAST(lo_extendedprice AS BIGINT) * (100 - lo_discount) AS cents FROM lines
)
SELECT lo_orderkey, lo_linenumber, lo_custkey, lo_partkey, lo_suppkey, lo_orderdate,
       lo_orderpriority, lo_shippriority, lo_quantity, lo_extendedprice, lo_ordtotalprice,
       lo_discount,
       -- Whole cents, rounded down: `/` divides integers exactly on both engines here.
       CAST((cents - cents % 100) / 100 AS INT) AS lo_revenue,
       lo_supplycost, lo_tax, lo_commitdate, lo_shipmode
FROM gross
ORDER BY lo_orderkey, lo_linenumber;
