SELECT count(*), max(len)
FROM (
    SELECT o_custkey, grp, count(*) AS len
    FROM (
        SELECT o_custkey, o_orderkey, sum(CASE WHEN gap > 60 THEN 1 ELSE 0 END)
            OVER (PARTITION BY o_custkey ORDER BY o_orderdate, o_orderkey) AS grp
        FROM (
            SELECT o_custkey, o_orderkey, o_orderdate,
                CAST(o_orderdate - lag(o_orderdate)
                OVER (PARTITION BY o_custkey ORDER BY o_orderdate,
                o_orderkey) AS BIGINT) AS gap
            FROM orders
        ) a
    ) b
    GROUP BY o_custkey, grp
) c;
