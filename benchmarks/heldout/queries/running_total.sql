SELECT max(rt)
FROM (
    SELECT sum(o_totalprice)
        OVER (PARTITION BY o_custkey ORDER BY o_orderdate, o_orderkey) AS rt
    FROM orders
) t;
