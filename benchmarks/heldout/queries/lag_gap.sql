SELECT max(g), count(g)
FROM (
    SELECT o_orderkey - lag(o_orderkey)
        OVER (PARTITION BY o_custkey ORDER BY o_orderdate, o_orderkey) AS g
    FROM orders
) t;
