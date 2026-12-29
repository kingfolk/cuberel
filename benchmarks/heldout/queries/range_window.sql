SELECT max(v)
FROM (
    SELECT sum(o_totalprice)
        OVER (PARTITION BY o_custkey ORDER BY o_orderdate RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND CURRENT ROW) AS v
    FROM orders
) t;
