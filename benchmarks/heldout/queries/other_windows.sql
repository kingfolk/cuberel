SELECT max(a), max(b), round(max(c), 6)
FROM (
    SELECT first_value(o_totalprice) OVER w AS a, ntile(4) OVER w AS b, percent_rank()
        OVER w AS c
    FROM orders WINDOW w AS (PARTITION BY o_custkey ORDER BY o_orderdate, o_orderkey)
) t;
