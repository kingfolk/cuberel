WITH m AS (
    SELECT c_nationkey, o_orderpriority, extract(year FROM o_orderdate) AS y,
        extract(month FROM o_orderdate) AS mo, CAST(sum(o_totalprice) AS DOUBLE) AS s
    FROM orders
    JOIN customer ON o_custkey = c_custkey
    GROUP BY 1, 2, 3, 4
), w AS (
    SELECT *, avg(s) OVER (PARTITION BY c_nationkey, o_orderpriority, y) AS a, lag(s)
        OVER (PARTITION BY c_nationkey, o_orderpriority ORDER BY y, mo) AS p, lead(s)
        OVER (PARTITION BY c_nationkey, o_orderpriority ORDER BY y, mo) AS n
    FROM m
)
SELECT count(*), round(max(s - p), 2), round(min(n - s), 2)
FROM w
WHERE abs(s - a) / a > 0.1;
