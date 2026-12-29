WITH y AS (
    SELECT o_custkey, extract(year FROM o_orderdate) AS y, sum(o_totalprice) AS s
    FROM orders
    GROUP BY o_custkey, extract(year FROM o_orderdate)
)
SELECT a.y, count(*)
FROM y a
JOIN y b ON a.o_custkey = b.o_custkey AND a.y = b.y + 1
WHERE a.s > b.s
GROUP BY a.y
ORDER BY a.y;
