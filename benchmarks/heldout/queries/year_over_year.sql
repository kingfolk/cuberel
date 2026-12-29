WITH y AS (
    SELECT o_custkey AS k, extract(year FROM o_orderdate) AS y, o_orderpriority AS p,
        sum(o_totalprice) AS s
    FROM orders
    GROUP BY 1, 2, 3
)
SELECT count(*), sum(a2.s - a1.s)
FROM y a1
JOIN y a2 ON a1.k = a2.k
JOIN y b1 ON a1.k = b1.k
JOIN y b2 ON a1.k = b2.k
WHERE a1.y = 1995 AND a2.y = 1996 AND b1.y = 1995 AND b2.y = 1996 AND a1.p = '1-URGENT'
    AND a2.p = '1-URGENT' AND b1.p = '5-LOW' AND b2.p = '5-LOW' AND a1.s > 0
    AND b1.s > 0
    AND CAST(a2.s AS DOUBLE) / CAST(a1.s AS DOUBLE) > CAST(b2.s AS DOUBLE) / CAST(b1.s AS DOUBLE);
