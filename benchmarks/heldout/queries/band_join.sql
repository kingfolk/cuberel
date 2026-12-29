SELECT b.lo, count(*), sum(o_totalprice)
FROM orders
JOIN (
    SELECT DISTINCT s_nationkey * 20000 AS lo, s_nationkey * 20000 + 20000 AS hi
    FROM supplier
) b ON o_totalprice >= b.lo AND o_totalprice < b.hi
GROUP BY b.lo
ORDER BY b.lo;
