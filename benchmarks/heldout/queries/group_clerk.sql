SELECT o_clerk, count(*) AS n, sum(o_totalprice) AS s
FROM orders
GROUP BY o_clerk
ORDER BY s DESC, o_clerk LIMIT 10;
