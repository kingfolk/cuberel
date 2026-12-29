SELECT substr(o_clerk, 7, 6) AS c, count(*) AS n
FROM orders
GROUP BY substr(o_clerk, 7, 6)
ORDER BY n DESC, c LIMIT 10;
