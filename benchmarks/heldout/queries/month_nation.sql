SELECT date_trunc('month', o_orderdate) AS m, n_name, count(*) AS n,
    sum(o_totalprice) AS s
FROM orders
JOIN customer ON o_custkey = c_custkey
JOIN nation ON c_nationkey = n_nationkey
GROUP BY date_trunc('month', o_orderdate), n_name
ORDER BY m, n_name LIMIT 20;
