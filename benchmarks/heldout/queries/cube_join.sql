SELECT n_name, o_orderpriority, extract(year FROM o_orderdate) AS y,
    sum(o_totalprice) AS s
FROM orders
JOIN customer ON o_custkey = c_custkey
JOIN nation ON c_nationkey = n_nationkey
GROUP BY CUBE (n_name, o_orderpriority, extract(year FROM o_orderdate))
ORDER BY s DESC, 1, 2, 3 LIMIT 100;
