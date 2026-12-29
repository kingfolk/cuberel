SELECT c_name, c_address, c_phone, c_mktsegment, count(*) AS n, sum(o_totalprice) AS s
FROM orders
JOIN customer ON o_custkey = c_custkey
GROUP BY c_name, c_address, c_phone, c_mktsegment
ORDER BY s DESC, c_name LIMIT 100;
