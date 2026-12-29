SELECT a.l_partkey % 100 AS k, count(*)
FROM lineitem a
JOIN lineitem b ON a.l_orderkey = b.l_orderkey AND a.l_partkey < b.l_partkey
GROUP BY 1
ORDER BY 2 DESC, 1 LIMIT 20;
