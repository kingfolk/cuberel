SELECT count(*), max(a), min(n)
FROM (
    SELECT l_orderkey, avg(l_extendedprice) AS a, count(*) AS n
    FROM lineitem
    GROUP BY l_orderkey
) t
WHERE a > 50000;
