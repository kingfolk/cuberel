SELECT count(*), round(max(sd / me), 6)
FROM (
    SELECT l_partkey, stddev(l_quantity) AS sd, avg(l_quantity) AS me, sum(l_quantity) AS q
    FROM lineitem
    GROUP BY l_partkey
) t
WHERE q > 500;
