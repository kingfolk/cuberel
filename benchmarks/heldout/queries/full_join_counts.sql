SELECT count(*), sum(a.n), sum(b.n)
FROM (
    SELECT l_partkey AS k, count(*) AS n
    FROM lineitem
    WHERE l_shipmode = 'AIR'
    GROUP BY l_partkey
) a FULL OUTER
JOIN (
    SELECT l_partkey AS k, count(*) AS n
    FROM lineitem
    WHERE l_shipmode = 'RAIL'
    GROUP BY l_partkey
) b ON a.k = b.k;
