SELECT count(*), max(a), max(b)
FROM (
    SELECT coalesce(x.k, y.k) AS k, coalesce(x.d, y.d) AS d, x.s AS a, y.s AS b
    FROM (
        SELECT l_suppkey AS k, l_shipdate AS d, sum(sum(l_quantity))
            OVER (PARTITION BY l_suppkey ORDER BY l_shipdate ROWS UNBOUNDED PRECEDING) AS s
        FROM lineitem
        WHERE l_shipmode = 'AIR'
        GROUP BY 1, 2
    ) x FULL OUTER
    JOIN (
        SELECT l_suppkey AS k, l_shipdate AS d, sum(sum(l_quantity))
            OVER (PARTITION BY l_suppkey ORDER BY l_shipdate ROWS UNBOUNDED PRECEDING) AS s
        FROM lineitem
        WHERE l_shipmode = 'MAIL'
        GROUP BY 1, 2
    ) y ON x.k = y.k AND x.d = y.d
) t;
