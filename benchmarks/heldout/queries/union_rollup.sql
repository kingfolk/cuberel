SELECT ch, k, sum(s) AS s, sum(q) AS q
FROM (
    SELECT 'air' AS ch, l_suppkey AS k, sum(l_extendedprice) AS s, sum(l_quantity) AS q
    FROM lineitem
    WHERE l_shipmode = 'AIR'
    GROUP BY l_suppkey
    UNION ALL
    SELECT 'rail', l_suppkey, sum(l_extendedprice), sum(l_quantity)
    FROM lineitem
    WHERE l_shipmode = 'RAIL'
    GROUP BY l_suppkey
    UNION ALL
    SELECT 'ship', l_suppkey, sum(l_extendedprice), sum(l_quantity)
    FROM lineitem
    WHERE l_shipmode = 'SHIP'
    GROUP BY l_suppkey
) x
GROUP BY ROLLUP (ch, k)
ORDER BY s DESC, ch, k LIMIT 100;
