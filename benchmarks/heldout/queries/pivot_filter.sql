SELECT l_suppkey,
    sum(l_extendedprice) FILTER (WHERE extract(month FROM l_shipdate) = 1) AS m1,
    sum(l_extendedprice) FILTER (WHERE extract(month FROM l_shipdate) = 2) AS m2,
    sum(l_extendedprice) FILTER (WHERE extract(month FROM l_shipdate) = 3) AS m3,
    sum(l_extendedprice) FILTER (WHERE extract(month FROM l_shipdate) = 4) AS m4,
    sum(l_extendedprice) FILTER (WHERE extract(month FROM l_shipdate) = 5) AS m5,
    sum(l_extendedprice) FILTER (WHERE extract(month FROM l_shipdate) = 6) AS m6
FROM lineitem
GROUP BY l_suppkey
ORDER BY l_suppkey LIMIT 100;
