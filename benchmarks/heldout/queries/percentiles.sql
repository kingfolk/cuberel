SELECT l_shipmode,
    percentile_cont(0.9) WITHIN GROUP (ORDER BY CAST(l_extendedprice AS DOUBLE)) AS p90
FROM lineitem
GROUP BY l_shipmode
ORDER BY l_shipmode;
