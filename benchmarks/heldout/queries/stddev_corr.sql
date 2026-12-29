SELECT l_shipmode, round(stddev(CAST(l_quantity AS DOUBLE)), 6),
    round(corr(CAST(l_quantity AS DOUBLE), CAST(l_extendedprice AS DOUBLE)), 6)
FROM lineitem
GROUP BY l_shipmode
ORDER BY l_shipmode;
