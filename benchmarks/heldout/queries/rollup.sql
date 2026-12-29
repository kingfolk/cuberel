SELECT l_returnflag, l_shipmode, count(*) AS n, sum(l_extendedprice) AS s
FROM lineitem
GROUP BY ROLLUP (l_returnflag, l_shipmode)
ORDER BY l_returnflag, l_shipmode;
