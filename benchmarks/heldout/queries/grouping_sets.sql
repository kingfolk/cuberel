SELECT l_returnflag, l_shipmode, l_linestatus, count(*) AS n, sum(l_extendedprice) AS s
FROM lineitem
GROUP BY GROUPING SETS ((l_returnflag, l_shipmode), (l_linestatus), ())
ORDER BY 1, 2, 3;
