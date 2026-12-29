SELECT DISTINCT ON (l_shipmode, l_returnflag) l_shipmode, l_returnflag, l_orderkey, l_extendedprice
FROM lineitem
ORDER BY l_shipmode, l_returnflag, l_extendedprice DESC, l_orderkey, l_linenumber;
