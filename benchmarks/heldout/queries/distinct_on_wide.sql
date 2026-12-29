SELECT count(*), max(o_comment), max(o_clerk) FROM (SELECT DISTINCT ON (o_custkey) * FROM orders ORDER BY o_custkey, o_orderdate DESC, o_orderkey DESC) t;
