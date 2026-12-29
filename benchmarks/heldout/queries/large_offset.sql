SELECT o_orderkey, o_totalprice
FROM orders
ORDER BY o_totalprice DESC, o_orderkey LIMIT 10 OFFSET 1000000;
