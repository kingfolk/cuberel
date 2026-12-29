SELECT o_orderpriority, median(CAST(o_totalprice AS DOUBLE))
FROM orders
GROUP BY o_orderpriority
ORDER BY o_orderpriority;
