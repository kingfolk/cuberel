SELECT o_orderpriority, length(string_agg(o_clerk, ',')) AS length
FROM orders
GROUP BY o_orderpriority
ORDER BY o_orderpriority;
