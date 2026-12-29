SELECT count(*)
FROM orders o
JOIN (
    SELECT DISTINCT o_clerk FROM orders WHERE o_orderdate < DATE '1992-01-10'
) c ON o.o_clerk = c.o_clerk;
