SELECT count(*), sum(o_totalprice)
FROM orders o
JOIN (
    SELECT DISTINCT o_orderdate AS d FROM orders WHERE o_orderdate < DATE '1992-02-01'
) w ON o.o_orderdate >= w.d AND o.o_orderdate <= w.d + INTERVAL '2' DAY;
