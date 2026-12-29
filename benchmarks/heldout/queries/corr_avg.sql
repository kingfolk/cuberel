SELECT count(*), sum(o_totalprice)
FROM orders o
WHERE CAST(o_totalprice AS DOUBLE) > 1.2 * (
    SELECT avg(CAST(o_totalprice AS DOUBLE))
    FROM orders i
    WHERE i.o_custkey = o.o_custkey
);
