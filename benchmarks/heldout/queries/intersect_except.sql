SELECT count(*)
FROM ((
    SELECT o_custkey
    FROM orders
    WHERE o_orderdate < DATE '1994-01-01'
    INTERSECT
    SELECT o_custkey
    FROM orders
    WHERE o_orderdate >= DATE '1996-01-01'
) EXCEPT SELECT o_custkey FROM orders WHERE o_orderpriority = '1-URGENT') t;
