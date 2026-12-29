SELECT count(*), sum(q)
FROM (
    SELECT o_custkey, sum(l_quantity) AS q
    FROM orders
    JOIN lineitem ON l_orderkey = o_orderkey
    LEFT JOIN (
        SELECT l_orderkey AS k FROM lineitem WHERE l_returnflag = 'R'
    ) r ON r.k = o_orderkey
    WHERE r.k IS NULL
    GROUP BY o_custkey
) t;
