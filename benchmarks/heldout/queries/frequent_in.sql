SELECT sum(l_extendedprice)
FROM lineitem
WHERE l_partkey IN (
    SELECT l_partkey FROM lineitem GROUP BY l_partkey HAVING count(*) > 45
) AND l_orderkey IN (
    SELECT o_orderkey
    FROM orders
    WHERE o_custkey IN (
        SELECT o_custkey
        FROM orders
        GROUP BY o_custkey
        HAVING sum(o_totalprice) > 4000000
    )
);
