SELECT c_mktsegment, count(*)
FROM customer c
WHERE EXISTS (
    SELECT 1
    FROM orders
    WHERE o_custkey = c_custkey AND o_orderdate >= DATE '1998-01-01'
) AND (EXISTS (
    SELECT 1 FROM orders WHERE o_custkey = c_custkey AND o_orderpriority = '1-URGENT'
) OR EXISTS (
    SELECT 1 FROM orders WHERE o_custkey = c_custkey AND o_totalprice > 400000
))
GROUP BY c_mktsegment
ORDER BY 1;
