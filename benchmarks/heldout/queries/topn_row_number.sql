SELECT count(*), sum(o_orderkey)
FROM (
    SELECT o_orderkey, row_number()
        OVER (PARTITION BY o_orderpriority, o_orderdate ORDER BY o_totalprice DESC,
        o_orderkey) AS rn
    FROM orders
) t
WHERE rn <= 3;
