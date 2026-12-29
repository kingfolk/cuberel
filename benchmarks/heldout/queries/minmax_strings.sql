SELECT count(*), min(a), max(b)
FROM (
    SELECT o_custkey, min(o_clerk) AS a, max(o_comment) AS b
    FROM orders
    GROUP BY o_custkey
) t;
