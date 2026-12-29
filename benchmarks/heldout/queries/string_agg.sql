SELECT max(length(v)), count(*)
FROM (
    SELECT o_custkey, string_agg(o_orderpriority, ',') AS v
    FROM orders
    GROUP BY o_custkey
) t;
