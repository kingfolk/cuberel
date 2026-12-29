SELECT max(d), sum(d)
FROM (
    SELECT l_suppkey, count(DISTINCT l_partkey) AS d FROM lineitem GROUP BY l_suppkey
) t;
