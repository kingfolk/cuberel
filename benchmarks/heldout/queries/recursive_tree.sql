WITH RECURSIVE t(k, d) AS (
    SELECT c_custkey, 0 FROM customer WHERE c_custkey = 1
    UNION ALL
    SELECT c.c_custkey, t.d + 1
    FROM t
    JOIN customer c ON (c.c_custkey - c.c_custkey % 4) = t.k * 4 AND c.c_custkey > 1
)
SELECT d, count(*), sum(k)
FROM t
GROUP BY d
ORDER BY d;
