WITH RECURSIVE t(k, d) AS (
    SELECT CAST(149999 AS BIGINT), 0
    UNION ALL
    SELECT c.c_custkey - 700, t.d + 1
    FROM t
    JOIN customer c ON c.c_custkey = t.k
    WHERE t.k > 700
)
SELECT count(*), sum(k)
FROM t;
