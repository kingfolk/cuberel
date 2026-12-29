WITH RECURSIVE t(k) AS (
    SELECT CAST(1 AS BIGINT)
    UNION
    SELECT (k * 7 + c_nationkey) % 5000
    FROM t
    JOIN customer ON c_custkey = k + 1
)
SELECT count(*), sum(k)
FROM t;
