SELECT *
FROM (
    SELECT p_brand, p_name, sum(l_quantity) AS q, rank()
        OVER (PARTITION BY p_brand ORDER BY sum(l_quantity) DESC, p_name) AS r
    FROM lineitem
    JOIN part ON l_partkey = p_partkey
    GROUP BY p_brand, p_name
) t
WHERE r <= 5
ORDER BY p_brand, r;
