SELECT p_brand, p_type, sum(l_extendedprice) AS rev,
    round(CAST(sum(l_extendedprice) AS DOUBLE) * 100 / CAST(sum(sum(l_extendedprice))
    OVER (PARTITION BY p_brand) AS DOUBLE), 6) AS share
FROM lineitem
JOIN part ON l_partkey = p_partkey
WHERE l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1995-03-31'
GROUP BY p_brand, p_type
ORDER BY p_brand, share DESC, p_type LIMIT 100;
