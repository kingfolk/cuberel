SELECT split_part(p_type, ' ', 1) || '-' || split_part(p_container, ' ', 2) AS k,
    count(*) AS n, sum(l_quantity) AS q
FROM lineitem
JOIN part ON l_partkey = p_partkey
GROUP BY 1
ORDER BY 1;
