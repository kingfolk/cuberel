SELECT CASE WHEN (
    SELECT count(*) FROM lineitem WHERE l_quantity BETWEEN 1 AND 10
) > 1000 THEN (
    SELECT avg(l_discount) FROM lineitem WHERE l_quantity BETWEEN 1 AND 10
) ELSE 0 END AS a, CASE WHEN (
    SELECT count(*) FROM lineitem WHERE l_quantity BETWEEN 11 AND 20
) > 1000 THEN (
    SELECT avg(l_discount) FROM lineitem WHERE l_quantity BETWEEN 11 AND 20
) ELSE 0 END AS b, CASE WHEN (
    SELECT count(*) FROM lineitem WHERE l_quantity BETWEEN 21 AND 30
) > 1000 THEN (
    SELECT avg(l_discount) FROM lineitem WHERE l_quantity BETWEEN 21 AND 30
) ELSE 0 END AS c;
