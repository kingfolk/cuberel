SELECT *
FROM (
    SELECT count(*) AS a
    FROM orders
    JOIN customer ON o_custkey = c_custkey
    WHERE extract(month FROM o_orderdate) = 1 AND c_mktsegment = 'BUILDING'
) x, (
    SELECT count(*) AS b
    FROM orders
    JOIN customer ON o_custkey = c_custkey
    WHERE extract(month FROM o_orderdate) = 2 AND c_mktsegment = 'BUILDING'
) y, (
    SELECT count(*) AS c
    FROM orders
    JOIN customer ON o_custkey = c_custkey
    WHERE extract(month FROM o_orderdate) = 3 AND c_mktsegment = 'BUILDING'
) z, (
    SELECT count(*) AS d
    FROM orders
    JOIN customer ON o_custkey = c_custkey
    WHERE extract(month FROM o_orderdate) = 4 AND c_mktsegment = 'BUILDING'
) w;
