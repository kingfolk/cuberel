WITH m AS (
    SELECT l_suppkey AS k, extract(month FROM l_shipdate) AS mo,
        stddev(CAST(l_quantity AS DOUBLE)) AS sd, avg(CAST(l_quantity AS DOUBLE)) AS me
    FROM lineitem
    WHERE l_shipdate >= DATE '1997-01-01' AND l_shipdate < DATE '1998-01-01'
    GROUP BY 1, 2
)
SELECT count(*), round(max(a.sd / a.me), 6)
FROM m a
JOIN m b ON a.k = b.k AND b.mo = a.mo + 1
WHERE a.sd / a.me > 0.487 AND b.sd / b.me > 0.487;
