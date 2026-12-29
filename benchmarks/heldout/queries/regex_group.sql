SELECT regexp_replace(o_clerk, '^Clerk#0*([0-9])[0-9]*$', '\1') AS d, count(*)
FROM orders
GROUP BY 1
ORDER BY 1;
