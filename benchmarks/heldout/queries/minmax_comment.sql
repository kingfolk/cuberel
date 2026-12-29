SELECT l_shipmode, min(l_comment), max(length(l_comment))
FROM lineitem
GROUP BY l_shipmode
ORDER BY l_shipmode;
