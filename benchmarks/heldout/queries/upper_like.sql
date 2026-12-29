SELECT count(*)
FROM orders
WHERE upper(o_comment) LIKE '%EXPRESS%DEPOSITS%';
