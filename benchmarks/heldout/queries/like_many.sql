SELECT count(*)
FROM orders
WHERE o_comment LIKE '%special%' OR o_comment LIKE '%furiously%'
    OR o_comment LIKE '%ironic%' OR o_comment LIKE '%pending%';
