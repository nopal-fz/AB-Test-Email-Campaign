-- Outcomes by arm x what the customer bought last year: the first look at who each e-mail works for.
SELECT
    CASE WHEN mens = 1 AND womens = 0 THEN 'bought mens only'
         WHEN mens = 0 AND womens = 1 THEN 'bought womens only'
         ELSE 'bought both' END                   AS purchase_profile,
    segment                                       AS arm,
    COUNT(*)                                      AS customers,
    AVG(visit)                                    AS visit_rate,
    AVG(conversion)                               AS conversion_rate,
    AVG(spend)                                    AS spend_per_customer
FROM customers
GROUP BY 1, 2
ORDER BY purchase_profile,
         CASE arm WHEN 'No E-Mail' THEN 0 WHEN 'Mens E-Mail' THEN 1 ELSE 2 END;
