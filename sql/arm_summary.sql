-- One row per arm: size and the three outcome metrics.
SELECT
    segment                                       AS arm,
    COUNT(*)                                      AS customers,
    AVG(visit)                                    AS visit_rate,
    AVG(conversion)                               AS conversion_rate,
    AVG(spend)                                    AS spend_per_customer,
    SUM(spend) / NULLIF(SUM(conversion), 0)       AS spend_per_buyer,
    SUM(spend)                                    AS total_spend,
    AVG(history)                                  AS history_mean     -- pre-period, should match across arms
FROM customers
GROUP BY segment
ORDER BY CASE segment WHEN 'No E-Mail' THEN 0 WHEN 'Mens E-Mail' THEN 1 ELSE 2 END;
