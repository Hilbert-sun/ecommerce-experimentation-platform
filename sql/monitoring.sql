-- Trailing daily KPI expectations. The current day is excluded from its baseline.

WITH daily AS (
    SELECT *
    FROM read_parquet('data/processed/daily_metrics/*.parquet')
),
rolling AS (
    SELECT
        event_date,
        dau,
        cvr,
        revenue,
        rpu,
        AVG(cvr) OVER (
            ORDER BY event_date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS expected_cvr,
        STDDEV_SAMP(cvr) OVER (
            ORDER BY event_date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS cvr_std,
        AVG(revenue) OVER (
            ORDER BY event_date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS expected_revenue,
        STDDEV_SAMP(revenue) OVER (
            ORDER BY event_date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS revenue_std
    FROM daily
)
SELECT
    *,
    (cvr - expected_cvr) / NULLIF(cvr_std, 0) AS cvr_z_score,
    (revenue - expected_revenue) / NULLIF(revenue_std, 0) AS revenue_z_score,
    ABS((cvr - expected_cvr) / NULLIF(cvr_std, 0)) >= 3 AS cvr_alert,
    ABS((revenue - expected_revenue) / NULLIF(revenue_std, 0)) >= 3 AS revenue_alert
FROM rolling
ORDER BY event_date;
