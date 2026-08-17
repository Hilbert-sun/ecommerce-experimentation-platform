-- User-level behavioral metrics from cleaned, sessionized Spark output.
-- A purchase session is an order proxy because the public source has no order_id.

WITH events AS (
    SELECT *
    FROM read_parquet('data/processed/events/**/*.parquet', hive_partitioning = true)
),
user_events AS (
    SELECT
        user_id,
        COUNT(*) FILTER (WHERE event_type = 'view') AS total_views,
        COUNT(*) FILTER (WHERE event_type = 'cart') AS total_cart_events,
        COUNT(*) FILTER (WHERE event_type = 'purchase') AS total_purchase_events,
        COUNT(DISTINCT session_id) FILTER (WHERE event_type = 'purchase') AS order_proxies,
        SUM(price) FILTER (WHERE event_type = 'purchase') AS gross_revenue,
        COUNT(DISTINCT session_id) AS sessions
    FROM events
    GROUP BY user_id
)
SELECT
    user_id,
    total_views,
    total_cart_events,
    total_purchase_events,
    order_proxies,
    COALESCE(gross_revenue, 0) AS gross_revenue,
    sessions,
    total_purchase_events > 0 AS purchased,
    COALESCE(gross_revenue / NULLIF(order_proxies, 0), 0) AS average_order_proxy_value
FROM user_events;
