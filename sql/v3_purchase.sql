-- Parameters: first eligible view window [start, end); all timestamps UTC.
-- e is a view of V1 real events only. Never read the synthetic treatment table.
WITH params AS (
    SELECT CAST(? AS TIMESTAMP) AS dt, CAST(? AS TIMESTAMP) AS stop
), anchors AS (
    SELECT user_id, event_time AS t, product_id AS item, category_id AS cat,
           brand AS maker, price AS entry_price
    FROM e, params
    WHERE event_type='view' AND event_time>=dt AND event_time<stop
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY user_id ORDER BY event_time,product_id,price,category_id,brand
    )=1
), hist AS (
    SELECT a.user_id,
        COUNT(h.event_time) AS events,
        COUNT(DISTINCT h.event_date) AS active_days,
        COUNT(DISTINCT h.session_id) AS sessions,
        COUNT(DISTINCT h.product_id) AS items,
        COUNT(DISTINCT h.category_id) AS categories,
        COUNT(DISTINCT h.brand) AS brands,
        COUNT(*) FILTER(WHERE h.event_type='view') AS views,
        COUNT(*) FILTER(WHERE h.event_type='cart') AS carts,
        COUNT(*) FILTER(WHERE h.event_type='purchase') AS buys,
        SUM(CASE WHEN h.event_type='purchase' THEN h.price ELSE 0 END) AS revenue,
        COUNT(*) FILTER(WHERE h.event_time>=a.t-INTERVAL 1 DAY) AS actions_1d,
        COUNT(*) FILTER(WHERE h.event_time>=a.t-INTERVAL 30 MINUTE) AS actions_30m,
        COUNT(*) FILTER(WHERE h.product_id=a.item) AS same_item,
        COUNT(*) FILTER(WHERE h.category_id=a.cat) AS same_category,
        COUNT(*) FILTER(WHERE h.brand=a.maker) AS same_brand,
        COUNT(*) FILTER(WHERE h.product_id=a.item AND h.event_type='cart') AS same_item_cart,
        AVG(h.price) FILTER(WHERE h.event_type='view') AS avg_price,
        MAX(h.price) FILTER(WHERE h.event_type='view') AS max_price,
        MAX(h.event_time) AS last_seen,
        MAX(h.event_time) FILTER(WHERE h.event_type='purchase') AS last_buy,
        MAX(h.event_time) FILTER(WHERE h.event_type='cart') AS last_cart,
        FIRST(h.product_id ORDER BY h.event_time DESC,h.product_id) AS last_item,
        FIRST(h.category_id ORDER BY h.event_time DESC,h.product_id,h.category_id) AS last_cat
    FROM anchors a LEFT JOIN e h
      ON h.user_id=a.user_id AND h.event_time>=a.t-INTERVAL 7 DAY AND h.event_time<a.t
    GROUP BY a.user_id
), product_history AS (
    -- Freeze popularity at the START of each block. Includes no outcomes from that block.
    SELECT product_id,COUNT(*) FILTER(WHERE event_type='view') AS product_views,
           COUNT(*) FILTER(WHERE event_type='purchase') AS product_buys,
           COUNT(*) FILTER(WHERE event_type='cart') AS product_carts
    FROM e,params WHERE event_time>=dt-INTERVAL 7 DAY AND event_time<dt
    GROUP BY product_id
), labels AS (
    SELECT a.user_id,COUNT(b.event_time)>0 AS target
    FROM anchors a LEFT JOIN e b ON a.user_id=b.user_id AND b.event_type='purchase'
      AND b.event_time>a.t AND b.event_time<=a.t+INTERVAL 24 HOUR
    GROUP BY a.user_id
)
SELECT a.user_id, t, target, entry_price,
       CAST(EXTRACT(hour FROM t) AS INTEGER) AS hour_utc,
       CAST(EXTRACT(isodow FROM t)>=6 AS INTEGER) AS weekend,
       CAST(maker IS NULL AS INTEGER) AS brand_missing,
       hist.* EXCLUDE(user_id,last_seen,last_cart,last_buy,last_item,last_cat),
       COALESCE(date_diff('second',last_seen,t),604801) AS seconds_seen,
       COALESCE(date_diff('second',last_cart,t),604801) AS seconds_cart,
       COALESCE(date_diff('second',last_buy,t),604801) AS seconds_buy,
       CAST(COALESCE(last_item=item,false) AS INTEGER) AS repeated_item,
       CAST(COALESCE(last_cat=cat,false) AS INTEGER) AS repeated_category,
       COALESCE(carts / NULLIF(views,0),0) AS carts_per_view,
       COALESCE(buys / NULLIF(views,0),0) AS buys_per_view,
       COALESCE(same_brand / NULLIF(events,0),0) AS brand_share,
       COALESCE(same_category / NULLIF(events,0),0) AS category_share,
       COALESCE(entry_price / NULLIF(avg_price,0),0) AS price_ratio,
       COALESCE(product_views,0) AS product_views,
       COALESCE(product_buys,0) AS product_buys,
       COALESCE(product_carts,0) AS product_carts,
       (COALESCE(product_buys,0)+1)/(COALESCE(product_views,0)+50) AS smoothed_product_ratio
FROM anchors a JOIN hist USING(user_id) JOIN labels USING(user_id)
LEFT JOIN product_history p ON p.product_id=a.item ORDER BY a.user_id
