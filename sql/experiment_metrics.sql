-- Decision metrics computed directly from the user-level experiment table.

SELECT
    scenario,
    arm,
    COUNT(*) AS users,
    SUM(purchased) AS purchasing_users,
    AVG(purchased) AS cvr,
    AVG(carted) AS cart_rate,
    SUM(gross_revenue) / COUNT(*) AS gross_rpu,
    SUM(net_revenue) / COUNT(*) AS net_rpu,
    SUM(gross_revenue) / NULLIF(SUM(order_proxies), 0) AS gross_aov,
    SUM(net_revenue) / NULLIF(SUM(order_proxies), 0) AS net_aov,
    SUM(order_proxies) / COUNT(*) AS orders_per_user,
    SUM(discount_cost) / COUNT(*) AS discount_per_user
FROM read_parquet('data/processed/simulated_experiments.parquet')
GROUP BY scenario, arm
ORDER BY scenario, arm;
