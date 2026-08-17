# Data dictionary

## Source event contract

| Field | Type | Description | Validation |
|---|---|---|---|
| `event_time` | timestamp | UTC event time | Required and parseable |
| `event_type` | string | `view`, `cart`, or `purchase` | Required and allow-listed |
| `product_id` | integer | Product identifier | Required |
| `category_id` | integer | Product category identifier | Nullable |
| `category_code` | string | Human-readable category path | Nullable |
| `brand` | string | Product brand | Nullable |
| `price` | double | Event-time product price | Required and positive |
| `user_id` | integer | User identifier and randomization unit | Required |
| `source_session_id` | string | Session supplied by the source | Nullable; not used as the analytical session |

Exact duplicate events are removed using event time, type, product, user, and source session.

## Reconstructed sessions

A new analytical session starts when more than 30 minutes elapse between consecutive events
for the same user. `session_id` is a SHA-256 hash of `user_id` and the chronological session
number. Session output contains start, end, duration, behavior counts, and purchase revenue.

## Experiment cohort

One row represents one user with at least one view in the experiment period.

| Group | Fields |
|---|---|
| Experiment outcomes | `purchased`, `carted`, `views`, `cart_events`, `purchase_events` |
| Commercial outcomes | `order_proxies`, `gross_revenue` |
| Engagement | `experiment_sessions`, `avg_session_duration_seconds` |
| Pre-period covariates | `pre_views`, `pre_carts`, `pre_purchase_events`, `pre_order_proxies`, `pre_revenue`, `pre_sessions` |
| Recency | `last_pre_purchase_at`, `days_since_last_pre_purchase` |

An `order_proxy` is a reconstructed session containing at least one purchase event. It is not
presented as a true order because the source dataset contains no order identifier.

## Semi-synthetic experiment fields

| Field | Description |
|---|---|
| `arm` | Deterministic independent user-level assignment |
| `scenario` | `personalized_coupon` or `aggressive_discount` |
| `incremental_conversion` | Synthetic conversion caused by the configured intervention |
| `discount_cost` | Synthetic coupon cost applied under the scenario contract |
| `net_revenue` | Gross revenue minus simulated discount cost |
| `customer_type` | New or existing, defined from pre-period events |
| `value_segment` | Pre-period revenue tier |
| `activity_segment` | Pre-period session tier |
