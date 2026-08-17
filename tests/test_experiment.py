from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecommerce_experiment.experiment import (
    cuped_adjust,
    required_sample_size,
    sample_ratio_mismatch,
)
from ecommerce_experiment.metrics import metric_summary
from ecommerce_experiment.monitoring import build_monitoring_table
from ecommerce_experiment.simulation import build_scenarios


def make_cohort(users: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    purchased = rng.binomial(1, 0.08, users)
    order_proxies = purchased * rng.integers(1, 3, users)
    revenue = order_proxies * rng.uniform(30, 90, users)
    pre_events = rng.poisson(4, users)
    return pd.DataFrame(
        {
            "user_id": np.arange(users),
            "purchased": purchased,
            "carted": np.maximum(purchased, rng.binomial(1, 0.18, users)),
            "purchase_events": order_proxies,
            "order_proxies": order_proxies,
            "gross_revenue": revenue,
            "avg_session_duration_seconds": rng.exponential(240, users),
            "pre_event_count": pre_events,
            "pre_views": pre_events,
            "pre_purchase_events": rng.binomial(1, 0.06, users),
            "pre_order_proxies": rng.binomial(1, 0.06, users),
            "pre_revenue": rng.gamma(1.5, 30, users) * (pre_events > 0),
            "pre_sessions": np.minimum(pre_events, rng.poisson(2, users)),
        }
    )


def test_simulation_is_reproducible_and_never_changes_control(config: dict) -> None:
    cohort = make_cohort()
    first = build_scenarios(cohort, config)
    second = build_scenarios(cohort, config)
    pd.testing.assert_frame_equal(first, second)

    personalized = first[first["scenario"].eq("personalized_coupon")]
    control = personalized[personalized["arm"].eq("control")].set_index("user_id")
    original = cohort.set_index("user_id").loc[control.index]
    np.testing.assert_array_equal(control["purchased"], original["purchased"])
    np.testing.assert_allclose(control["gross_revenue"], original["gross_revenue"])
    assert control["discount_cost"].eq(0).all()


def test_failed_scenario_has_more_discount_cost(config: dict) -> None:
    experiments = build_scenarios(make_cohort(), config)
    summary = metric_summary(experiments)
    treatment = summary[summary["arm"].eq("treatment")].set_index("scenario")
    assert (
        treatment.loc["aggressive_discount", "discount_per_user"]
        > treatment.loc["personalized_coupon", "discount_per_user"]
    )


def test_power_and_srm() -> None:
    power = required_sample_size(0.08, 0.05)
    assert power["required_total_users"] > 0
    assert power["target_cvr"] == 0.084
    srm = sample_ratio_mismatch(pd.Series(["control"] * 500 + ["treatment"] * 500))
    assert srm["status"] == "PASS"
    assert srm["p_value"] == 1.0


def test_cuped_reduces_variance() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=4_000)
    frame = pd.DataFrame(
        {
            "arm": np.where(np.arange(4_000) % 2, "treatment", "control"),
            "pre_revenue": x,
            "net_revenue": 5 * x + rng.normal(scale=0.5, size=4_000),
        }
    )
    adjusted, metadata = cuped_adjust(frame)
    assert "net_revenue_cuped" in adjusted
    assert metadata["variance_reduction"] > 0.9


def test_monitoring_uses_only_trailing_values() -> None:
    daily = pd.DataFrame(
        {
            "event_date": pd.date_range("2026-01-01", periods=10),
            "dau": [100, 102, 98, 101, 99, 103, 97, 100, 101, 200],
            "cvr": [0.08, 0.081, 0.079, 0.08, 0.082, 0.078, 0.08, 0.081, 0.079, 0.2],
            "revenue": [500, 510, 490, 505, 495, 515, 485, 500, 505, 1500],
            "rpu": [5, 5.1, 5.0, 5.0, 5.0, 5.1, 5.0, 5.0, 5.0, 7.5],
            "cart_rate": [0.2, 0.21, 0.19, 0.2, 0.2, 0.21, 0.19, 0.2, 0.2, 0.4],
        }
    )
    monitoring = build_monitoring_table(daily)
    last_day_alerts = monitoring[
        monitoring["date"].eq(pd.Timestamp("2026-01-10")) & monitoring["alert"]
    ]
    assert not last_day_alerts.empty


@pytest.fixture
def config() -> dict:
    return {
        "project": {"random_seed": 123},
        "experiment": {"treatment_share": 0.5},
        "scenarios": {
            "personalized_coupon": {
                "relative_conversion_lift": 0.08,
                "incremental_order_value_multiplier": 0.95,
                "incremental_coupon_rate": 0.10,
                "existing_buyer_coupon_rate": 0.00,
                "segment_multipliers": {
                    "new": 1.45,
                    "existing_low_value": 1.20,
                    "existing_medium_value": 0.85,
                    "existing_high_value": 0.55,
                },
            },
            "aggressive_discount": {
                "relative_conversion_lift": 0.20,
                "incremental_order_value_multiplier": 0.80,
                "incremental_coupon_rate": 0.25,
                "existing_buyer_coupon_rate": 0.20,
                "segment_multipliers": {
                    "new": 1.20,
                    "existing_low_value": 1.10,
                    "existing_medium_value": 0.90,
                    "existing_high_value": 0.70,
                },
            },
        },
    }
