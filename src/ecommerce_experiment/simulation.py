"""Transparent semi-synthetic assignment and treatment-effect generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ecommerce_experiment.metrics import ensure_numeric

NUMERIC_COLUMNS = [
    "purchased",
    "carted",
    "purchase_events",
    "order_proxies",
    "gross_revenue",
    "avg_session_duration_seconds",
    "pre_event_count",
    "pre_purchase_events",
    "pre_order_proxies",
    "pre_revenue",
    "pre_sessions",
]


def hash_uniform(values: pd.Series, salt: str) -> np.ndarray:
    """Map identifiers to deterministic pseudo-uniform values in [0, 1)."""
    salted = values.astype("string") + f"::{salt}"
    hashed = pd.util.hash_pandas_object(salted, index=False).to_numpy(dtype="uint64")
    return hashed.astype("float64") / np.float64(np.iinfo("uint64").max)


def add_predefined_segments(cohort: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe newness, value, and activity segments."""
    frame = ensure_numeric(cohort, NUMERIC_COLUMNS)
    frame["customer_type"] = np.where(frame["pre_event_count"] > 0, "existing", "new")

    existing = frame["customer_type"].eq("existing")
    positive_revenue = frame.loc[existing & frame["pre_revenue"].gt(0), "pre_revenue"]
    value_q1, value_q2 = (
        positive_revenue.quantile([1 / 3, 2 / 3]).tolist()
        if len(positive_revenue) >= 3
        else (0.0, 0.0)
    )
    value = np.select(
        [
            frame["customer_type"].eq("new"),
            frame["pre_revenue"].le(value_q1),
            frame["pre_revenue"].le(value_q2),
        ],
        ["new", "low", "medium"],
        default="high",
    )
    frame["value_segment"] = value
    frame["simulation_segment"] = np.where(
        frame["customer_type"].eq("new"),
        "new",
        "existing_" + frame["value_segment"].astype(str) + "_value",
    )

    active_sessions = frame.loc[existing, "pre_sessions"]
    activity_q1, activity_q2 = (
        active_sessions.quantile([1 / 3, 2 / 3]).tolist()
        if len(active_sessions) >= 3
        else (0.0, 0.0)
    )
    frame["activity_segment"] = np.select(
        [
            frame["customer_type"].eq("new"),
            frame["pre_sessions"].le(activity_q1),
            frame["pre_sessions"].le(activity_q2),
        ],
        ["new", "low", "medium"],
        default="high",
    )
    return frame


def assign_experiment(cohort: pd.DataFrame, treatment_share: float, seed: int) -> pd.DataFrame:
    """Assign users independently and reproducibly at user level."""
    frame = add_predefined_segments(cohort)
    assigned = hash_uniform(frame["user_id"], f"assignment-{seed}") < treatment_share
    frame["arm"] = np.where(assigned, "treatment", "control")
    return frame


def _segment_multiplier(frame: pd.DataFrame, scenario: dict) -> np.ndarray:
    mapping = scenario["segment_multipliers"]
    return frame["simulation_segment"].map(mapping).fillna(1.0).to_numpy(dtype=float)


def simulate_scenario(
    assigned_cohort: pd.DataFrame,
    scenario_name: str,
    scenario: dict,
    seed: int,
) -> pd.DataFrame:
    """Inject an auditable heterogeneous treatment effect into observed outcomes.

    Observed user behavior remains the untreated baseline. Only users assigned to
    treatment can receive an incremental synthetic purchase or discount cost.
    """
    frame = assigned_cohort.copy()
    original_purchased = frame["purchased"].astype(int).to_numpy()
    original_revenue = frame["gross_revenue"].to_numpy(dtype=float)
    treatment = frame["arm"].eq("treatment").to_numpy()
    baseline_cvr = float(frame["purchased"].mean())

    incremental_absolute = baseline_cvr * float(scenario["relative_conversion_lift"])
    eligible_denominator = max(1.0 - baseline_cvr, 1e-9)
    conversion_probability = (
        incremental_absolute / eligible_denominator * _segment_multiplier(frame, scenario)
    )
    conversion_probability = np.clip(conversion_probability, 0.0, 0.95)
    effect_draw = hash_uniform(frame["user_id"], f"effect-{scenario_name}-{seed}")
    incremental = treatment & (original_purchased == 0) & (effect_draw < conversion_probability)

    observed_order_value = np.divide(
        original_revenue,
        frame["order_proxies"].to_numpy(dtype=float),
        out=np.full(len(frame), np.nan),
        where=frame["order_proxies"].to_numpy(dtype=float) > 0,
    )
    median_order_value = float(np.nanmedian(observed_order_value))
    if not np.isfinite(median_order_value) or median_order_value <= 0:
        median_order_value = 50.0
    amount_draw = hash_uniform(frame["user_id"], f"amount-{scenario_name}-{seed}")
    incremental_value = (
        median_order_value
        * float(scenario["incremental_order_value_multiplier"])
        * (0.8 + 0.4 * amount_draw)
    )
    incremental_revenue = np.where(incremental, incremental_value, 0.0)

    frame["purchased"] = np.maximum(original_purchased, incremental.astype(int))
    frame["carted"] = np.maximum(frame["carted"].astype(int), incremental.astype(int))
    frame["purchase_events"] = frame["purchase_events"].astype(int) + incremental.astype(int)
    frame["order_proxies"] = frame["order_proxies"].astype(int) + incremental.astype(int)
    frame["gross_revenue"] = original_revenue + incremental_revenue

    incremental_discount = incremental_revenue * float(scenario["incremental_coupon_rate"])
    existing_discount = (
        treatment
        * original_purchased
        * original_revenue
        * float(scenario["existing_buyer_coupon_rate"])
    )
    frame["discount_cost"] = incremental_discount + existing_discount
    frame["net_revenue"] = frame["gross_revenue"] - frame["discount_cost"]
    frame["incremental_conversion"] = incremental.astype(int)
    frame["scenario"] = scenario_name
    frame["simulation_baseline_cvr"] = baseline_cvr
    return frame


def build_scenarios(cohort: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Assign users once and return all configured scenarios in long form."""
    assigned = assign_experiment(
        cohort,
        treatment_share=config["experiment"]["treatment_share"],
        seed=config["project"]["random_seed"],
    )
    scenarios = [
        simulate_scenario(assigned, name, definition, config["project"]["random_seed"])
        for name, definition in config["scenarios"].items()
    ]
    return pd.concat(scenarios, ignore_index=True)
