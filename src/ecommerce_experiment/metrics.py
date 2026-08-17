"""Business metric definitions shared by analysis and dashboard exports."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

METRIC_LABELS = {
    "cvr": "Conversion rate",
    "cart_rate": "Add-to-cart rate",
    "gross_rpu": "Gross revenue per user",
    "net_rpu": "Net revenue per user",
    "gross_aov": "Gross average order-proxy value",
    "net_aov": "Net average order-proxy value",
    "orders_per_user": "Order proxies per user",
    "discount_per_user": "Discount cost per user",
    "avg_session_duration_seconds": "Average session duration (seconds)",
}


def safe_divide(numerator: float, denominator: float) -> float:
    """Divide while returning NaN when the denominator is zero."""
    return float(numerator / denominator) if denominator else float("nan")


def summarize_arm(group: pd.DataFrame) -> dict[str, float | int]:
    """Calculate decision metrics from a user-level experiment table."""
    users = len(group)
    purchasers = int(group["purchased"].sum())
    order_proxies = float(group["order_proxies"].sum())
    gross_revenue = float(group["gross_revenue"].sum())
    net_revenue = float(group["net_revenue"].sum())
    return {
        "users": users,
        "purchasers": purchasers,
        "cvr": safe_divide(purchasers, users),
        "cart_rate": safe_divide(float(group["carted"].sum()), users),
        "gross_rpu": safe_divide(gross_revenue, users),
        "net_rpu": safe_divide(net_revenue, users),
        "gross_aov": safe_divide(gross_revenue, order_proxies),
        "net_aov": safe_divide(net_revenue, order_proxies),
        "orders_per_user": safe_divide(order_proxies, users),
        "discount_per_user": safe_divide(float(group["discount_cost"].sum()), users),
        "avg_session_duration_seconds": float(group["avg_session_duration_seconds"].mean()),
    }


def metric_summary(experiment: pd.DataFrame) -> pd.DataFrame:
    """Return one metric row per scenario and experiment arm."""
    rows: list[dict[str, float | int | str]] = []
    for (scenario, arm), group in experiment.groupby(["scenario", "arm"], observed=True):
        rows.append({"scenario": scenario, "arm": arm, **summarize_arm(group)})
    return pd.DataFrame(rows).sort_values(["scenario", "arm"]).reset_index(drop=True)


def metric_uplifts(summary: pd.DataFrame, metrics: Iterable[str] | None = None) -> pd.DataFrame:
    """Calculate absolute and relative treatment-control differences."""
    selected = list(metrics or METRIC_LABELS)
    rows: list[dict[str, float | str]] = []
    for scenario, scenario_frame in summary.groupby("scenario", observed=True):
        indexed = scenario_frame.set_index("arm")
        if not {"control", "treatment"}.issubset(indexed.index):
            continue
        for metric in selected:
            control = float(indexed.loc["control", metric])
            treatment = float(indexed.loc["treatment", metric])
            absolute = treatment - control
            rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "control": control,
                    "treatment": treatment,
                    "absolute_uplift": absolute,
                    "relative_uplift": safe_divide(absolute, abs(control)),
                }
            )
    return pd.DataFrame(rows)


def decision_status(
    cvr_p_value: float,
    cvr_absolute_uplift: float,
    net_rpu_relative_uplift: float,
    net_aov_relative_uplift: float,
    net_rpu_control: float,
    net_rpu_ci_low: float,
    net_aov_control: float,
    net_aov_ci_low: float,
    net_rpu_relative_floor: float,
    net_aov_relative_floor: float,
    alpha: float,
) -> tuple[str, str]:
    """Apply a transparent launch rule to statistical and guardrail evidence."""
    if cvr_p_value >= alpha or cvr_absolute_uplift <= 0:
        return "DO NOT LAUNCH", "The primary metric did not show a reliable positive effect."
    if net_rpu_relative_uplift < 0:
        return "DO NOT LAUNCH", "Net revenue per user deteriorated despite the CVR result."
    if net_aov_relative_uplift < net_aov_relative_floor:
        return "DO NOT LAUNCH", "Net order-proxy value breached the configured guardrail."

    rpu_margin = net_rpu_control * net_rpu_relative_floor
    aov_margin = net_aov_control * net_aov_relative_floor
    if net_rpu_ci_low <= rpu_margin or net_aov_ci_low <= aov_margin:
        return (
            "LIMITED ROLLOUT",
            "Point estimates pass, but uncertainty does not rule out material guardrail harm.",
        )
    return "ROLLOUT", "Primary and guardrail evidence supports a monitored launch."


def ensure_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Coerce selected columns and replace invalid values with zeros."""
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0)
    return result


def finite_or_nan(value: float) -> float:
    """Normalize non-finite values for serialization."""
    return float(value) if np.isfinite(value) else float("nan")
