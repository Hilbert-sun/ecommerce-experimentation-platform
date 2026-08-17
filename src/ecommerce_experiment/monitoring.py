"""Daily KPI anomaly monitoring using trailing rolling statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

MONITORED_METRICS = ("dau", "cvr", "revenue", "rpu", "cart_rate")


def build_monitoring_table(
    daily: pd.DataFrame, window: int = 7, z_threshold: float = 3.0
) -> pd.DataFrame:
    """Return long-form trailing expectations and anomaly flags.

    The current observation is excluded from its own expected value to avoid
    attenuating an anomaly.
    """
    frame = daily.copy().sort_values("event_date")
    frame["event_date"] = pd.to_datetime(frame["event_date"])
    rows = []
    for metric in MONITORED_METRICS:
        values = pd.to_numeric(frame[metric], errors="coerce")
        expected = values.shift(1).rolling(window=window, min_periods=3).mean()
        deviation = values.shift(1).rolling(window=window, min_periods=3).std(ddof=1)
        z_score = (values - expected) / deviation.replace(0, np.nan)
        metric_frame = pd.DataFrame(
            {
                "date": frame["event_date"],
                "metric": metric,
                "actual_value": values,
                "expected_value": expected,
                "rolling_std": deviation,
                "z_score": z_score,
                "alert": z_score.abs().ge(z_threshold),
            }
        )
        rows.append(metric_frame)
    return pd.concat(rows, ignore_index=True)
