#!/usr/bin/env python3
"""Execute portfolio SQL and verify parity with Python metric exports."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from ecommerce_experiment.config import project_path


def main() -> None:
    sql_path = project_path("sql", "experiment_metrics.sql")
    expected_path = project_path("data", "dashboard", "metric_summary.csv")
    query = sql_path.read_text(encoding="utf-8")
    connection = duckdb.connect()
    sql_metrics = connection.execute(query).fetch_df().sort_values(["scenario", "arm"])
    python_metrics = pd.read_csv(expected_path).sort_values(["scenario", "arm"])

    comparable = [
        "users",
        "cvr",
        "cart_rate",
        "gross_rpu",
        "net_rpu",
        "gross_aov",
        "net_aov",
        "orders_per_user",
        "discount_per_user",
    ]
    if not (
        sql_metrics[["scenario", "arm"]].to_numpy()
        == python_metrics[["scenario", "arm"]].to_numpy()
    ).all():
        raise AssertionError("SQL and Python group keys differ")
    for metric in comparable:
        if not np.allclose(sql_metrics[metric], python_metrics[metric], rtol=1e-9, atol=1e-9):
            raise AssertionError(f"SQL/Python parity failed for {metric}")
    output = project_path("data", "dashboard", "sql_metric_summary.csv")
    sql_metrics.to_csv(output, index=False)
    print(f"SQL metric parity passed. Exported {output}")


if __name__ == "__main__":
    main()
