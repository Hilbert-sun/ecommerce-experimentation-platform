"""V2.1 — repeated A/A on the real cohort, through the original report decision."""

import numpy as np
import pandas as pd
from scipy.stats import norm, t
from statsmodels.stats.proportion import proportion_confint

from ecommerce_experiment.experiment import (
    poisson_bootstrap_mean_difference,
    poisson_bootstrap_ratio_difference,
)
from ecommerce_experiment.metrics import decision_status
from ecommerce_experiment.simulation import hash_uniform


def moments(y, orders):
    """Totals & second moments for an arm. CVR is counted at the user level."""
    n = len(y)
    buyers = np.count_nonzero(orders)
    mean = y.mean()
    ratio = y.sum() / orders.sum()
    return (
        n,
        np.array([buyers / n, mean, ratio]),
        np.array(
            [
                (buyers / n) * (1 - buyers / n) / n,
                y.var(ddof=1) / n,
                (y - ratio * orders).var(ddof=1) / (n * orders.mean() ** 2),
            ]
        ),
    )


def one_null(assignment, y, orders, cfg, seed):
    """No coupons or artificial buyers. Analytic diagnostics; exact V1 launch gate."""
    c, treat = ~assignment, assignment
    n0, u0, v0 = moments(y[c], orders[c])
    n1, u1, v1 = moments(y[treat], orders[treat])
    d = u1 - u0
    se = np.sqrt(v0 + v1)
    p = np.count_nonzero(orders) / len(orders)
    z = d[0] / np.sqrt(p * (1 - p) * (1 / n0 + 1 / n1))
    dof = (v0[1] + v1[1]) ** 2 / (v0[1] ** 2 / (n0 - 1) + v1[1] ** 2 / (n1 - 1))
    pv = [2 * norm.sf(abs(z)), 2 * t.sf(abs(d[1] / se[1]), dof), 2 * norm.sf(abs(d[2] / se[2]))]
    crit = np.array([norm.ppf(0.975), t.ppf(0.975, dof), norm.ppf(0.975)])
    row = {"seed": seed, "assigned": n1}
    for j, m in enumerate(("cvr", "rpu", "aov")):
        row[m + "_diff"] = d[j]
        row[m + "_p"] = pv[j]
        row[m + "_covers"] = bool(abs(d[j]) <= crit[j] * se[j])
    # Original report short-circuits these cases before consulting an interval.
    # When the point estimates pass, use its two 500-draw Poisson bootstrap functions.
    floor = cfg["guardrails"]
    rpu_low = aov_low = np.nan
    needs_ci = (
        pv[0] < cfg["alpha"]
        and d[0] > 0
        and d[1] >= 0
        and d[2] / u0[2] >= floor["net_aov_relative_floor"]
    )
    if needs_ci:
        b = cfg["bootstrap_iterations"]
        batch = cfg["bootstrap_batch_size"]
        rpu_low = poisson_bootstrap_mean_difference(y[c], y[treat], b, seed, batch)[
            "bootstrap_ci_low"
        ]
        aov_low = poisson_bootstrap_ratio_difference(
            y[c], orders[c], y[treat], orders[treat], b, seed + 1, batch
        )["bootstrap_ci_low"]
    row["bootstrap_gate"] = needs_ci
    row["decision"] = decision_status(
        pv[0],
        d[0],
        d[1] / u0[1],
        d[2] / u0[2],
        u0[1],
        rpu_low,
        u0[2],
        aov_low,
        floor["net_rpu_relative_floor"],
        floor["net_aov_relative_floor"],
        cfg["alpha"],
    )[0]
    return row


def run(df, v1, v2, out):
    cfg = v1["experiment"]
    assert cfg["alpha"] == 0.05 and cfg["treatment_share"] == 0.5
    df = df.sort_values("user_id")
    y = df.gross_revenue.to_numpy(float)
    orders = df.order_proxies.to_numpy(float)
    assert np.array_equal(orders > 0, df.purchased == 1)
    rows = []
    for i in range(v2["null_runs"]):
        seed = v2["seed"] + i
        arm = hash_uniform(df.user_id, f"assignment-{seed}") < 0.5
        rows.append(one_null(arm, y, orders, cfg, seed))
        if (i + 1) % 100 == 0:
            print("A/A", i + 1, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / "null_runs.csv", index=False)
    summary = []
    for m in ("cvr", "rpu", "aov"):
        hit = int((result[m + "_p"] < 0.05).sum())
        lo, hi = proportion_confint(hit, len(rows), alpha=0.05, method="wilson")
        summary.append(
            dict(
                metric=m,
                bias=result[m + "_diff"].mean(),
                false_positives=hit,
                rate=hit / len(rows),
                mc_low=lo,
                mc_high=hi,
                coverage=result[m + "_covers"].mean(),
            )
        )
    pd.DataFrame(summary).to_csv(out / "null_summary.csv", index=False)
    result.decision.value_counts().reindex(
        ["DO NOT LAUNCH", "LIMITED ROLLOUT", "ROLLOUT"], fill_value=0
    ).rename_axis("decision").to_csv(out / "null_decisions.csv", header=["runs"])
