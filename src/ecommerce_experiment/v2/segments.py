"""V2.2 — common random numbers for paired segment reversals."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from ecommerce_experiment.simulation import add_predefined_segments, hash_uniform

GROUPS = ["new", "existing_low_value", "existing_medium_value", "existing_high_value"]


def prepare(df):
    x = add_predefined_segments(df).sort_values("user_id")
    g = pd.Categorical(x.simulation_segment, categories=GROUPS).codes.astype(int)
    if (g < 0).any() or np.unique(g).size != 4:
        raise ValueError("Expected all four revenue segments")
    bought = x.purchased.to_numpy(bool)
    return x, g, bought


def run(df, v1, v2, out):
    x, g, bought = prepare(df)
    size = np.bincount(g)
    baseline = np.bincount(g, weights=bought) / size
    p = bought.mean()
    scenario = v1["scenarios"]["personalized_coupon"]
    original = [scenario["segment_multipliers"][key] for key in GROUPS]
    assert original == v2["profiles"]["original"]
    # q is the chance of injecting a buyer among original nonbuyers, not an ITT.
    q0 = p * scenario["relative_conversion_lift"] / (1 - p)
    qs = {k: np.clip(q0 * np.array(v), 0, 0.95) for k, v in v2["profiles"].items()}
    # Calibrate a separate placebo to equal *population* uplift, not equal q.
    qs["equal_itt"] = q0 * (1 - p) / (1 - baseline)
    if np.any(qs["equal_itt"] > 0.95):
        raise ValueError("Cannot equalize expected ITT under the probability cap.")
    details = []
    contrasts = []
    for i in range(v2["interaction_runs"]):
        seed = v2["seed"] + i
        z = hash_uniform(x.user_id, f"assignment-{seed}") < 0.5
        draws = hash_uniform(x.user_id, f"effect-personalized_coupon-{seed}")
        nt = np.bincount(g, weights=z)
        nc = size - nt
        bt = np.bincount(g, weights=z & bought)
        c = np.bincount(g, weights=(~z) & bought) / nc
        eligible = z & ~bought
        for profile, q in qs.items():
            added = np.bincount(g, weights=eligible & (draws < q[g]))
            t = (bt + added) / nt
            d = t - c
            se = np.sqrt(t * (1 - t) / nt + c * (1 - c) / nc)
            truth = (1 - baseline) * q
            for j, group in enumerate(GROUPS):
                details.append(
                    [
                        profile,
                        group,
                        seed,
                        size[j],
                        baseline[j],
                        q[j],
                        truth[j],
                        d[j],
                        added[j] / (nt[j] - bt[j]),
                        abs(d[j] - truth[j]) <= 1.96 * se[j],
                    ]
                )
            # One specified interaction: did new users gain more than high-value users?
            diff = d[0] - d[3]
            sd = np.hypot(se[0], se[3])
            gap = 0.0 if profile == "equal_itt" else truth[0] - truth[3]
            contrasts.append(
                [
                    profile,
                    seed,
                    gap,
                    diff,
                    2 * norm.sf(abs(diff / sd)),
                    np.argmax(d) == np.argmax(truth),
                ]
            )
    a = pd.DataFrame(
        details,
        columns=[
            "profile",
            "segment",
            "seed",
            "population",
            "baseline",
            "q",
            "expected_itt",
            "observed_itt",
            "oracle_added_rate",
            "covers",
        ],
    )
    a.to_csv(out / "segment_runs.csv", index=False)
    summary = (
        a.groupby(["profile", "segment"], sort=False)
        .agg(
            n=("population", "first"),
            base=("baseline", "first"),
            q=("q", "first"),
            true_itt=("expected_itt", "first"),
            estimate=("observed_itt", "mean"),
            sd=("observed_itt", "std"),
            coverage=("covers", "mean"),
            oracle=("oracle_added_rate", "mean"),
        )
        .reset_index()
    )
    summary["bias"] = summary.estimate - summary.true_itt
    summary.to_csv(out / "segments.csv", index=False)
    b = pd.DataFrame(
        contrasts, columns=["profile", "seed", "true_gap", "estimated_gap", "p", "top_match"]
    )
    b["same_direction"] = b.true_gap * b.estimated_gap > 0
    b["detected"] = b.same_direction & (b.p < 0.05)
    b["significant"] = b.p < 0.05
    for field in ("same_direction", "detected", "top_match"):
        b[field] = b[field].astype(float).mask(b.profile == "equal_itt")
    b["estimated_gap_vs_original"] = b.estimated_gap - b.seed.map(
        b[b.profile == "original"].set_index("seed").estimated_gap
    )
    b.to_csv(out / "interaction_runs.csv", index=False)
    b.groupby("profile", sort=False).agg(
        true_gap=("true_gap", "first"),
        mean_gap=("estimated_gap", "mean"),
        direction_rate=("same_direction", "mean"),
        correct_and_significant=("detected", "mean"),
        best_segment_accuracy=("top_match", "mean"),
        significant=("significant", "mean"),
        paired_gap_change=("estimated_gap_vs_original", "mean"),
    ).to_csv(out / "interaction.csv")
