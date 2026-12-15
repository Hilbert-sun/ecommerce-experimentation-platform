"""Never merge populations. Experimental assignment, not realized exposure, is treatment."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 20261215
HILL_SHA = "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f"
ADS_SHA = "7f0330509e7b329562fae1a3d6e721a32c7b96248761c4a614db19fe9ce3c05c"
ADS_X = [f"f{i}" for i in range(12)]


def check(path, sha):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError("Different source; recheck dataset version and split")


def sample_criteo(src):
    check(src, ADS_SHA)
    n = 13979592
    # Uniform random subset without replacement, independent of assignment and labels.
    take = np.zeros(n, bool)
    take[np.random.default_rng(SEED).choice(n, 1_500_000, replace=False)] = True
    rows = 0
    parts = []
    totals = np.zeros(3)
    for chunk in pd.read_csv(src, chunksize=200000, dtype=np.float32):
        totals += chunk[["treatment", "visit", "conversion"]].sum().to_numpy()
        parts.append(chunk.loc[take[rows : rows + len(chunk)]])
        rows += len(chunk)
    if rows != n or not np.allclose(
        totals / n, [0.85, 0.046992, 0.00292], atol=[0.01, 0.00001, 0.00001]
    ):
        raise ValueError((rows, totals / n))
    print("Criteo population", rows, totals, flush=True)
    return (
        pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    )


def criteo(path):
    d = sample_criteo(path)
    return (
        d[ADS_X],
        d.treatment,
        d.visit,
        dict(conversion=d.conversion),
        None,
        (np.arange(300000), np.arange(300000, 500000), np.arange(500000, len(d))),
    )


def split(t, seed=SEED):
    dev, test = train_test_split(np.arange(len(t)), test_size=0.4, stratify=t, random_state=seed)
    tr, val = train_test_split(dev, test_size=1 / 3, stratify=np.asarray(t)[dev], random_state=SEED)
    return tr, val, test


def hillstrom(path):
    check(path, HILL_SHA)
    d = pd.read_csv(path)
    d = d[d.segment.isin(["Mens E-Mail", "No E-Mail"])].reset_index(drop=True)
    t = d.segment.eq("Mens E-Mail")
    x = d[["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]].copy()
    x.history = np.log1p(x.history)
    # Only known, pre-treatment categories. Reuse the earlier exploratory holdout explicitly.
    x = pd.get_dummies(x, dtype=float)
    return x, t, d.visit, dict(conversion=d.conversion, spend=d.spend), None, split(t, 20261214)


def rees(processed):
    from ecommerce_experiment.config import load_config
    from ecommerce_experiment.simulation import assign_experiment, simulate_scenario

    v1 = load_config()
    seed = v1["project"]["random_seed"]
    name = "personalized_coupon"
    sc = v1["scenarios"][name]
    raw = (
        pd.read_parquet(Path(processed) / "experiment_cohort")
        .sort_values("user_id")
        .reset_index(drop=True)
    )
    a = assign_experiment(raw, 0.5, seed)
    d = simulate_scenario(a, name, sc, seed)
    t = d.arm.eq("treatment")
    x = raw[
        [
            "pre_views",
            "pre_carts",
            "pre_sessions",
            "pre_event_count",
            "pre_purchase_events",
            "pre_order_proxies",
            "pre_revenue",
            "days_since_last_pre_purchase",
        ]
    ].fillna(30)
    p = raw.purchased.mean()
    q = (
        p
        * sc["relative_conversion_lift"]
        / (1 - p)
        * a.simulation_segment.map(sc["segment_multipliers"])
    ).clip(0, 0.95)
    # Expected effect conditional on fixed baseline outcome. Not identifiable in real campaigns.
    oracle = (1 - raw.purchased) * q
    assert len(d) == 163858 and d.loc[t, "purchased"].sum() == 8489
    return np.log1p(x), t, d.purchased, dict(net_revenue=d.net_revenue), oracle, split(t)
