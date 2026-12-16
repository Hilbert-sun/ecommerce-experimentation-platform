"""As-of grouping, frozen V5 models, and out-of-sample natural behavior."""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from ecommerce_experiment.v4.datasets import rees
from ecommerce_experiment.v4.policy import policy, rank, value
from ecommerce_experiment.v5.network import SEEDS, Outcomes, predict


def aggregate(events):
    """Use first product view as decision time; only later purchases count."""
    anchor = (
        events.loc[events.event_type == "view"]
        .sort_values(["user_id", "event_time", "product_id", "price"])
        .drop_duplicates("user_id")
        .set_index("user_id")[["event_time", "price"]]
        .rename(columns={"event_time": "entry"})
    )
    sales = events.loc[events.event_type == "purchase"].join(anchor.entry, on="user_id")
    sales = sales[sales.event_time > sales.entry]
    largest = sales.groupby(["user_id", "session_id"]).price.sum().groupby(level=0).max()
    anchor["basket"] = largest.reindex(anchor.index, fill_value=0)
    return anchor


def load(processed, weights, base):
    raw = (
        pd.read_parquet(processed / "experiment_cohort")
        .sort_values("user_id")
        .reset_index(drop=True)
    )
    events = pd.read_parquet(
        processed / "events",
        columns=["user_id", "session_id", "event_time", "event_type", "price", "product_id"],
        filters=[
            ("event_time", ">=", pd.Timestamp("2019-10-22")),
            ("event_time", "<", pd.Timestamp("2019-11-01")),
        ],
    )
    df = raw[["user_id", "pre_event_count", "pre_revenue", "pre_purchase_events"]].join(
        aggregate(events), on="user_id", validate="one_to_one"
    )
    if df.isna().any().any() or len(df) != 163858:
        raise ValueError("Input cohort mismatch")
    x, t, y, _, _, parts = rees(processed)
    meta = json.loads((base / "run.json").read_text())["rees"]
    assert [hashlib.sha256(p.tobytes()).hexdigest() for p in parts] == meta["partition_hashes"]
    assert meta["features"] == list(x.columns)
    tr, va, te = parts
    assert not np.intersect1d(np.r_[tr, va], te).size
    prob = []
    for seed in SEEDS:
        w = torch.load(weights / f"rees_{seed}.pt", weights_only=True, map_location="cpu")
        assert w["model"] == meta["selected"] and w["columns"] == list(x.columns)
        model = Outcomes(len(x.columns), w["model"])
        model.load_state_dict(w["state"])
        v = (x.iloc[te].to_numpy(float) - w["center"].numpy()) / w["scale"].numpy()
        prob.append(predict(model, torch.tensor(v, dtype=torch.float32)).astype(float))
    p0, p1 = np.mean(prob, axis=0).T
    gap = p1 - p0
    check = value(np.asarray(t, bool)[te], np.asarray(y, float)[te], policy(rank(gap), 0.2))[0]
    old = pd.read_csv(base / "rees_metrics.csv")
    target = old[
        (old.split == "test") & (old.model == meta["selected"]) & (old.share == 0.2)
    ].gain.item()
    np.testing.assert_allclose(check, target, atol=1e-7)
    test = df.iloc[te].copy().reset_index(drop=True)
    test["p1"] = p1
    test["effect"] = gap
    return df.iloc[np.r_[tr, va]].copy(), test, check


def labels(df, cfg):
    history = np.select(
        [df.pre_event_count == 0, df.pre_purchase_events > 0], ["new", "buyer"], default="visitor"
    )
    band = np.searchsorted(cfg["price_edges"], df.price, side="right")
    return pd.Series(history, index=df.index) + "_" + pd.Series(band, index=df.index).astype(str)


def group_rates(train, test, cfg):
    """Historical simulations are unobserved: only predict natural eligibility from development."""
    hist = labels(train, cfg)
    group = labels(test, cfg)
    y = pd.DataFrame(
        {
            "buy": (train.basket > 0).astype(int),
            "eligible": (train.basket >= cfg["minimum"]).astype(int),
        }
    )
    table = y.groupby(hist).sum()
    table["train_n"] = hist.value_counts()
    table = table.reindex(sorted(group.unique()), fill_value=0)
    table["test_n"] = group.value_counts()
    for k in y:
        table[k] = (table[k] + cfg["shrinkage"] * y[k].mean()) / (table.train_n + cfg["shrinkage"])
    table.index.name = "cell"
    return table, table.index.get_indexer(group)
