"""Validate the review bundle without Spark, raw events or user data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    def csv(name):
        return pd.read_csv(folder / (name + ".csv"))

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    m = json.loads((folder / "manifest.json").read_text())
    cfg = yaml.safe_load((ROOT / "configs/v2.yaml").read_text())
    for key, path in [("v1_config", "project.yaml"), ("v2_config", "v2.yaml")]:
        check(digest(ROOT / "configs" / path) == m[key], key + " changed")
    for file, value in m["outputs"].items():
        check(digest(folder / file) == value, "Hash mismatch: " + file)
    a = csv("null_runs")
    check(a.seed.nunique() == len(a) == cfg["null_runs"], "missing/duplicate A/A run")
    s = csv("null_summary").set_index("metric")
    for col in ["cvr", "rpu", "aov"]:
        check((a[col + "_p"] < 0.05).sum() == s.loc[col, "false_positives"], "type I error counts")
        np.testing.assert_allclose(s.loc[col, "coverage"], a[col + "_covers"].mean())
    check(a.loc[~a.bootstrap_gate, "decision"].eq("DO NOT LAUNCH").all(), "bypassed a gate")
    dec = csv("null_decisions").set_index("decision").runs
    np.testing.assert_array_equal(a.decision.value_counts().reindex(dec.index, fill_value=0), dec)
    inter = csv("interaction_runs")
    check(
        inter.groupby("profile").seed.nunique().eq(cfg["interaction_runs"]).all(), "seed mismatch"
    )
    ip = inter.pivot(index="seed", columns="profile", values="estimated_gap")
    check((ip.original + 1e-12 >= ip.reversed).all(), "common random number check failed")
    np.testing.assert_allclose(inter.query("profile=='equal_itt'").true_gap, 0)
    z = csv("segments")
    np.testing.assert_allclose(z.q * (1 - z.base), z.true_itt)
    stress = csv("stress_grid")
    check(
        len(stress) == 729 and not stress.duplicated(list(stress.columns[:6])).any(),
        "grid size or keys",
    )
    check(
        (stress.natural_redemptions + stress.added_orders <= stress.claims).all(), "double coupon"
    )
    np.testing.assert_allclose(
        stress.added_gross * stress.margin * (1 - stress.advanced_share)
        - stress.natural_cost
        - stress.added_cost,
        stress.contribution,
        atol=1e-7,
    )
    check(
        csv("leakage")
        .groupby("population")
        .delta_rpu.apply(lambda x: x.is_monotonic_decreasing)
        .all(),
        "fixed outcome costs must not raise revenue",
    )
    arms = csv("five_arms")
    check(
        arms.n.sum() == z.query("profile=='original' and segment=='new'").n.iloc[0],
        "new cohort lost users",
    )
    check(arms.loc[0, "cost_per_assigned"] == 0, "cost on control")
    np.testing.assert_allclose(
        arms.itt.iloc[1:],
        arms.contribution_per_assigned.iloc[1:] - arms.contribution_per_assigned.iloc[0],
    )
    print(f"PASS: {len(m['outputs'])} hashes, V2.1–V2.4 cross-checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v2")
    verify(parser.parse_args().out)
