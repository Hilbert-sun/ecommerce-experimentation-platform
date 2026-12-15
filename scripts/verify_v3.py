"""Verify saved V3 aggregates; no model or private files needed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify(out):
    def read(name):
        return pd.read_csv(out / f"{name}.csv")

    meta = json.loads((out / "run.json").read_text())
    assert (
        meta["sql_sha256"]
        == hashlib.sha256((ROOT / "sql/v3_purchase.sql").read_bytes()).hexdigest()
    )
    c = read("cohorts")
    assert list(c.split) == ["train", "validation", "test"]
    assert (
        pd.to_datetime(c.horizon_ends).iloc[:2].to_numpy()
        < pd.to_datetime(c["first"]).iloc[1:].to_numpy()
    ).all()
    v = read("validation").sort_values(["precision", "AP"], ascending=False)
    assert v.iloc[0].model == meta["selected"]
    s = read("test").set_index("model")
    best = s.loc[meta["selected"]]
    assert (s.n == c.users.iloc[-1]).all() and (s.buyers == c.buyers.iloc[-1]).all()
    for name in ["test", "validation", "daily", "segments", "quota", "ablations"]:
        a = read(name)
        np.testing.assert_allclose(a.precision, a.hits / a.quota)
        np.testing.assert_allclose(a.recall, a.hits / a.buyers)
        np.testing.assert_allclose(a.lift, a.precision / a.base)
        np.testing.assert_allclose(a.base, a.buyers / a.n)
    assert read("daily").buyers.sum() == best.buyers
    assert read("quota").hits.is_monotonic_increasing
    for k in ["buyers", "n"]:
        assert read("calibration").n.sum() == best.n
        assert (read("segments")[k].to_numpy().reshape(-1, 2).sum(axis=1) == best[k]).all()
    for row in read("contrasts").itertuples():
        assert row.hit_diff == best.hits - s.loc[row.reference, "hits"]
        np.testing.assert_allclose(row.delta, row.hit_diff / best.quota)
    assert set(read("tree_shap").feature) == set(meta["features"])
    print("PASS: time boundaries, validation choice, totals, ranking, slices, SHAP and contrasts")


if __name__ == "__main__":
    verify(ROOT / "reports/v3")
