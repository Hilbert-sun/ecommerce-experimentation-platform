"""No model or private records required to verify saved V5 summaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "reports"
out = ROOT / "v5"
meta = json.loads((out / "run.json").read_text())
v4 = json.loads((ROOT / "v4/run.json").read_text())
for name in ("rees", "hillstrom", "criteo"):
    d = pd.read_csv(out / f"{name}_metrics.csv")
    f = pd.read_csv(out / f"{name}_fits.csv")
    c = pd.read_csv(out / f"{name}_contrasts.csv")
    selected = meta[name]["selected"]
    assert v4[name]["columns"] == meta[name]["features"]
    assert f.groupby("model").seed.nunique().eq(3).all()
    assert f.epoch.between(1, 12).all() and not f.duplicated(["model", "seed"]).any()
    assert len(f) == (24 if name == "criteo" else 12)
    table = d[d.share == 0.2].pivot(index="model", columns="split", values="gain")
    assert table.loc[["TARNet", "DragonNet", "DragonNet_TR"], "validation"].idxmax() == selected
    for split, block in d.groupby("split"):
        n = meta[name]["sizes"][split]["n"]
        assert (block.selected == (block.share * n).round()).all()
        controls = c[(c.split == split) & (c.outcome == "primary")]
        for item in controls.itertuples():
            if item.reference in ["Random", "NoAction"]:
                continue
            np.testing.assert_allclose(
                item.delta, table.loc[selected, split] - table.loc[item.reference, split], atol=1e-7
            )
            assert item.low <= item.delta <= item.high
    old = pd.read_csv(ROOT / "v4" / f"{name}_test.csv")
    for key in ["Response", meta[name]["v4"]]:
        ref = old.loc[(old.share == 0.2) & (old.model == key), "gain"].item()
        np.testing.assert_allclose(table.loc[key, "test"], ref)
    print(name, selected, "PASS")
q = pd.read_csv(out / "quota_check.csv")
assert len(q) == 12 and not q.duplicated(["share", "outcome", "reference"]).any()
assert (q.n == 1000000).all() and (q.overlap <= q.share * q.n).all()
np.testing.assert_allclose(q.delta, q.dragon - q.baseline, atol=1e-8)
assert (q.low <= q.delta).all() and (q.delta <= q.high).all()
print("Quota follow-up PASS")
