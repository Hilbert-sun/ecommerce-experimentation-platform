"""Cross-check the seven aggregate V4 result tables without private inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "reports/v4"
meta = json.loads((out / "run.json").read_text())
paired = pd.read_csv(out / "paired.csv", keep_default_na=False)
for name in ["rees", "hillstrom", "criteo"]:
    info = meta[name]
    choice = info["model"]
    assert not {"treatment", "exposure", "user_id", "purchased", "visit", "conversion"} & set(
        info["columns"]
    )
    for stage in ["validation", "test"]:
        df = pd.read_csv(out / f"{name}_{stage}.csv")
        split = next(s for s in info["splits"] if s["split"] == stage)
        assert len(df) == 21 and not df.duplicated(["model", "share"]).any()
        assert ((df.share * split["n"]).round() == df.selected).all()
        assert df.groupby("model").size().eq(3).all()
        r = df[df.model == "Random"]
        np.testing.assert_allclose(
            r.gain, 1e4 * (split["rate_t"] - split["rate_c"]) * r.selected / split["n"]
        )
        np.testing.assert_allclose(df.qini, df.auuc - r.auuc.iloc[0], atol=1e-6)
        values = df[df.share == 0.2].set_index("model").gain
        if stage == "validation":
            assert values.drop(["Random", "Response"]).idxmax() == choice
        else:
            for ref in ("Random", "Response"):
                line = paired.query(
                    "dataset==@name and outcome=='primary' and reference==@ref"
                ).iloc[0]
                np.testing.assert_allclose(line.delta, values[choice] - values[ref])
                assert line.low < line.delta < line.high
            print(name, choice, "PASS")
