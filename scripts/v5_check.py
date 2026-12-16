"""Independent row holdout for a follow-up suggested by the coverage curve."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ecommerce_experiment.v4 import datasets
from ecommerce_experiment.v5.experiment import mask, value
from ecommerce_experiment.v5.network import SEEDS, Outcomes, uplift

ROOT = Path(__file__).resolve().parents[1]


def indices():
    n = 13979592
    used = np.zeros(n, bool)
    used[np.random.default_rng(datasets.SEED).choice(n, 1500000, replace=False)] = True
    v5 = np.random.default_rng(5101).choice(np.flatnonzero(~used), 1000000, replace=False)
    used[v5] = True
    check = np.random.default_rng(5102).choice(np.flatnonzero(~used), 1000000, replace=False)
    assert used.sum() == 2500000 and not used[check].any()
    return check


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.out
    assert json.loads((root / "run.json").read_text())["criteo"]["selected"] == "DragonNet"
    raw = datasets.sample_criteo(args.ads)
    keep = np.zeros(13979592, bool)
    keep[indices()] = True
    parts = []
    k = 0
    for a in pd.read_csv(args.ads, chunksize=200000, dtype=np.float32):
        parts.append(a.loc[keep[k : k + len(a)]])
        k += len(a)
    ch = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=5102)
    assert len(ch) == 1000000
    tr = raw.iloc[:300000]
    # Retain the first V4 test block to check control method identity.
    zz = pd.concat([raw.iloc[500000:], ch])[datasets.ADS_X].to_numpy(dtype=float)
    with TemporaryDirectory(prefix="v5-confirm-") as folder:
        np.savez(
            Path(folder) / "input.npz",
            x=tr[datasets.ADS_X].to_numpy(dtype=float),
            t=tr.treatment.to_numpy(bool),
            y=tr.visit.to_numpy(float),
            z=zz,
        )
        subprocess.run(
            [sys.executable, "-m", "ecommerce_experiment.v5.references", folder], check=True
        )
        with np.load(Path(folder) / "ref.npz") as z:
            scores = {k: z[k] for k in ["Forest", "Response"]}
    nets = []
    for seed in SEEDS:
        ck = torch.load(args.local / f"criteo_{seed}.pt", weights_only=True, map_location="cpu")
        assert ck["model"] == "DragonNet" and ck["columns"] == datasets.ADS_X
        m = Outcomes(12, ck["model"])
        m.load_state_dict(ck["state"])
        nets.append(uplift(m, zz, ck["center"].numpy(), ck["scale"].numpy()))
    scores["DragonNet"] = np.mean(nets, axis=0)
    t, y = ch.treatment.to_numpy(bool), ch.visit.to_numpy(float)
    conversion = ch.conversion.to_numpy(float)
    rows = []
    old = pd.read_csv(root / "criteo_metrics.csv")
    for share in [0.1, 0.2, 0.4]:
        for model, s in scores.items():
            check = value(
                raw.treatment.to_numpy(bool)[500000:],
                raw.visit.to_numpy(float)[500000:],
                mask(s[:1000000], share),
            )[0]
            source = old.loc[
                (old.model == model) & (old.split == "test") & (old.share == share), "gain"
            ].item()
            np.testing.assert_allclose(check, source, atol=1e-7)
        dp = mask(scores["DragonNet"][1000000:], share)
        for ref in ["Forest", "Response"]:
            bp = mask(scores[ref][1000000:], share)
            for kind, obs in [("visit", y), ("conversion", conversion)]:
                d, lo, hi = value(t, obs, dp - bp)
                rows.append(
                    dict(
                        share=share,
                        outcome=kind,
                        reference=ref,
                        n=len(t),
                        treated=int(t.sum()),
                        overlap=int((dp * bp).sum()),
                        dragon=value(t, obs, dp)[0],
                        baseline=value(t, obs, bp)[0],
                        delta=d,
                        low=lo,
                        high=hi,
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(root / "quota_check.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ads", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v5")
    parser.add_argument("--local", type=Path, default=ROOT / "data/processed/v5")
    run(parser.parse_args())
