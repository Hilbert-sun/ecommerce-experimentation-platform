"""Run the prespecified three-dataset V5 benchmark on CPU."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from ecommerce_experiment.v5.experiment import run_one

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out, local = args.out, args.local
    for d in [out, local]:
        d.mkdir(parents=True, exist_ok=True)
    meta = dict(
        python=platform.python_version(),
        versions={
            p: version(p)
            for p in [
                "torch",
                "numpy",
                "pandas",
                "scikit-learn",
                "lightgbm",
                "econml",
                "scipy",
                "pyarrow",
            ]
        },
    )
    for key, path in [("rees", args.processed), ("hillstrom", args.hill), ("criteo", args.ads)]:
        meta[key] = run_one(key, path, ROOT / "reports/v4", out, local)
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("V5 complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["processed", "hill", "ads"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v5")
    parser.add_argument("--local", type=Path, default=ROOT / "data/processed/v5")
    run(parser.parse_args())
