"""Run offline V6. No individual scores or coupon recipients are exported."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch
import yaml

from ecommerce_experiment.v6.data import group_rates, load
from ecommerce_experiment.v6.mail import replay
from ecommerce_experiment.v6.study import study

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = ROOT / "configs/v6.yaml"
    cfg = yaml.safe_load(config.read_text())
    dev, test, gain = load(args.processed, args.weights, ROOT / "reports/v5")
    tab, group = group_rates(dev, test, cfg)
    cert = study(tab, group, test, cfg, out)
    replay(ROOT / "reports/v5", cfg, out)
    manifest = {
        "mode": "semi-synthetic; no live campaign",
        "v5_gain_reproduced": gain,
        "n_development": len(dev),
        "n_test": len(test),
        "python": platform.python_version(),
        "versions": {
            p: version(p) for p in ("numpy", "scipy", "pandas", "pyarrow", "torch", "scikit-learn")
        },
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "main_solver": cert,
        "files": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.csv"))
        },
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("PASS", len(test), cert)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v6")
    run(parser.parse_args())
