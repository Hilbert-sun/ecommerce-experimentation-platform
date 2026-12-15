"""Run V2 against V1 artifacts, verifying the published baseline before stress testing."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from ecommerce_experiment.config import load_config, project_path
from ecommerce_experiment.v2 import audit, costs, rehearsal, segments


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def run(root, out):
    v1 = load_config()
    config = project_path("configs", "v2.yaml")
    v2 = yaml.safe_load(config.read_text())
    cohort = pd.read_parquet(root / "experiment_cohort")
    if not cohort.user_id.is_unique or cohort.user_id.isna().any():
        raise ValueError("Cohort must be one row per identified exposed user")
    if not (cohort.exposed == 1).all() or len(cohort) != 163858:
        raise ValueError("This protocol is pinned to the October 2019 V1 cohort")
    if not (cohort.purchased.eq(1) == cohort.order_proxies.gt(0)).all():
        raise ValueError("Purchase and order proxy are inconsistent")
    quality = json.loads((root / "data_quality.json").read_text())
    if quality["event_count"] != 5099262 or quality["user_count"] != 361797:
        raise ValueError("Unexpected V1 source totals")
    published = project_path("data", "dashboard", "metric_summary.csv")
    case = costs.check_baseline(cohort, v1, published, out)
    ledger = costs.baskets(root, v1["periods"])
    x = case.merge(ledger, on="user_id", validate="1:1")
    if len(x) != len(case) or len(ledger) != len(case):
        raise ValueError("View cohort mismatch")
    np.testing.assert_allclose(x.check_revenue, x.natural, rtol=1e-9, atol=1e-7)
    print("V1 parity passed; starting V2.1")
    audit.run(cohort, v1, v2, out)
    print("V2.2 paired intervention checks")
    segments.run(cohort, v1, v2, out)
    print("V2.3 cost stress test")
    costs.leakage(x, v2, out)
    costs.stress(x, v2, out)
    print("V2.4 offline rehearsal")
    rehearsal.run(x, v2, out)
    keys = [
        "user_id",
        "purchased",
        "gross_revenue",
        "order_proxies",
        "pre_event_count",
        "pre_revenue",
    ]
    canonical = cohort[keys].sort_values("user_id").to_csv(index=False, float_format="%.6f")
    manifest = dict(
        mode="offline semi-synthetic",
        quality=quality,
        cohort_rows=len(cohort),
        new_excluded_early_amount_users=int(
            ((x.customer_type == "new") & (x.natural - x.post_value > 1e-7)).sum()
        ),
        cohort_fingerprint=hashlib.sha256(canonical.encode()).hexdigest(),
        v1_config=sha(project_path("configs", "project.yaml")),
        v2_config=sha(config),
        python=platform.python_version(),
        dependencies={
            a: version(a)
            for a in ["pandas", "numpy", "scipy", "statsmodels", "duckdb", "pyarrow", "PyYAML"]
        },
        outputs={p.name: sha(p) for p in sorted(out.glob("*.csv"))},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=project_path("data", "processed"))
    parser.add_argument("--out", type=Path, default=project_path("reports", "v2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as folder:
        temp = Path(folder)
        run(args.processed.resolve(), temp)
        for f in sorted(temp.glob("*.csv")) + [temp / "manifest.json"]:
            f.replace(args.out / f.name)
    print("Completed, see", args.out)
