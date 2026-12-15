"""Seven policies on three separate populations. Outputs are aggregate only."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from ecommerce_experiment.v4 import datasets
from ecommerce_experiment.v4.learners import estimate
from ecommerce_experiment.v4.policy import policy, rank, scores_at, select, value


def evaluate_dataset(name, source, out):
    print("Starting", name, flush=True)
    x, t, y, other, oracle, (tr, va, te) = getattr(datasets, name)(source)
    if len(np.unique(np.r_[tr, va, te])) != len(x) or len(tr) + len(va) + len(te) != len(x):
        raise ValueError("Not a partition")
    if set(x.columns) & {
        "user_id",
        "exposure",
        "treatment",
        "conversion",
        "visit",
        "segment",
        "purchased",
    }:
        raise ValueError("Leakage")
    t = np.asarray(t, bool)
    y = np.asarray(y, float)
    meta = []
    for stage, indices in [("train", tr), ("validation", va), ("test", te)]:
        z = t[indices]
        b = y[indices]
        meta.append(
            dict(
                split=stage,
                n=len(indices),
                treated=z.sum(),
                control=(~z).sum(),
                rate_t=b[z].mean(),
                rate_c=b[~z].mean(),
            )
        )
    matrix = np.ascontiguousarray(x, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid features")
    print("Training", name, len(tr), flush=True)
    preds = estimate(matrix[tr], t[tr], y[tr], matrix[np.r_[va, te]])
    val = {k: s[: len(va)] for k, s in preds.items()}
    test = {k: s[len(va) :] for k, s in preds.items()}
    rows = scores_at(t[va], y[va], val)
    chosen = select(rows)
    print("Frozen selection", chosen, flush=True)
    warm = pd.DataFrame(rows)
    warm.to_csv(out / f"{name}_validation.csv", index=False)
    target = np.asarray(oracle)[te] if oracle is not None else None
    results = pd.DataFrame(scores_at(t[te], y[te], test, target))
    results.to_csv(out / f"{name}_test.csv", index=False)
    c = policy(rank(test[chosen]), 0.2)
    base = policy(rank(test["Response"]), 0.2)
    checks = []
    for outcome, v in dict(primary=y, **other).items():
        for ref, w in [("Response", base), ("Random", c.mean()), ("None", 0.0)]:
            a, b, h = value(t[te], np.asarray(v, float)[te], c - w)
            checks.append(
                dict(
                    dataset=name,
                    chosen=chosen,
                    outcome=outcome,
                    reference=ref,
                    delta=a,
                    low=b,
                    high=h,
                )
            )
    detail = dict(
        model=chosen,
        columns=list(x.columns),
        splits=meta,
        overlap=int(np.dot(c, base)),
        assigned_in_top=int(t[te] @ c),
    )
    return detail, checks


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        seed=datasets.SEED,
        python=platform.python_version(),
        versions={
            p: version(p)
            for p in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "lightgbm",
                "econml",
                "pyarrow",
                "pyyaml",
            ]
        },
    )
    records = []
    for name, source in [("rees", args.processed), ("hillstrom", args.hill), ("criteo", args.ads)]:
        meta[name], contrasts = evaluate_dataset(name, source, out)
        records += contrasts
    pd.DataFrame(records).to_csv(out / "paired.csv", index=False)
    (out / "run.json").write_text(json.dumps(meta, default=lambda v: v.item(), indent=2) + "\n")
    print("All three cohorts complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--hill", required=True, type=Path)
    parser.add_argument("--ads", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/v4"))
    run(parser.parse_args())
