"""Rebuild all three windows, select on validation, then evaluate on October 24-30."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ecommerce_experiment.v3.data import BLOCKS, ROOT, SQL, build, features
from ecommerce_experiment.v3.evaluate import (
    choose,
    daily,
    evaluate,
    segment_metrics,
    top,
    uncertainty,
)
from ecommerce_experiment.v3.models import SEED, candidates


def explain_tree(name, model, x, out):
    if name == "XGBoost":
        values = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
    else:
        values = model.booster_.predict(x, pred_contrib=True)
    score = 1 / (1 + np.exp(-values.sum(axis=1)))
    np.testing.assert_allclose(score, model.predict_proba(x)[:, 1], atol=0.00002)
    importance = pd.DataFrame(
        {"feature": x.columns, "mean_abs_shap_logit": np.abs(values[:, :-1]).mean(axis=0)}
    )
    importance.sort_values("mean_abs_shap_logit", ascending=False).to_csv(
        out / "tree_shap.csv", index=False
    )


def run(processed, out, local):
    out.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    frames = build(processed)
    overview = []
    for split, d in frames.items():
        overview.append(
            dict(
                split=split,
                users=len(d),
                buyers=int(d.target.sum()),
                rate=d.target.mean(),
                no_history=int(d.events.eq(0).sum()),
                first=d.t.min(),
                last=d.t.max(),
                horizon_ends=d.t.max() + pd.Timedelta(days=1),
            )
        )
    pd.DataFrame(overview).to_csv(out / "cohorts.csv", index=False)
    tr, va, te = (frames[k] for k in BLOCKS)
    train = features(tr)
    val = features(va)
    models = candidates()
    metrics = {}
    for name, model in models.items():
        print("Fit", name, flush=True)
        model.fit(train, tr.target.to_numpy(dtype=int))
        metrics[name] = evaluate(va.target, model.predict_proba(val)[:, 1])
    selected = choose(metrics)
    tree = choose({k: metrics[k] for k in ("XGBoost", "LightGBM")})
    print("Frozen by validation:", selected, "SHAP reference:", tree, flush=True)
    pd.DataFrame(metrics).T.rename_axis("model").to_csv(out / "validation.csv")
    pd.DataFrame({"epoch": range(1, 13), "train_BCE": models["MLP"].loss_curve}).to_csv(
        out / "mlp_loss.csv", index=False
    )
    joblib.dump(
        {"name": selected, "columns": list(train.columns), "estimator": models[selected]},
        local / "chosen.joblib",
        compress=3,
    )
    test = features(te)
    y = te.target.to_numpy(int)
    scores = {k: m.predict_proba(test)[:, 1] for k, m in models.items()}
    p = scores[selected]
    if selected == "XGBoost":
        models[selected].save_model(local / "purchase_xgb.json")
        reloaded = xgb.XGBClassifier(n_jobs=1)
        reloaded.load_model(local / "purchase_xgb.json")
        np.testing.assert_allclose(reloaded.predict_proba(test)[:, 1], p)
    e_top = top(p)
    contrasts = [
        dict(reference=k, hit_diff=int(y[e_top].sum() - y[top(v)].sum()), **uncertainty(y, p, v))
        for k, v in scores.items()
        if k != selected
    ]
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)
    np.testing.assert_allclose(
        joblib.load(local / "chosen.joblib")["estimator"].predict_proba(test)[:, 1], p
    )
    results = {k: evaluate(y, v) for k, v in scores.items()}
    results["constant_prior"] = evaluate(y, np.full(len(y), tr.target.mean()))
    pd.DataFrame(results).T.rename_axis("model").to_csv(out / "test.csv")
    segment_metrics(te, p, tr.user_id).to_csv(out / "segments.csv", index=False)
    daily(te, p).to_csv(out / "daily.csv", index=False)
    pd.DataFrame([dict(fraction=f, **evaluate(y, p, f)) for f in [0.05, 0.10, 0.20, 0.40]]).to_csv(
        out / "quota.csv", index=False
    )
    bins = pd.DataFrame(dict(y=y, p=p))
    bins["decile"] = pd.qcut(bins.p, 10, labels=False, duplicates="drop")
    bins.groupby("decile").agg(n=("y", "size"), score=("p", "mean"), rate=("y", "mean")).to_csv(
        out / "calibration.csv"
    )
    # One variable family removed at a time. Fixed selected model settings, no re-selection.
    groups = {
        "without_product_history": [c for c in train if "product_" in c],
        "without_cart": [c for c in train if "cart" in c],
        "without_personal_history": [
            c
            for c in train
            if "product_" not in c
            and c not in ["entry_price", "hour_utc", "weekend", "brand_missing"]
        ],
    }
    ablations = []
    for group, remove in groups.items():
        m = candidates()[selected]
        m.fit(train.drop(columns=remove), tr.target.to_numpy(int))
        pred = m.predict_proba(test.drop(columns=remove))[:, 1]
        ablations.append(dict(spec=group, removed=len(remove), **evaluate(y, pred)))
    pd.DataFrame(ablations).to_csv(out / "ablations.csv", index=False)
    sample = test.sample(n=min(5000, len(test)), random_state=SEED)
    explain_tree(tree, models[tree], sample, out)
    summary = {
        "selected": selected,
        "tree_shap_reference": tree,
        "shap_sample": len(sample),
        "selection": "validation Precision@20%, then AP",
        "features": list(train.columns),
        "vs_LR": uncertainty(y, p, scores["LR"]),
        "seed": SEED,
        "sql_sha256": hashlib.sha256(SQL.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in [
                "pandas",
                "numpy",
                "scipy",
                "duckdb",
                "scikit-learn",
                "torch",
                "xgboost",
                "lightgbm",
                "pyarrow",
                "joblib",
            ]
        },
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(pd.DataFrame(results).T.round(5).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v3")
    parser.add_argument("--local", type=Path, default=ROOT / "data/processed/v3")
    args = parser.parse_args()
    run(args.processed, args.out, args.local)
