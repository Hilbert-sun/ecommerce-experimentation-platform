"""Use V4's exact treatment, preprocessing, ranking and policy evaluation contracts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ecommerce_experiment.v4 import datasets
from ecommerce_experiment.v4.policy import curves, policy, rank, value

from .network import ABLATIONS, CORE, SEEDS, Outcomes, fit, uplift


def ads(path):
    d = datasets.sample_criteo(path)
    # Replicate the exact V4 row draw, then draw exclusively from its complement.
    n = 13979592
    prior = np.random.default_rng(datasets.SEED).choice(n, len(d), replace=False)
    unused = np.ones(n, bool)
    unused[prior] = False
    reserve = np.random.default_rng(5101).choice(np.flatnonzero(unused), 1000000, replace=False)
    mask = np.zeros(n, bool)
    mask[reserve] = True
    assert not mask[prior].any()
    extra = []
    k = 0
    for f in pd.read_csv(path, chunksize=200000, dtype=np.float32):
        extra.append(f.loc[mask[k : k + len(f)]])
        k += len(f)
    new = pd.concat(extra, ignore_index=True).sample(frac=1, random_state=5101)
    assert len(new) == 1000000 and len(d) == 1500000
    all_rows = pd.concat((d, new), ignore_index=True)
    return (
        all_rows[datasets.ADS_X],
        all_rows.treatment,
        all_rows.visit,
        {"conversion": all_rows.conversion},
        None,
        (
            np.arange(300000),
            np.arange(300000, 500000),
            np.arange(500000, 1500000),
            np.arange(1500000, 2500000),
        ),
    )


def mask(score, share=0.2):
    return policy(rank(score), share)


def run_one(name, source, base, out, local):
    print("Prepare", name, flush=True)
    X, t, y, aux, oracle, parts = {
        "hillstrom": datasets.hillstrom,
        "rees": datasets.rees,
        "criteo": ads,
    }[name](source)
    tr, va, te, *new = parts
    prior = json.loads((base / "run.json").read_text())[name]
    assert list(X) == prior["columns"] and np.array_equal(
        np.sort(np.concatenate(parts)), np.arange(len(X))
    )
    x = np.ascontiguousarray(X, dtype=float)
    assert np.isfinite(x).all()
    t = np.asarray(t, bool)
    y = np.asarray(y, float)
    sets = dict(validation=va, test=te)
    if new:
        sets["fresh"] = new[0]
    indices = np.concatenate(list(sets.values()))
    zz = x[indices]
    # Recreate frozen V4 references; do not select another V4 method on the new rows.
    ref = prior["model"]
    with TemporaryDirectory(prefix="coupon-reference-") as folder:
        np.savez(Path(folder) / "input.npz", x=x[tr], t=t[tr], y=y[tr], z=zz)
        subprocess.run(
            [sys.executable, "-m", "ecommerce_experiment.v5.references", folder], check=True
        )
        with np.load(Path(folder) / "ref.npz") as old:
            scores = {key: old[key] for key in ("Response", ref)}
    seeds = []
    core_predictions = {}
    validation = {}
    snapshots = {}
    variants = CORE + ABLATIONS if new else CORE + ("Independent",)
    for model_name in variants:
        ensemble = []
        for seed in SEEDS:
            model, mu, sd, history, epoch, size, treated = fit(
                x[tr], t[tr], y[tr], x[va], t[va], y[va], model_name, seed
            )
            s = uplift(model, zz, mu, sd)
            ensemble.append(s)
            a = value(t[va], y[va], mask(s[: len(va)]))[0]
            seeds.append(
                dict(
                    model=model_name,
                    seed=seed,
                    epoch=epoch,
                    n=size,
                    treated=treated,
                    validation_bce=history[epoch - 1][2],
                    valid_gain=a,
                    parameters=sum(p.numel() for p in model.parameters()),
                )
            )
            if model_name in CORE:
                snapshots[model_name, seed] = (model.state_dict(), mu, sd)
                core_predictions[model_name, seed] = s
        scores[model_name] = np.mean(ensemble, axis=0)
        validation[model_name] = value(t[va], y[va], mask(scores[model_name][: len(va)]))[0]
        print(name, model_name, round(validation[model_name], 3), flush=True)
    selected = max(CORE, key=validation.get)
    print("Locked before test evaluation:", name, selected, flush=True)
    # Checkpoint the selected ensemble. No input data or scores are saved.
    restored = []
    for seed in SEEDS:
        state, mu, sd = snapshots[selected, seed]
        file = local / f"{name}_{seed}.pt"
        torch.save(
            dict(
                model=selected,
                columns=list(X),
                state=state,
                center=torch.tensor(mu),
                scale=torch.tensor(sd),
            ),
            file,
        )
        w = torch.load(file, weights_only=True, map_location="cpu")
        model = Outcomes(len(w["columns"]), w["model"])
        model.load_state_dict(w["state"])
        restored.append(uplift(model, zz, w["center"].numpy(), w["scale"].numpy()))
    np.testing.assert_allclose(np.mean(restored, axis=0), scores[selected], atol=1e-7)
    # Only after locking the representative can test and fresh labels enter evaluation.
    results = []
    contrasts = []
    offset = 0
    sizes = {}
    for split, idx in sets.items():
        where = slice(offset, offset + len(idx))
        offset += len(idx)
        ty, yy = t[idx], y[idx]
        sizes[split] = dict(
            n=len(idx),
            treated=int(ty.sum()),
            base=float(yy[~ty].mean()),
            active=float(yy[ty].mean()),
        )
        weights = {}
        if split != "validation":
            for record in seeds:
                if record["model"] in CORE:
                    raw = core_predictions[record["model"], record["seed"]][where]
                    record[split + "_gain"] = value(ty, yy, mask(raw))[0]
        for key, s in scores.items():
            raw = s[where]
            order = rank(raw)
            area, qini = curves(ty, yy, order)
            for share in (0.1, 0.2, 0.4) if key in (*CORE, "Response", ref) else (0.2,):
                w = policy(order, share)
                if share == 0.2:
                    weights[key] = w
                g, lower, h = value(ty, yy, w)
                row = dict(
                    dataset=name,
                    split=split,
                    model=key,
                    share=share,
                    selected=int(w.sum()),
                    gain=g,
                    low=lower,
                    high=h,
                    auuc=area,
                    qini=qini,
                )
                if oracle is not None:
                    truth = np.asarray(oracle)[idx]
                    row["expected_gain_sim"] = float((w * truth).mean() * 1e4)
                    if key != "Response":
                        row["root_pehe_proxy"] = np.sqrt(((truth - raw) ** 2).mean())
                results.append(row)
        main = weights[selected]
        for label, v in dict(primary=y, **aux).items():
            for other, arr in {**weights, "Random": main.mean(), "NoAction": 0.0}.items():
                if other == selected:
                    continue
                gain, low, high = value(ty, np.asarray(v, float)[idx], main - arr)
                contrasts.append(
                    dict(
                        dataset=name,
                        split=split,
                        model=selected,
                        outcome=label,
                        reference=other,
                        overlap=int((arr * main).sum()) if other in weights else None,
                        delta=gain,
                        low=low,
                        high=high,
                    )
                )
    df = pd.DataFrame(results)
    prior_test = pd.read_csv(base / f"{name}_test.csv")
    for key in ("Response", ref):
        orig = prior_test.loc[(prior_test.model == key) & (prior_test.share == 0.2), "gain"].iloc[0]
        observed = df.query("model==@key and share==.2 and split=='test'").gain.iloc[0]
        np.testing.assert_allclose(orig, observed, atol=1e-7)
    df.to_csv(out / f"{name}_metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / f"{name}_contrasts.csv", index=False)
    pd.DataFrame(seeds).to_csv(out / f"{name}_fits.csv", index=False)
    return dict(
        selected=selected,
        v4=ref,
        sizes=sizes,
        features=list(X),
        partition_hashes=[hashlib.sha256(p.tobytes()).hexdigest() for p in parts],
    )
