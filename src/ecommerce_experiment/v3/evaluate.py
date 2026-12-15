"""Metrics with exact quotas and repeatable, label-independent tie breaking."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .models import SEED


def top(scores, fraction=0.2):
    v = np.asarray(scores)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all() or not 0 < fraction <= 1:
        raise ValueError("Invalid score or coverage")
    # Frame sorted by user ID before prediction. Randomize ties, not the scores.
    tie = np.random.default_rng(SEED).random(len(v))
    k = max(1, round(fraction * len(v)))
    return np.lexsort((tie, -v))[:k]


def evaluate(y, p, fraction=0.2):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p)
    if len(y) != len(p) or not np.isin(y, [0, 1]).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid predictions")
    idx = top(p, fraction)
    hit = int(y[idx].sum())
    return dict(
        n=len(y),
        buyers=int(y.sum()),
        base=y.mean(),
        quota=len(idx),
        hits=hit,
        precision=hit / len(idx),
        recall=hit / y.sum(),
        lift=hit / len(idx) / y.mean(),
        AP=average_precision_score(y, p),
        AUC=roc_auc_score(y, p),
        logloss=log_loss(y, p),
        brier=brier_score_loss(y, p),
        mean_prediction=p.mean(),
    )


def choose(metrics):
    # Primary metric is Precision at fixed 20% capacity. AP breaks an exact tie.
    return max(metrics, key=lambda k: (metrics[k]["precision"], metrics[k]["AP"]))


def segment_metrics(frame, scores, fit_users):
    masks = {
        "no_7d_history": frame.events == 0,
        "has_7d_history": frame.events > 0,
        "seen_in_train": frame.user_id.isin(fit_users),
        "unseen_in_train": ~frame.user_id.isin(fit_users),
        "before_Oct28": frame.t.dt.day < 28,
        "from_Oct28": frame.t.dt.day >= 28,
    }
    rows = []
    for key, mask in masks.items():
        rows.append(dict(scope=key, **evaluate(frame.target[mask], scores[mask])))
    return pd.DataFrame(rows)


def daily(frame, scores):
    rows = []
    for date, group in frame.groupby(frame.t.dt.date):
        rows.append(dict(date=date, **evaluate(group.target, scores[group.index])))
    return pd.DataFrame(rows)


def uncertainty(y, p, q):
    """Paired conditional bootstrap; fixed trained models and observed test lists."""
    y = np.asarray(y, int)
    ia = np.zeros(len(y), bool)
    ib = ia.copy()
    ia[top(p)] = True
    ib[top(q)] = True
    # Multinomial resampling of the eight joint membership/label cells
    cells = 4 * ia + 2 * ib + y
    probs = np.bincount(cells, minlength=8) / len(y)
    draws = np.random.default_rng(SEED).multinomial(len(y), probs, 2000)
    a = draws[:, [5, 7]].sum(1) / draws[:, 4:].sum(1)
    b = draws[:, [3, 7]].sum(1) / draws[:, [2, 3, 6, 7]].sum(1)
    return dict(
        overlap=int((ia & ib).sum()),
        delta=float(y[ia].mean() - y[ib].mean()),
        low=float(np.quantile(a - b, 0.025)),
        high=float(np.quantile(a - b, 0.975)),
    )
