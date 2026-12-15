"""Observed assignment contrasts per 10,000 eligible people, including unselected rows."""

import numpy as np

from .datasets import SEED


def rank(score):
    if not np.isfinite(score).all():
        raise ValueError("Non-finite scores")
    return np.lexsort((np.random.default_rng(SEED).random(len(score)), -score))


def policy(order, share):
    n = len(order)
    k = round(n * share)
    w = np.zeros(n)
    w[order[:k]] = 1
    return w


def value(t, y, w):
    """Difference of means within randomized arms. w may be a paired policy difference."""
    v = w * y * 1e4
    a, b = v[t], v[~t]
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - 1.96 * se, d + 1.96 * se


def curves(t, y, order):
    """Unnormalized policy gain curve; centered area is our Qini convention."""
    contrib = y * np.where(t, 1 / t.sum(), -1 / (~t).sum()) * 1e4
    gain = np.r_[0, np.cumsum(contrib[order])]
    area = np.trapz(gain, dx=1 / len(t))
    return area, area - gain[-1] / 2


def scores_at(t, y, preds, oracle=None, shares=(0.1, 0.2, 0.4)):
    rows = []
    for name, scores in preds.items():
        order = rank(scores)
        area, qini = curves(t, y, order)
        for share in shares:
            w = policy(order, share)
            gain, low, high = value(t, y, w)
            row = dict(
                model=name,
                share=share,
                selected=int(w.sum()),
                gain=gain,
                lo=low,
                hi=high,
                uplift_at_k=gain / 1e4 / w.mean(),
                auuc=area,
                qini=qini,
            )
            if oracle is not None:
                row["expected_gain_sim"] = float((oracle * w).mean() * 1e4)
                if name != "Response":
                    row["root_pehe_proxy"] = float(np.sqrt(((scores - oracle) ** 2).mean()))
            rows.append(row)
    for share in shares:
        q = round(share * len(y)) / len(y)
        gain, low, high = value(t, y, q)
        row = dict(
            model="Random",
            share=share,
            selected=round(share * len(y)),
            gain=gain,
            lo=low,
            hi=high,
            uplift_at_k=gain / q / 1e4,
            auuc=value(t, y, 1)[0] / 2,
            qini=0.0,
        )
        if oracle is not None:
            row["expected_gain_sim"] = oracle.mean() * q * 1e4
        rows.append(row)
    return rows


def select(rows):
    # The selected uplift method is compared to fixed Response and Random references.
    eligible = [r for r in rows if r["share"] == 0.2 and r["model"] not in ("Response", "Random")]
    return max(eligible, key=lambda r: r["gain"])["model"]
