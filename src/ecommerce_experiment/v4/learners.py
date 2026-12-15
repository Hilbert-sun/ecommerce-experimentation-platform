"""Fixed learner menu. All nuisance and effect fits use the training split only."""

import numpy as np
from econml.grf import CausalForest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import StratifiedKFold

from .datasets import SEED


def estimate(x, t, y, z):
    """Return x-only policy scores on z. Treatment and outcome on z are never supplied."""
    opts = dict(
        n_estimators=85,
        num_leaves=12,
        learning_rate=0.055,
        min_child_samples=max(95, len(x) // 900),
        reg_lambda=5.0,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        random_state=SEED,
        n_jobs=2,
    )
    e = t.mean()

    def fit_prob(xx, yy):
        return LGBMClassifier(**opts).fit(xx, yy).booster_

    def mu(rows, values):
        return fit_prob(x[rows], y[rows]).predict(values, num_threads=2)

    def reg(rows, label):
        model = LGBMRegressor(**opts).fit(x[rows], label)
        return model.booster_.predict(z, num_threads=2)

    def with_arm(data, a):
        return np.column_stack((data, np.broadcast_to(a, len(data))))

    pooled = fit_prob(with_arm(x, t), y)
    s = pooled.predict(with_arm(z, 1), num_threads=2) - pooled.predict(
        with_arm(z, 0), num_threads=2
    )
    m0 = fit_prob(x[~t], y[~t])
    m1 = fit_prob(x[t], y[t])
    p0 = m0.predict(z, num_threads=2)
    p1 = m1.predict(z, num_threads=2)
    d0 = m1.predict(x[~t], num_threads=2) - y[~t]
    d1 = y[t] - m0.predict(x[t], num_threads=2)
    xtau = e * reg(~t, d0) + (1 - e) * reg(t, d1)
    # Cross-fit nuisance predictions. Use random-assignment probability from each training fold.
    dr = np.empty(len(x))
    for train, hold in StratifiedKFold(3, shuffle=True, random_state=SEED).split(x, t):
        prob = t[train].mean()
        a = mu(train[~t[train]], x[hold])
        b = mu(train[t[train]], x[hold])
        dr[hold] = b - a + np.where(t[hold], (y[hold] - b) / prob, -(y[hold] - a) / (1 - prob))
    dtau = reg(np.arange(len(x)), dr)
    cf = CausalForest(
        n_estimators=80,
        max_depth=7,
        min_samples_leaf=max(80, len(x) // 1000),
        max_samples=0.4,
        random_state=SEED,
        honest=True,
        inference=False,
        n_jobs=2,
    )
    cf.fit(x, t.astype(float).reshape(-1, 1), y.astype(float))
    ftau = cf.predict(z).ravel()
    return {"Response": p1, "S": s, "T": p1 - p0, "X": xtau, "DR": dtau, "Forest": ftau}
