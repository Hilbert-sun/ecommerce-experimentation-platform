"""Integer allocation: each contact reserves the full face amount."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


def economics(buy, eligible, cfg, below=None):
    """Expected contribution matrix for each group (or user) by face, including skip."""
    faces = np.asarray(cfg["faces"], float)
    q = np.asarray(cfg["response"], float)
    buy = np.asarray(buy, float)
    eligible = np.asarray(eligible, float)
    if not (
        faces[0] == q[0] == 0
        and len(q) == len(faces)
        and (np.diff(faces) > 0).all()
        and faces[-1] <= cfg["minimum"] <= cfg["basket_low"]
        and (eligible <= buy).all()
        and (eligible >= 0).all()
        and (buy <= 1).all()
        and ((q >= 0) & (q <= 1)).all()
    ):
        raise ValueError("Inconsistent response probabilities or basket thresholds")
    rate = cfg["claim"] * cfg["use_given_claim"]
    added = rate * (1 - buy[:, None]) * q
    if "below_minimum_response_factor" in cfg:
        factor = cfg["below_minimum_response_factor"]
        if below is None or not 0 <= factor <= 1:
            raise ValueError("Invalid threshold stress")
        added *= np.where(below, factor, 1)[:, None]
    old = rate * eligible[:, None] * (faces > 0)
    cost = (added + old) * faces
    basket = (cfg["basket_low"] + cfg["basket_high"]) / 2
    contribution = added * basket * cfg["margin"] * (1 - cfg["forward"]) - cost
    return contribution, added, cost, old * faces


def solve(counts, faces, profit, budget, cap):
    """Exact grouped multiple-choice knapsack. Also solve the LP for an upper bound."""
    counts = np.asarray(counts, int)
    f = np.asarray(faces[1:], int)
    width = len(f)
    v = profit[:, 1:].reshape(-1)
    n = len(v)
    if not np.isfinite(v).all() or budget < 0 or cap < 0 or (counts < 0).any():
        raise ValueError("Bad inputs")
    A = np.vstack(
        [np.kron(np.eye(len(counts)), np.ones(width)), np.ones(n), np.tile(f, len(counts))]
    )
    b = np.r_[counts, cap, budget]
    ub = np.where(v > 0, np.repeat(counts, width), 0)
    opt = milp(
        -v,
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), ub),
        constraints=LinearConstraint(A, -np.inf, b),
        options={"mip_rel_gap": 0.0},
    )
    lp = linprog(-v, A_ub=A, b_ub=b, bounds=np.column_stack([np.zeros(n), ub]), method="highs")
    if not opt.success or not lp.success:
        raise RuntimeError((opt.message, lp.message))
    x = np.rint(opt.x).astype(int)
    if (A @ x > b).any() or (x < 0).any() or (x > ub).any():
        raise ValueError("infeasible integer allocation")
    assert abs(x @ v + opt.fun) < 1e-5 and x @ v <= -lp.fun + 1e-5
    return x.reshape(len(counts), width), dict(
        objective=x @ v,
        lp_bound=-lp.fun,
        mip_gap=float(getattr(opt, "mip_gap", 0) or 0),
        shadow=-lp.ineqlin.marginals[-1],
    )


def assign(group, tie, counts):
    """Expand cell quotas to individual actions 0..3. Groups use a common tie breaker."""
    actions = np.zeros(len(group), int)
    for g, row in enumerate(counts):
        members = np.flatnonzero(group == g)
        members = members[np.argsort(tie[members], kind="stable")]
        start = 0
        for j, k in enumerate(row, 1):
            actions[members[start : start + k]] = j
            start += k
        if start > len(members):
            raise ValueError("Exceeded group size")
    return actions


def greedy(group, tie, faces, profit, budget, cap):
    """Take positive contribution per reserved unit, without subsequent upgrades."""
    counts = np.bincount(group, minlength=len(profit))
    plan = np.zeros_like(profit[:, 1:], dtype=int)
    ratios = profit[:, 1:] / np.asarray(faces[1:])
    for i in np.argsort(-ratios.ravel(), kind="stable"):
        g, j = np.unravel_index(i, ratios.shape)
        if ratios[g, j] <= 0:
            break
        amount = faces[j + 1]
        n = min(counts[g], cap, budget // amount)
        plan[g, j] = n
        counts[g] -= n
        cap -= n
        budget -= amount * n
    return assign(group, tie, plan)


def fixed(score, tie, face, faces, budget, cap):
    action = np.zeros(len(score), int)
    action[np.lexsort((tie, -score))[: min(cap, budget // face)]] = faces.index(face)
    return action


def maximin(counts, faces, profits, budget, cap):
    """Maximize a shared lower bound on predicted contribution over fixed scenarios."""
    width = len(faces) - 1
    n = len(counts) * width
    coef = np.stack([p[:, 1:].reshape(-1) for p in profits])
    supply = np.vstack(
        [np.kron(np.eye(len(counts)), np.ones(width)), np.ones(n), np.tile(faces[1:], len(counts))]
    )
    # Each scenario: floor <= value of its allocation.
    A = np.vstack([np.c_[supply, np.zeros(len(supply))], np.c_[-coef, np.ones(len(coef))]])
    b = np.r_[counts, cap, budget, np.zeros(len(coef))]
    result = milp(
        np.r_[np.zeros(n), -1],
        integrality=np.r_[np.ones(n), 0],
        bounds=Bounds(0, np.inf),
        constraints=LinearConstraint(A, -np.inf, b),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    x = np.rint(result.x[:-1]).astype(int)
    assert (supply @ x <= b[: len(supply)]).all() and (x >= 0).all()
    np.testing.assert_allclose(np.min(coef @ x), -result.fun, atol=1e-5)
    return x.reshape(-1, width), float(-result.fun)
