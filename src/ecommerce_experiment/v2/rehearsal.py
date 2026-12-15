"""V2.4: simulated five-arm dress rehearsal, NOT a live experiment."""

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t
from statsmodels.stats.multitest import multipletests

from ecommerce_experiment.simulation import hash_uniform

from .costs import offer_ledger

ARMS = ["control", "flat_5", "flat_10", "flat_20", "entry_rule"]


def choose_face(price, cutoffs, amounts):
    """Only the price observed at entry is used, never subsequent purchases."""
    return np.select([price < cutoffs[0], price < cutoffs[1]], amounts[1:3], default=amounts[3])


def compare(a, b, alpha):
    """Welch contrasts of independent arms. Return estimate, SE, p, lower and upper."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff = a.mean() - b.mean()
    half = t.ppf(1 - alpha / 2, dof) * se
    return diff, se, 2 * t.sf(abs(diff / se), dof), diff - half, diff + half


def run(frame, cfg, out):
    plan = cfg["second_stage"]
    x = frame.loc[frame.customer_type.eq("new")].sort_values("user_id")
    n = len(x)
    k = len(ARMS)
    seed = plan["allocation_seed"]

    def draw(label):
        return hash_uniform(x.user_id, f"phase2-{label}-{seed}")

    arm = np.floor(k * draw("assign")).astype(int).clip(0, k - 1)
    srm = chi2.sf(np.sum((np.bincount(arm, minlength=k) - n / k) ** 2 / (n / k)), k - 1)
    amounts = plan["amounts"]
    assert amounts == [0, 5, 10, 20] and len(plan["incremental_if_used"]) == 4
    minimum = plan["basket_floor"]
    _, _, c, r, margin, _ = cfg["offer"]["base"]
    alpha = plan["family_alpha"]
    adj = alpha / (k - 1)
    y = x.post_value.to_numpy()
    basket = x.post_basket.to_numpy()
    m0 = margin * y
    # Common uniforms across potential policies. Users observe only their assigned offer.
    claims = draw("claim") < c
    use = draw("redeem") < r
    impulse = draw("extra")
    # Approximate synthetic added basket above the qualifying threshold.
    # Uniform [floor, 3*floor); does not depend on observed future order size.
    proposed = minimum * (1 + 2 * draw("basket"))
    faces = [np.full(n, v, dtype=float) for v in amounts]
    faces.append(choose_face(x.entry_price.to_numpy(), plan["entry_price_cutoffs"], amounts))
    rows = []
    for j, face in enumerate(faces):
        rate = np.interp(face, amounts, plan["incremental_if_used"])
        extra = np.where(impulse < rate, proposed, 0.0)
        inc, old, added = offer_ledger(basket, extra, face, minimum, claims, use)
        cost = old + added
        gross = y + inc
        net = gross - cost
        contrib = margin * gross - cost
        if j == 0:
            np.testing.assert_array_equal(contrib, m0)
        idx = arm == j
        if not j:
            ref = contrib[idx]
        rows.append(
            dict(
                arm=ARMS[j],
                n=int(idx.sum()),
                srm_p=srm,
                mean_face=face[idx].mean(),
                cost_per_assigned=cost[idx].mean(),
                added_orders=int((inc[idx] > 0).sum()),
                natural_uses=int((old[idx] > 0).sum()),
                cvr=(gross[idx] > 0).mean(),
                net_rpu=net[idx].mean(),
                contribution_per_assigned=contrib[idx].mean(),
                oracle_gain=(contrib - m0).mean(),
            )
        )
        if j:
            d, se, p, lo, hi = compare(contrib[idx], ref, adj)
            rows[-1].update(itt=d, se=se, p=p, lower_simultaneous=lo, upper_simultaneous=hi)
    results = pd.DataFrame(rows)
    results.loc[1:, "p_holm"] = multipletests(results.p.iloc[1:], alpha=alpha, method="holm")[1]
    results["within_cap"] = results.cost_per_assigned <= plan["mean_cost_cap"]
    results.to_csv(out / "five_arms.csv", index=False)
    # Planning approximation: equal variance, independent users, fixed sample size.
    sigma = m0.std(ddof=1)
    factor = norm.ppf(1 - adj / 2) + norm.ppf(plan["power"])
    sizing = []
    for delta in plan["mde_money"]:
        n_arm = int(np.ceil(2 * (sigma * factor / delta) ** 2))
        recruit = int(np.ceil(n_arm / (1 - plan["reserve_loss"])))
        sizing.append(
            [
                sigma,
                delta,
                adj,
                n_arm,
                recruit,
                k * recruit,
                n,
                factor * sigma * np.sqrt(2 / (n / k)),
            ]
        )
    pd.DataFrame(
        sizing,
        columns=[
            "sigma",
            "mde",
            "alpha_per_comparison",
            "per_arm",
            "recruit_per_arm",
            "total_with_reserve",
            "observed_n",
            "detectable_at_observed_n",
        ],
    ).to_csv(out / "power_plan.csv", index=False)
