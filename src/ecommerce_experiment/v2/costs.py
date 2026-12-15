"""V2.3: reproduce the V1 ledger, then change only the specified assumptions."""

from itertools import product

import duckdb
import numpy as np
import pandas as pd

from ecommerce_experiment.metrics import metric_summary
from ecommerce_experiment.simulation import build_scenarios, hash_uniform


def check_baseline(df, v1, expected, out):
    generated = build_scenarios(df, v1)
    keys = ["scenario", "arm"]
    actual = pd.concat([metric_summary(g) for _, g in generated.groupby("scenario")])
    actual = actual.sort_values(keys).reset_index(drop=True)
    target = pd.read_csv(expected).sort_values(keys).reset_index(drop=True)
    actual = actual[target.columns]
    pd.testing.assert_frame_equal(actual, target, check_dtype=False, rtol=1e-9, atol=1e-9)
    actual.to_csv(out / "baseline.csv", index=False)
    case = generated.loc[generated.scenario == "personalized_coupon"].copy()
    base = df.set_index("user_id").loc[case.user_id]
    case["natural"] = base.gross_revenue.to_numpy()
    case["natural_orders"] = base.order_proxies.to_numpy()
    case["added"] = case.gross_revenue - case.natural
    assert (case.loc[case.arm == "control", ["discount_cost", "added"]] == 0).all().all()
    return case.sort_values("user_id").reset_index(drop=True)


def baskets(root, periods):
    """One coupon per customer on the first qualifying purchase session.
    For fixed amounts and non-stacking, maximum basket suffices for eligibility.
    Also keep the first view & only strictly later purchases for the five-arm rehearsal.
    """
    pattern = str(root / "events" / "**" / "*.parquet")
    with duckdb.connect() as db:
        db.execute("SET threads=2")
        db.execute("SET memory_limit='1500MB'")
        return db.execute(
            """
        WITH events AS (
            SELECT user_id,session_id,event_type,event_time,price,product_id
            FROM read_parquet(?,hive_partitioning=true)
            WHERE event_time>=CAST(? AS TIMESTAMP) AND event_time<CAST(? AS TIMESTAMP)
        ), entry AS (
            SELECT user_id, min(event_time) AS entry_time,
                first(price ORDER BY event_time,product_id,price) AS entry_price
            FROM events WHERE event_type='view' GROUP BY user_id
        ), sessions AS (
            SELECT e.user_id,e.session_id,sum(price) AS basket,
                sum(CASE WHEN event_time>entry_time THEN price ELSE 0 END) AS late
            FROM events e JOIN entry USING(user_id)
            WHERE event_type='purchase' GROUP BY e.user_id,e.session_id
        )
        SELECT a.user_id,a.entry_price,coalesce(max(basket),0) AS max_basket,
            coalesce(sum(basket),0) AS check_revenue,
            coalesce(max(late),0) AS post_basket,coalesce(sum(late),0) AS post_value
        FROM entry a LEFT JOIN sessions s USING(user_id)
        GROUP BY a.user_id,a.entry_price ORDER BY a.user_id
        """,
            [pattern, periods["experiment_start"], periods["experiment_end"]],
        ).df()


def leakage(x, cfg, out):
    rates = np.array(cfg["leak_rates"])
    repeats = cfg["replications"]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for name, part in [("all", x), *x.groupby("customer_type")]:
        tr = part[part.arm == "treatment"]
        co = part[part.arm == "control"]
        c = co.net_revenue.mean()
        v = tr.net_revenue.mean()
        cost = tr.natural.mean()
        # Resample within arm. Zero-revenue users are one pooled category,
        # which is exact for these three user means in a multinomial bootstrap.
        estimates = []
        for arm in (co, tr):
            values = arm.loc[arm.gross_revenue > 0, ["net_revenue", "natural"]].to_numpy()
            n = len(arm)
            probs = np.full(len(values) + 1, 1 / n)
            probs[-1] = 1 - len(values) / n
            w = rng.multinomial(n, probs, size=repeats)[:, :-1]
            estimates.append(w @ values / n)
        cb, tb = estimates
        for rate in rates:
            delta = v - rate * cost - c
            diff = tb[:, 0] - rate * tb[:, 1] - cb[:, 0]
            lo, hi = np.quantile(diff, [0.025, 0.975])
            rows.append([name, rate, c, v - rate * cost, delta, delta / c, lo, hi, (v - c) / cost])
    pd.DataFrame(
        rows,
        columns=[
            "population",
            "leak_rate",
            "control_rpu",
            "treatment_rpu",
            "delta_rpu",
            "relative",
            "lo",
            "hi",
            "zero_crossing",
        ],
    ).to_csv(out / "leakage.csv", index=False)


def offer_ledger(basket, extra, face, minimum, claim, redeem):
    """At most one discount, capped at the applicable gross transaction."""
    use = claim & redeem
    old = use & (basket > 0) & (basket >= minimum)
    new = use & (basket == 0) & (extra > 0) & (extra >= minimum)
    extra_gross = np.where(new, extra, 0.0)
    old_cost = np.where(old, np.minimum(face, basket), 0.0)
    new_cost = np.where(new, np.minimum(face, extra), 0.0)
    return extra_gross, old_cost, new_cost


def stress(x, cfg, out):
    # V1 treatment: isolate always-buyers' costs from hypothetical incremental orders.
    f = x[x.arm == "treatment"]
    opt = cfg["offer"]
    claim = hash_uniform(f.user_id, "claim-" + str(cfg["seed"]))
    redeem = hash_uniform(f.user_id, "redeem-" + str(cfg["seed"]))
    n = len(f)
    grid = []
    saved = None
    for minimum, face, c, r in product(
        opt["thresholds"], opt["amounts"], opt["claim_rates"], opt["use_rates"]
    ):
        gross, old, added = offer_ledger(
            f.max_basket.to_numpy(), f.added.to_numpy(), face, minimum, claim < c, redeem < r
        )
        for margin, advance in product(opt["margins"], opt["accelerated_shares"]):
            settings = [minimum, face, c, r, margin, advance]
            incremental = gross * margin * (1 - advance) - old - added
            grid.append(
                [
                    *settings,
                    n,
                    (claim < c).sum(),
                    (old > 0).sum(),
                    (added > 0).sum(),
                    gross.sum(),
                    old.sum(),
                    added.sum(),
                    gross.sum() - old.sum() - added.sum(),
                    incremental.sum(),
                    incremental.mean(),
                ]
            )
            if settings == opt["base"]:
                saved = incremental
    cols = [
        "min_basket",
        "face",
        "claim",
        "redeem_given_claim",
        "margin",
        "advanced_share",
        "users",
        "claims",
        "natural_redemptions",
        "added_orders",
        "added_gross",
        "natural_cost",
        "added_cost",
        "incremental_net",
        "contribution",
        "per_user",
    ]
    detail = pd.DataFrame(grid, columns=cols)
    detail.to_csv(out / "stress_grid.csv", index=False)
    if saved is None:
        raise ValueError("base must be present in scenario grid")
    # Uncertainty conditional on fixed simulated draws, paired user effects vs own baseline.
    rng = np.random.default_rng(cfg["seed"] + 3)
    boot = np.array([saved[rng.integers(n, size=n)].mean() for _ in range(cfg["replications"])])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    pd.DataFrame(
        [
            dict(
                per_user=saved.mean(),
                lo=lo,
                hi=hi,
                grid=len(detail),
                positive_cases=int((detail.per_user > 0).sum()),
            )
        ]
    ).to_csv(out / "stress_summary.csv", index=False)
