"""Budget grid and sensitivity diagnostics. Scoring uses a frozen plan."""

import numpy as np
import pandas as pd

from .allocation import assign, economics, fixed, greedy, maximin, solve


def forecast(table, cfg):
    cut = cfg["price_edges"].index(cfg["minimum"]) + 1
    below = np.array([int(i.split("_")[-1]) < cut for i in table.index])
    return economics(table.buy, table.eligible, cfg, below)[0]


def optimize(table, group, tie, config, budget, cap):
    gain = forecast(table, config)
    counts, cert = solve(table.test_n, config["faces"], gain, budget, cap)
    return assign(group, tie, counts), counts, cert


def simulate(actions, actual, eligible, cfg):
    """Same uniform draws per user in each repetition across all policies.
    Conditional simulation intervals, not confidence intervals for a business KPI.
    """
    rng = np.random.default_rng(cfg["seed"] + 1)
    keys = list(actions)
    idx = np.flatnonzero(np.any(np.stack(list(actions.values())), axis=0))
    action = np.stack(list(actions.values()))[:, idx]
    amount = np.array(cfg["faces"])[action]
    response = np.array(cfg["response"])[action]
    draws = []
    for rep in range(cfg["repeats"]):
        c, u, r, b = rng.random((4, len(idx)))
        active = (c < cfg["claim"]) & (u < cfg["use_given_claim"])
        extra = active & ~actual[idx] & (r < response)
        naturally = active & eligible[idx]
        gross = cfg["basket_low"] + (cfg["basket_high"] - cfg["basket_low"]) * b
        spend = (amount * (naturally | extra)).sum(1)
        net = (extra * gross).sum(1) * cfg["margin"] * (1 - cfg["forward"]) - spend
        assert (spend <= amount.sum(1)).all()
        for j, key in enumerate(keys):
            draws.append([rep, key, net[j], spend[j], int(extra[j].sum())])
    runs = pd.DataFrame(draws, columns=["rep", "strategy", "net", "spend", "orders"])
    p = runs.pivot(index="rep", columns="strategy", values="net")
    diff = p.rsub(p["Optimal"], axis="index")
    s = pd.DataFrame(
        dict(
            mean=p.mean(),
            p025=p.quantile(0.025),
            p975=p.quantile(0.975),
            mean_advantage=diff.mean(),
            diff_low=diff.quantile(0.025),
            diff_high=diff.quantile(0.975),
            win_rate=(diff > 1e-9).mean(),
        )
    )
    s.loc["Optimal", "win_rate"] = np.nan
    return runs, s


def study(table, group, test, cfg, out):
    n = len(test)
    faces = cfg["faces"]
    tie = np.random.default_rng(cfg["seed"]).random(n)
    # Pre-treatment selectors only. No individual outcomes in the optimization process.
    scores = {
        "Random": np.zeros(n),
        "HighValue": test.pre_revenue.to_numpy(),
        "Response": test.p1.to_numpy(),
        "Uplift": test.effect.to_numpy(),
    }
    buy = (test.basket > 0).to_numpy()
    eligible = (test.basket >= cfg["minimum"]).to_numpy()

    def stats(a, c, budget, cap):
        issued = np.asarray(faces)[a]
        assert issued.sum() <= budget and np.count_nonzero(issued) <= cap
        pred = forecast(table, c)[group, a].sum()
        q = economics(buy, eligible, c, test.price.to_numpy() < c["minimum"])
        value, added, cost, old = [v[np.arange(n), a].sum() for v in q]
        assert cost <= issued.sum() + 1e-7
        return dict(
            offers=np.count_nonzero(issued),
            reserved=issued.sum(),
            unused=budget - issued.sum(),
            count5=(a == 1).sum(),
            count10=(a == 2).sum(),
            count20=(a == 3).sum(),
            predicted=pred,
            contribution=value,
            added_orders=added,
            spend=cost,
            natural_subsidy=old,
            contribution_per_spent=value / cost if cost else np.nan,
        )

    def menu(budget, cap):
        # Every policy knows the same budget and ceiling on contact count.
        opt, alloc, cert = optimize(table, group, tie, cfg, budget, cap)
        variants = {"Skip": np.zeros(n, int)}
        for key, z in scores.items():
            variants[key] = fixed(z, tie, 10, faces, budget, cap)
        for f in [5, 20]:
            variants["Uplift" + str(f)] = fixed(scores["Uplift"], tie, f, faces, budget, cap)
        variants["GreedyROI"] = greedy(
            group, tie, faces, economics(table.buy, table.eligible, cfg)[0], budget, cap
        )
        variants["MatchedRandom"] = np.random.default_rng(cfg["seed"] + 2).permutation(opt)
        variants["Optimal"] = opt
        return variants, alloc, cert

    grid = []
    for cap_rate in cfg["quota_checks"]:
        cap = int(n * cap_rate)
        for budget in cfg["budget_grid"]:
            variants, alloc, cert = menu(budget, cap)
            for policy, a in variants.items():
                result = stats(a, cfg, budget, cap)
                if policy == "Optimal":
                    np.testing.assert_allclose(result["predicted"], cert["objective"], atol=1e-6)
                # Only cell-constant objectives are certified; other within-cell
                # selectors can outperform the cell model on a realized holdout.
                assert result["predicted"] <= cert["objective"] + 1e-5
                grid.append(
                    dict(
                        cap_rate=cap_rate,
                        cap=cap,
                        budget=budget,
                        strategy=policy,
                        **result,
                        **(cert if policy == "Optimal" else {}),
                    )
                )
    allrows = pd.DataFrame(grid)
    allrows.to_csv(out / "budget_grid.csv", index=False)
    main = allrows[(allrows.cap_rate == cfg["coverage"]) & (allrows.budget == cfg["budget"])]
    main.to_csv(out / "primary.csv", index=False)

    budget = cfg["budget"]
    cap = int(n * cfg["coverage"])
    actions, alloc, cert = menu(budget, cap)
    table = table.copy()
    for j, face in enumerate(faces[1:]):
        table["count" + str(face)] = alloc[:, j]
        table["net" + str(face)] = economics(table.buy, table.eligible, cfg)[0][:, j + 1]
    table["skip"] = table.test_n - alloc.sum(1)

    scenarios = {"base": {}, **cfg["checks"]}
    stacks = [forecast(table, {**cfg, **scenarios[k]}) for k in cfg["robust_scenarios"]]
    safer, floor = maximin(table.test_n.to_numpy(), faces, stacks, budget, cap)
    robust = assign(group, tie, safer)
    for j, face in enumerate(faces[1:]):
        table["robust" + str(face)] = safer[:, j]
    table["robust_skip"] = table.test_n - safer.sum(1)
    table.to_csv(out / "allocation.csv")
    cert["robust_floor"] = floor
    # A simple rule with exactly the same coupon mix: limit natural redemptions first.
    risk = table.eligible.to_numpy()[group]
    order = np.lexsort((tie, risk))
    simple = np.zeros(n, int)
    simple[order] = np.sort(actions["Optimal"])[::-1]
    runs, summary = simulate(
        dict(**actions, LowEligibility=simple, Robust=robust), buy, eligible, cfg
    )
    runs.to_csv(out / "repetitions.csv", index=False)
    summary.to_csv(out / "simulation.csv")
    sensitivity = []
    for scenario, override in {"base": {}, **cfg["checks"]}.items():
        c = {**cfg, **override}
        alt, _, _ = optimize(table, group, tie, c, budget, cap)
        for label, a in [
            ("Frozen", actions["Optimal"]),
            ("Robust", robust),
            ("LowEligibility", simple),
            ("MatchedRandom", actions["MatchedRandom"]),
            ("Replanned", alt),
            ("GreedyFrozen", actions["GreedyROI"]),
            ("UpliftFrozen", actions["Uplift"]),
        ]:
            sensitivity.append(dict(scenario=scenario, policy=label, **stats(a, c, budget, cap)))
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    return cert
