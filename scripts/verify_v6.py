"""Check V6 release totals independently, from aggregate input files only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def verify(folder, config):
    def read(stem):
        return pd.read_csv(folder / (stem + ".csv"))

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    meta = json.loads((folder / "run.json").read_text())
    cfg = yaml.safe_load(config.read_text())
    if meta["config_sha256"] != sha(config):
        raise ValueError("Review configuration changed")
    for name, h in meta["files"].items():
        if sha(folder / name) != h:
            raise ValueError("Changed result: " + name)
    a = read("budget_grid")
    keys = ["cap_rate", "budget", "strategy"]
    assert not a.duplicated(keys).any()
    assert len(a) == len(cfg["quota_checks"]) * len(cfg["budget_grid"]) * 10
    assert (a.offers <= a.cap).all() and (a.reserved <= a.budget).all()
    np.testing.assert_array_equal(a.offers, a.count5 + a.count10 + a.count20)
    np.testing.assert_array_equal(a.reserved, 5 * a.count5 + 10 * a.count10 + 20 * a.count20)
    assert (a.spend <= a.reserved).all() and (a.spend >= a.natural_subsidy).all()
    assert a.loc[a.budget == 0, "offers"].sum() == 0
    opt = a[a.strategy == "Optimal"]
    np.testing.assert_allclose(opt.predicted, opt.objective)
    assert (opt.objective <= opt.lp_bound + 1e-5).all() and opt.mip_gap.max() < 1e-7
    for _, s in opt.groupby("cap_rate"):
        assert s.sort_values("budget").objective.diff().dropna().min() > -1e-6
    main = read("primary")
    pd.testing.assert_frame_equal(
        a[(a.cap_rate == cfg["coverage"]) & (a.budget == cfg["budget"])].reset_index(drop=True),
        main,
    )
    plan = read("allocation")
    assert plan.train_n.sum() == meta["n_development"] and plan.test_n.sum() == meta["n_test"]
    for prefix, skip in [("count", "skip"), ("robust", "robust_skip")]:
        z = plan[[prefix + str(i) for i in (5, 10, 20)]]
        assert (z >= 0).all().all() and (plan[skip] >= 0).all()
        np.testing.assert_array_equal(z.sum(axis=1) + plan[skip], plan.test_n)
        assert z.sum().sum() <= int(plan.test_n.sum() * cfg["coverage"])
        assert (z.sum().to_numpy() @ [5, 10, 20]) <= cfg["budget"]
    detail = read("sensitivity")
    assert (detail.reserved <= cfg["budget"]).all()
    assert (detail.offers <= int(plan.test_n.sum() * cfg["coverage"])).all()
    assert (
        detail.loc[(detail.scenario == "no_increment") & (detail.policy == "Replanned"), "offers"]
        == 0
    ).all()
    scenarios = ["base", *cfg["checks"]]
    assert len(detail) == len(scenarios) * 7
    for name in scenarios:
        ss = detail[detail.scenario == name]
        assert ss.predicted.max() <= ss.loc[ss.policy == "Replanned", "predicted"].item() + 1e-5
    robust = detail[(detail.policy == "Robust") & detail.scenario.isin(cfg["robust_scenarios"])]
    np.testing.assert_allclose(robust.predicted.min(), meta["main_solver"]["robust_floor"])
    runs = read("repetitions")
    assert runs.groupby("strategy").rep.nunique().eq(cfg["repeats"]).all()
    assert (runs.spend <= cfg["budget"]).all()
    np.testing.assert_allclose(
        runs.groupby("strategy").net.mean(),
        read("simulation").set_index("strategy").sort_index()["mean"],
    )
    mail = read("mail_costs")
    np.testing.assert_allclose(
        mail.sales_diff * cfg["margin"] - mail.extra_cost, mail.contribution_diff
    )
    print(
        "PASS",
        len(a),
        "budget rows;",
        len(detail),
        "stress rows;",
        len(runs),
        "simulation rows;",
        len(meta["files"]),
        "hashes",
    )


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    verify(base / "reports/v6", base / "configs/v6.yaml")
