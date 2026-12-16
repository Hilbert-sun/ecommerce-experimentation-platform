"""Independent cost ledger from V5's existing randomized Hillstrom evaluation."""

import pandas as pd


def replay(v5, cfg, out):
    cohorts = pd.read_csv(v5 / "hillstrom_metrics.csv")
    effects = pd.read_csv(v5 / "hillstrom_contrasts.csv")
    top = cohorts.query("model=='TARNet' and share==0.2 and split=='test'").iloc[0]
    size = 17046
    assert top.selected == 3409
    messages = 10000 * top.selected / size
    rows = []
    for ref in ["NoAction", "Random", "Response"]:
        data = effects.query("outcome=='spend' and split=='test' and reference==@ref").iloc[0]
        for contact_cost in cfg["mail_costs"]:
            # Equal-volume comparisons cancel contact cost. Unsent control has no cost.
            delta_cost = messages * contact_cost if ref == "NoAction" else 0
            net = cfg["margin"] * data[["delta", "low", "high"]].to_numpy(float) - delta_cost
            rows.append([ref, contact_cost, messages, delta_cost, data.delta, *net])
    pd.DataFrame(
        rows,
        columns=[
            "reference",
            "cost_per_message",
            "messages_per_10k",
            "extra_cost",
            "sales_diff",
            "contribution_diff",
            "low",
            "high",
        ],
    ).to_csv(out / "mail_costs.csv", index=False)
