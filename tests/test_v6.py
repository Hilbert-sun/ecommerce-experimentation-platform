"""Offline tests of feasibility, optimality, ledgers and holdout separation."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from ecommerce_experiment.v6.allocation import assign, economics, maximin, solve
from ecommerce_experiment.v6.data import aggregate, group_rates

F = [0, 5, 10, 20]


def brute(profits, cap, budget):
    values = []
    for choices in product(range(4), repeat=3):
        if sum(k > 0 for k in choices) <= cap and sum(F[k] for k in choices) <= budget:
            values.append(min(p[[0, 0, 1], choices].sum() for p in profits))
    return max(values)


@pytest.mark.parametrize(("cap", "budget"), [(0, 30), (3, 0), (2, 14), (2, 20), (3, 27), (3, 80)])
def test_exact_vs_enumeration(cap, budget):
    a = np.array([[0, 3, 5, -1], [0, 2, 6, 10.0]])
    b = np.array([[0, 1, -1, 2], [0, 4, 2, 3.0]])
    cnt, cert = solve([2, 1], F, a, budget, cap)
    np.testing.assert_allclose(cert["objective"], brute([a], cap, budget))
    assert cert["lp_bound"] >= cert["objective"] - 1e-6
    assert cnt.sum() <= cap and (cnt @ F[1:]).sum() <= budget
    mix, floor = maximin(np.array([2, 1]), F, [a, b], budget, cap)
    np.testing.assert_allclose(floor, brute([a, b], cap, budget))
    assert mix.sum() <= cap and (mix @ F[1:]).sum() <= budget


def test_no_spending_obligation():
    plan, cert = solve([100], F, np.array([[0, -10.0, -20.0, -30.0]]), 1000, 100)
    assert plan.sum() == 0 and cert["objective"] == 0


def test_amounts_never_stack():
    group = np.array([0, 1, 0, 0])
    act = assign(group, np.array([0.8, 0.4, 0.2, 0.7]), np.array([[1, 1, 1], [0, 1, 0]]))
    assert act.tolist() == [3, 2, 1, 2]
    with pytest.raises(ValueError):
        assign(group, np.arange(4), np.array([[4, 0, 0], [0, 0, 0]]))


def test_ledger_counterfactuals():
    cfg = dict(
        faces=F,
        response=[0, 0.2, 0.5, 0.8],
        minimum=100,
        basket_low=100,
        basket_high=300,
        claim=0.5,
        use_given_claim=0.5,
        margin=0.3,
        forward=0.25,
    )
    gain, new, cost, old = economics([0, 1, 1], [0, 1, 0], cfg)
    assert (gain[:, 0] == 0).all()
    np.testing.assert_allclose(new[:, 2], [0.125, 0, 0])
    np.testing.assert_allclose(old[:, 2], [0, 2.5, 0])
    np.testing.assert_allclose(cost[:, 2], [1.25, 2.5, 0])
    np.testing.assert_allclose(gain[:, 2], [4.375, -2.5, 0])


def test_no_post_trigger_leakage():
    e = pd.DataFrame(
        dict(
            user_id=[1] * 5,
            session_id=["a", "a", "a", "a", "b"],
            event_time=[0, 1, 1, 2, 3],
            product_id=[1] * 5,
            price=[900, 80, 400, 60, 90],
            event_type=["purchase", "view", "purchase", "purchase", "purchase"],
        )
    )
    f = aggregate(e)
    assert f.loc[1, "basket"] == 90 and f.loc[1, "price"] == 80
    base = pd.DataFrame(
        dict(
            price=[80, 20, 40, 105],
            pre_event_count=[0, 0, 2, 3],
            pre_purchase_events=[0, 0, 0, 1],
            basket=[0, 200, 50, 150],
        )
    )
    cfg = dict(price_edges=[50, 100], minimum=100, shrinkage=10)
    x, _ = group_rates(base, base.copy(), cfg)
    z, _ = group_rates(base, base.assign(basket=999), cfg)
    pd.testing.assert_frame_equal(x, z)
