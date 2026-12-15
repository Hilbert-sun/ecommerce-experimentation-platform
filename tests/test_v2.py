"""V2 invariants on synthetic rows. No Kaggle download required."""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.proportion import proportions_ztest

from ecommerce_experiment.config import load_config
from ecommerce_experiment.v2.audit import one_null
from ecommerce_experiment.v2.costs import baskets, offer_ledger
from ecommerce_experiment.v2.rehearsal import choose_face, compare


def test_empty_intervention_matches_reference_tests():
    y = np.array([0.0, 0, 10, 45, 77, 0, 0, 1, 5, 0, 0, 4])
    z = np.arange(len(y)) >= 6
    orders = np.array([0, 0, 1, 1, 3, 0, 0, 1, 2, 0, 0, 1])
    row = one_null(z, y, orders, load_config()["experiment"], 7)
    assert np.isclose(row["rpu_p"], ttest_ind(y[z], y[~z], equal_var=False).pvalue)
    assert np.isclose(row["cvr_p"], proportions_ztest([3, 3], [6, 6])[1])
    assert np.isclose(row["aov_diff"], 10 / 4 - 132 / 5)
    assert row["decision"] == "DO NOT LAUNCH"


def test_gate_only_after_primary_passes():
    z = np.arange(400) >= 200
    y = np.zeros(400)
    y[:30] = np.arange(1, 31)
    y[200:320] = np.arange(1, 121)
    cfg = load_config()["experiment"]
    cfg["bootstrap_iterations"] = 60
    row = one_null(z, y, (y > 0).astype(float), cfg, 9)
    assert row["bootstrap_gate"] and row["decision"] == "ROLLOUT"


def test_coupon_not_duplicated_and_minimum_inclusive():
    vals = np.array([99.0, 100, 0, 0, 150, 0])
    extra = np.array([0.0, 0, 110, 99, 200, 200])
    claim = np.array([1, 1, 1, 1, 0, 1], bool)
    redeem = np.array([1, 1, 1, 1, 1, 0], bool)
    g, old, new = offer_ledger(vals, extra, 10, 100, claim, redeem)
    np.testing.assert_array_equal(g, [0, 0, 110, 0, 0, 0])
    np.testing.assert_array_equal(old, [0, 10, 0, 0, 0, 0])
    np.testing.assert_array_equal(new, [0, 0, 10, 0, 0, 0])


def test_never_discount_beyond_actual_basket():
    active = np.array([True, True])
    _, old, new = offer_ledger(np.array([2.0, 0]), np.array([0.0, 3.0]), 20, 0, active, active)
    np.testing.assert_array_equal(old + new, [2, 3])


def test_trigger_strict_time_and_no_pooling_across_visits(tmp_path):
    events = tmp_path / "events"
    events.mkdir()
    d = pd.DataFrame(
        dict(
            user_id=[1, 1, 1, 1, 1, 1, 2, 3],
            session_id=list("aabbccde"),
            product_id=[1, 2, 1, 1, 1, 1, 1, 1],
            price=[20.0, 12, 25, 50, 30, 60, 100, 20],
            event_type=[
                "purchase",
                "view",
                "purchase",
                "purchase",
                "purchase",
                "purchase",
                "view",
                "purchase",
            ],
            event_time=pd.to_datetime(
                ["2019-10-22 00:00:0" + str(i) for i in [0, 1, 1, 2, 3, 4, 1, 1]]
            ),
        )
    )
    d.to_parquet(events / "sample.parquet")
    got = baskets(tmp_path, load_config()["periods"])
    assert got.user_id.tolist() == [1, 2]
    assert got.loc[0, "entry_price"] == 12
    assert got.loc[0, "check_revenue"] == 185
    assert got.loc[0, "post_value"] == 140
    assert got.loc[0, "post_basket"] == 90
    assert got.loc[1, "post_value"] == 0


def test_price_rule_and_family_interval():
    vals = choose_face(np.array([99.0, 100.0, 299.0, 300.0]), [100, 300], [0, 5, 10, 20])
    np.testing.assert_array_equal(vals, [5, 10, 10, 20])
    a = np.arange(1, 100, dtype=float)
    assert compare(a + 1, a, 0.0125)[4] > compare(a + 1, a, 0.05)[4]
