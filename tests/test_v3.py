"""Target timing, covariate isolation, quotas and reproducible comparisons."""

import duckdb
import numpy as np
import pandas as pd

from ecommerce_experiment.v3.data import features, snapshot
from ecommerce_experiment.v3.evaluate import choose, evaluate, top, uncertainty


def example(extra):
    t = pd.Timestamp("2019-10-10 12:00")
    rows = [
        (1, -168, "cart", 22.0),
        (1, -169, "cart", 8.0),
        (1, 0, "view", 33.0),
        (1, 0, "purchase", 10.0),
        (1, 30, "purchase", 20.0),
        (2, 0, "view", 55.0),
        (2, 24, "purchase", 19.0),
        (3, 0, "view", 41.0),
        (3, 24.0003, "purchase", 55.0),
        (4, 0, "purchase", 11.0),
        (5, -180, "view", 44.0),
    ] + extra
    frame = pd.DataFrame(rows, columns=["user_id", "hours", "event_type", "price"])
    frame["event_time"] = t + pd.to_timedelta(frame.hours, unit="h")
    frame["event_date"] = frame.event_time.dt.date
    for key in ["product_id", "category_id", "brand", "session_id"]:
        frame[key] = 1
    with duckdb.connect() as db:
        db.register("e", frame)
        return snapshot(db, "2019-10-08", "2019-10-15")


def test_label_is_after_anchor_and_includes_24h():
    x = example([])
    assert x.user_id.tolist() == [1, 2, 3]
    assert x.target.tolist() == [False, True, False]
    assert x.carts.tolist() == [1, 0, 0]
    assert x.buys.sum() == 0 and x.product_views.eq(1).all()


def test_future_order_cannot_change_any_features():
    before = example([])
    after = example([(1, 1, "purchase", 5500.0), (1, 2, "cart", 99.0), (1, 3, "view", 25.0)])
    assert not before.target.iloc[0] and after.target.iloc[0]
    pd.testing.assert_frame_equal(features(before), features(after))
    assert {"user_id", "t", "target"}.isdisjoint(features(before).columns)


def test_selection_uses_quota_precision_then_ap():
    scores = {
        "a": dict(precision=0.3, AP=0.5),
        "b": dict(precision=0.4, AP=0.3),
        "c": dict(precision=0.4, AP=0.35),
    }
    assert choose(scores) == "c"
    assert len(top(np.ones(103))) == 21
    assert np.array_equal(top(np.ones(103)), top(np.ones(103)))


def test_hits_and_recall_use_different_denominators():
    labels = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    result = evaluate(labels, np.arange(10, 0, -1) / 10)
    assert result["precision"] == 0.5 and result["recall"] == 1 / 3
    assert np.isclose(result["lift"], 0.5 / 0.3)


def test_identical_lists_have_no_uncertainty_in_paired_difference():
    labels = np.tile([0, 0, 1, 0, 1], 100)
    scores = np.arange(len(labels)) / len(labels)
    identical = uncertainty(labels, scores, scores**2)
    assert identical["overlap"] == 100
    assert identical["low"] == identical["high"] == 0
