"""Synthetic checks for policy units, ranking, estimators and holdout separation."""

import numpy as np
import pytest

from ecommerce_experiment.v4.datasets import ADS_X, split
from ecommerce_experiment.v4.learners import estimate
from ecommerce_experiment.v4.policy import curves, policy, rank, scores_at, select, value


def test_all_eligible_denominators_and_paired_contrast():
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    y = np.array([1, 0, 1, 0, 0, 0, 1, 1], float)
    mask = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    assert value(t, y, mask)[0] == 2500
    assert value(t, y, 1)[0] == 0
    assert value(t, y, mask - mask) == (0, 0, 0)
    assert value(t, y, mask - (1 - mask))[0] == 5000


def test_curve_units_and_ordering():
    t = np.array([True, False, True, False])
    y = np.array([1, 0, 0, 1])
    a, q = curves(t, y, np.arange(4))
    assert a == q == 3750 and curves(t, y, np.arange(4)[::-1])[1] == -3750
    assert policy(rank(np.ones(17)), 0.2).sum() == 3
    with pytest.raises(ValueError):
        rank(np.array([0.0, np.nan]))


def test_selection_is_among_uplift_at_20_only():
    assert (
        select(
            [
                dict(model=m, share=k, gain=v)
                for m, k, v in [
                    ("X", 0.1, 999),
                    ("T", 0.2, 3),
                    ("S", 0.2, 4),
                    ("Response", 0.2, 10),
                    ("Random", 0.2, 8),
                ]
            ]
        )
        == "S"
    )


def test_assignment_balance_and_random_gain():
    t = np.arange(200) % 2 == 1
    parts = split(t)
    assert len(set(np.concatenate(parts))) == len(t)
    rows = scores_at(t, t.astype(float), {"S": np.ones(len(t))}, shares=(0.2,))
    assert rows[-1]["gain"] == pytest.approx(2000.0)
    assert rows[-1]["qini"] == 0 and "exposure" not in ADS_X


def test_learner_direction_with_known_strong_effect():
    rng = np.random.default_rng(29)
    x = rng.normal(size=(8000, 4))
    t = rng.random(len(x)) < 0.5
    y = (rng.random(len(x)) < (0.1 + 0.65 * (t & (x[:, 0] > 0)))).astype(float)
    z = rng.normal(size=(500, 4))
    scores = estimate(x, t, y, z)
    assert set(scores) == {"Response", "S", "T", "X", "DR", "Forest"}
    for p in scores.values():
        assert p[z[:, 0] > 0].mean() > p[z[:, 0] < 0].mean() + 0.25
