"""Regression checks for factual masking, targeting and training-only scaling."""

import numpy as np
import torch

from ecommerce_experiment.v5.network import Outcomes, fit, subset, train_loss, uplift


def test_counterfactual_logits_have_no_direct_loss():
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    b = torch.tensor([3.0, 4.0], requires_grad=True)
    train_loss((a, b, None), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])).backward()
    assert a.grad[0] == 0 and b.grad[1] == 0
    assert a.grad[1] < 0 and b.grad[0] > 0


def test_targeting_is_finite_under_extreme_propensities():
    e = torch.tensor(0.01, requires_grad=True)
    t = torch.tensor([0.0, 1.0])
    loss = train_loss((torch.zeros(2), torch.zeros(2), torch.tensor([100.0, -100.0])), t, t, e)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(e.grad) and e.grad != 0


def test_separate_towers_do_not_share_gradients():
    m = Outcomes(2, "Independent")
    a, b, g = m(torch.ones(3, 2))
    a.sum().backward()
    assert g is None and all(p.grad is None for p in m.second.parameters())


def test_balanced_sets_have_equal_size_and_no_duplicates():
    t = np.arange(1000) < 850
    for key, count in [("Small", 170), ("Balanced", 100)]:
        ids = subset(t, key, 17)
        assert len(np.unique(ids)) == len(ids) == 200 and t[ids].sum() == count


def test_constant_feature_and_future_outlier():
    torch.set_num_threads(1)
    x = np.ones((96, 2))
    x[:, 0] = np.arange(96)
    t = x[:, 0] % 2 == 0
    y = x[:, 0] > 20
    m, c, s, _, _, _, _ = fit(x, t, y, x + 1e6, t, y, "TARNet", 17)
    np.testing.assert_allclose(c, [47.5, 1])
    assert s[1] == 1 and np.isfinite(uplift(m, x, c, s)).all()


def test_uplift_sign_and_scale():
    m = Outcomes(2, "DragonNet")
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.treated[-1].bias.fill_(np.log(3))
    np.testing.assert_allclose(uplift(m, np.ones((2, 2)), np.zeros(2), np.ones(2)), 0.25, atol=1e-6)
