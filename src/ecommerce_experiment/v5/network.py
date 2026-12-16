"""Binary-outcome adaptations. Only observed outcomes contribute to supervised loss."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

SEEDS = (17, 43, 89)
CORE = ("TARNet", "DragonNet", "DragonNet_TR")
ABLATIONS = ("Independent", "Shallow", "Deep", "Small", "Balanced")
EPOCHS = 12


def tower(n, layers):
    blocks = []
    for _ in range(layers):
        blocks.extend([nn.Linear(n, 48), nn.ELU()])
        n = 48
    return nn.Sequential(*blocks)


def head():
    return nn.Sequential(nn.Linear(48, 24), nn.ELU(), nn.Linear(24, 1))


class Outcomes(nn.Module):
    def __init__(self, n, variant):
        super().__init__()
        layers = {"Shallow": 1, "Deep": 4}.get(variant, 2)
        self.backbone = tower(n, layers)
        self.control = head()
        self.treated = head()
        self.second = tower(n, layers) if variant == "Independent" else None
        self.propensity = nn.Linear(48, 1) if variant.startswith("DragonNet") else None
        self.eps = nn.Parameter(torch.zeros(())) if variant == "DragonNet_TR" else None

    def forward(self, x):
        h = self.backbone(x)
        h1 = self.second(x) if self.second is not None else h
        y0 = self.control(h).flatten()
        y1 = self.treated(h1).flatten()
        g = None if self.propensity is None else self.propensity(h).flatten()
        return y0, y1, g


def train_loss(outputs, t, y, eps=None):
    # Binary DragonNet: propensity task weight 1; targeted logit fluctuation weight 1.
    # Keep the auxiliary fluctuation in the objective only. The policy uses q1 - q0.
    a, b, g = outputs
    obs = torch.where(t.bool(), b, a)
    loss = bce(obs, y)
    if g is not None:
        loss = loss + bce(g, t)
    if eps is not None:
        e = g.sigmoid().clamp(0.025, 0.975)
        h = t / e - (1 - t) / (1 - e)
        loss = loss + bce(obs + eps * h, y)
    return loss


@torch.no_grad()
def predict(model, x):
    model.eval()
    out = []
    for batch in x.split(16384):
        a, b, _ = model(batch)
        out.append(torch.stack((a.sigmoid(), b.sigmoid()), 1))
    return torch.cat(out).numpy()


def subset(t, variant, seed):
    if variant not in ("Small", "Balanced"):
        return np.arange(len(t))
    rng = np.random.default_rng(seed)
    n = len(t) // 5
    nt = n // 2 if variant == "Balanced" else round(n * t.mean())
    return rng.permutation(
        np.r_[
            rng.choice(np.flatnonzero(t), nt, replace=False),
            rng.choice(np.flatnonzero(~t), n - nt, replace=False),
        ]
    )


def fit(x, t, y, val_x, val_t, val_y, variant, seed):
    torch.manual_seed(seed)
    idx = subset(t, variant, seed)
    train = x[idx]
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-7] = 1
    tensors = [
        torch.tensor(a, dtype=torch.float32)
        for a in [(train - center) / scale, t[idx], y[idx], (val_x - center) / scale, val_t, val_y]
    ]
    a, z, b, v, w, c = tensors
    model = Outcomes(x.shape[1], variant)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    best = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for ii in torch.randperm(len(a)).split(2048):
            opt.zero_grad(set_to_none=True)
            loss = train_loss(model(a[ii]), z[ii], b[ii], model.eps)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(ii)
        model.eval()
        with torch.no_grad():
            q0, q1, _ = model(v)
            risk = bce(torch.where(w.bool(), q1, q0), c).item()
        history.append((epoch, total / len(a), risk))
        if risk < best:
            best, keep, best_epoch = risk, deepcopy(model.state_dict()), epoch
    model.load_state_dict(keep)
    return model, center, scale, history, best_epoch, len(idx), t[idx].mean()


def uplift(model, x, center, scale):
    a = predict(model, torch.tensor((x - center) / scale, dtype=torch.float32))
    return a[:, 1].astype(float) - a[:, 0]
