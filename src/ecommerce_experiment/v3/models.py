"""Fixed budgets, CPU only. Validation is for choosing among five models."""

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBClassifier

SEED = 20261215


def net(width):
    return nn.Sequential(
        nn.Linear(width, 64),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


class MLP:
    def fit(self, x, y):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        self.scaler = StandardScaler()
        inputs = torch.tensor(self.scaler.fit_transform(x), dtype=torch.float32)
        targets = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.model = net(x.shape[1])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.002)
        loss = nn.BCEWithLogitsLoss()
        self.loss_curve = []
        for _ in range(12):
            total = 0
            for idx in torch.randperm(len(x)).split(1024):
                optimizer.zero_grad()
                err = loss(self.model(inputs[idx]).flatten(), targets[idx])
                err.backward()
                optimizer.step()
                total += err.item() * len(idx)
            self.loss_curve.append(total / len(x))
        self.model.eval()
        return self

    def predict_proba(self, x):
        with torch.no_grad():
            z = torch.tensor(self.scaler.transform(x), dtype=torch.float32)
            p = self.model(z).flatten().sigmoid().numpy()
        return np.column_stack([1 - p, p])


def candidates():
    return dict(
        LR=make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000)),
        RF=RandomForestClassifier(
            n_estimators=160, min_samples_leaf=35, max_depth=12, n_jobs=1, random_state=SEED
        ),
        XGBoost=XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.06,
            min_child_weight=12,
            subsample=0.9,
            colsample_bytree=0.85,
            tree_method="hist",
            n_jobs=1,
            random_state=SEED,
        ),
        LightGBM=LGBMClassifier(
            n_estimators=160,
            num_leaves=23,
            learning_rate=0.055,
            min_child_samples=100,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.85,
            n_jobs=1,
            verbosity=-1,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
        ),
        MLP=MLP(),
    )
