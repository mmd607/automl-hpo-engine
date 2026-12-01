"""Benchmark objectives. Each is f(config, budget) -> value to MINIMISE, with budget in (0, 1]."""
from __future__ import annotations

import math
import time

import numpy as np

from .space import Float, Int, Space


# ---------- synthetic functions with known optimum ----------

def branin_space() -> Space:
    return Space({"x1": Float(-5, 10), "x2": Float(0, 15)})


def branin(cfg, budget=1.0):
    x1, x2 = cfg["x1"], cfg["x2"]
    a, b, c, r, s, t = 1, 5.1 / (4 * math.pi**2), 5 / math.pi, 6, 10, 1 / (8 * math.pi)
    val = a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * math.cos(x1) + s
    # Low fidelity = biased, correlated approximation (as with fewer epochs / less data).
    return val + (1 - budget) ** 2 * 10 * math.sin(0.5 * x1 + 0.3 * x2)


BRANIN_MIN = 0.397887

_H_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_H_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                        [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def hartmann6_space() -> Space:
    return Space({f"x{i}": Float(0, 1) for i in range(6)})


def hartmann6(cfg, budget=1.0):
    x = np.array([cfg[f"x{i}"] for i in range(6)])
    val = -float(np.sum(_H_ALPHA * np.exp(-np.sum(_H_A * (x - _H_P) ** 2, 1))))
    return val + (1 - budget) ** 2 * 0.5 * float(np.sin(3 * x.sum()))


HARTMANN6_MIN = -3.32237


# ---------- real model tuning ----------

def gbm_space() -> Space:
    return Space({
        "learning_rate": Float(1e-3, 0.5, log=True),
        "max_leaf_nodes": Int(4, 128, log=True),
        "min_samples_leaf": Int(2, 300, log=True),
        "l2_regularization": Float(1e-6, 10.0, log=True),
        "max_features": Float(0.2, 1.0),
    })


class GBMObjective:
    """Validation log-loss of HistGradientBoosting; budget = fraction of 200 boosting rounds."""

    def __init__(self, n: int = 10000, seed: int = 0, max_iter: int = 200):
        from sklearn.datasets import make_classification
        from sklearn.model_selection import train_test_split

        X, y = make_classification(n_samples=n, n_features=40, n_informative=12, n_redundant=8, n_clusters_per_class=4,
                                   flip_y=0.03, class_sep=0.8, random_state=seed)
        self.Xtr, self.Xva, self.ytr, self.yva = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        self.max_iter = max_iter
        self.seconds = 0.0

    def __call__(self, cfg, budget=1.0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import log_loss

        t0 = time.time()
        m = HistGradientBoostingClassifier(max_iter=max(5, int(budget * self.max_iter)), early_stopping=False,
                                           random_state=0, **cfg)
        m.fit(self.Xtr, self.ytr)
        v = log_loss(self.yva, m.predict_proba(self.Xva))
        self.seconds += time.time() - t0
        return float(v)
