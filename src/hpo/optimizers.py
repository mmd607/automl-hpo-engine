"""Hyper-parameter optimisers behind one ask/tell interface (objective is MINIMISED).

RandomSearch       uniform samples (the baseline that is surprisingly hard to beat)
BayesOpt           GP (Matern-5/2 ARD) + expected improvement, maximised by random
                   candidates + local refinement around the incumbents
TPE                tree-structured Parzen estimator (Bergstra et al. 2011)
Hyperband          multi-fidelity early stopping with successive halving brackets (Li et al. 2017)
BOHB-lite          Hyperband whose new configurations come from TPE instead of random
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .gp import GP, expected_improvement
from .space import Space


@dataclass
class Trial:
    config: dict
    u: np.ndarray
    value: float
    budget: float = 1.0


@dataclass
class History:
    trials: list = field(default_factory=list)
    cost: list = field(default_factory=list)  # cumulative budget spent after each trial

    def add(self, t: Trial):
        self.trials.append(t)
        self.cost.append((self.cost[-1] if self.cost else 0.0) + t.budget)

    def best_full(self) -> float:
        vals = [t.value for t in self.trials if t.budget >= 1.0]
        return min(vals) if vals else math.inf

    def incumbent_trace(self):
        """(cumulative cost, best value so far at full fidelity)."""
        best, out = math.inf, []
        for t, c in zip(self.trials, self.cost):
            if t.budget >= 1.0:
                best = min(best, t.value)
            out.append((c, best))
        return out


class RandomSearch:
    name = "random"

    def __init__(self, space: Space, seed: int = 0):
        self.space, self.rng = space, np.random.default_rng(seed)

    def run(self, f, n_trials: int) -> History:
        h = History()
        for _ in range(n_trials):
            u = self.space.sample_unit(1, self.rng)[0]
            cfg = self.space.from_unit(u)
            h.add(Trial(cfg, u, f(cfg, 1.0)))
        return h


class BayesOpt:
    name = "bayesopt-gp"

    def __init__(self, space: Space, seed: int = 0, n_init: int | None = None, n_candidates: int = 2000):
        self.space, self.rng, self.seed = space, np.random.default_rng(seed), seed
        self.n_init = n_init or max(5, 2 * space.dim)
        self.n_candidates = n_candidates

    def suggest(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        gp = GP(seed=self.seed + len(y)).fit(X, y)
        best = y.min()
        cand = self.space.sample_unit(self.n_candidates, self.rng)
        # Local candidates around the best points: EI is sharply peaked late in the search.
        top = X[np.argsort(y)[:5]]
        local = np.clip(top[self.rng.integers(0, len(top), 500)] + self.rng.normal(0, 0.05, (500, X.shape[1])), 0, 1)
        cand = np.vstack([cand, local])
        mu, sd = gp.predict(cand)
        ei = expected_improvement(mu, sd, best)
        x0 = cand[np.argmax(ei)]

        def neg_ei(x):
            m, s = gp.predict(x[None])
            return -expected_improvement(m, s, best)[0]

        r = minimize(neg_ei, x0, method="L-BFGS-B", bounds=[(0, 1)] * X.shape[1], options={"maxiter": 50})
        x = r.x if r.fun <= -ei.max() else x0
        # Snap categoricals/ints through the space and back so the GP sees the real point.
        return self.space.to_unit(self.space.from_unit(x))

    def run(self, f, n_trials: int) -> History:
        h = History()
        for i in range(n_trials):
            if i < self.n_init:
                u = self.space.sample_unit(1, self.rng)[0]
            else:
                X = np.array([t.u for t in h.trials])
                y = np.array([t.value for t in h.trials])
                u = self.suggest(X, y)
            cfg = self.space.from_unit(u)
            h.add(Trial(cfg, self.space.to_unit(cfg), f(cfg, 1.0)))
        return h


class TPE:
    name = "tpe"

    def __init__(self, space: Space, seed: int = 0, gamma: float = 0.15, n_init: int = 10, n_candidates: int = 24,
                 min_bw: float = 0.1):
        self.space, self.rng = space, np.random.default_rng(seed)
        self.gamma, self.n_init, self.n_candidates, self.min_bw = gamma, n_init, n_candidates, min_bw

    def _bandwidth(self, centers: np.ndarray) -> np.ndarray:
        n, d = centers.shape
        return np.maximum(centers.std(0) * n ** (-1 / (d + 4)), self.min_bw)  # Scott's rule, floored

    def _kde_logpdf(self, pts: np.ndarray, centers: np.ndarray) -> np.ndarray:
        n, d = centers.shape
        bw = self._bandwidth(centers)
        z = (pts[:, None, :] - centers[None]) / bw
        log_k = -0.5 * (z**2).sum(-1) - np.log(bw).sum() - 0.5 * d * np.log(2 * np.pi)
        # mix with a uniform prior component (keeps exploration alive)
        log_k = np.concatenate([log_k, np.zeros((len(pts), 1))], 1)
        return np.logaddexp.reduce(log_k, axis=1) - np.log(n + 1)

    def suggest(self, U: np.ndarray, y: np.ndarray) -> np.ndarray:
        n_good = max(1, int(math.ceil(self.gamma * len(y))))
        order = np.argsort(y)
        good, bad = U[order[:n_good]], U[order[n_good:]]
        bw = self._bandwidth(good)
        # Draw candidates from l(x) with kernels truncated to the unit cube. Clipping instead would pile
        # candidates onto the boundary, where the uniform prior term makes l/g look artificially good.
        cand = np.empty((0, U.shape[1]))
        while len(cand) < self.n_candidates:
            c = good[self.rng.integers(0, len(good), 4 * self.n_candidates)] + self.rng.normal(0, 1, (4 * self.n_candidates, U.shape[1])) * bw
            cand = np.vstack([cand, c[np.all((c >= 0) & (c <= 1), axis=1)]])
        cand = cand[: self.n_candidates]
        score = self._kde_logpdf(cand, good) - self._kde_logpdf(cand, bad)
        return cand[np.argmax(score)]

    def run(self, f, n_trials: int) -> History:
        h = History()
        for i in range(n_trials):
            if i < self.n_init:
                u = self.space.sample_unit(1, self.rng)[0]
            else:
                u = self.suggest(np.array([t.u for t in h.trials]), np.array([t.value for t in h.trials]))
            cfg = self.space.from_unit(u)
            h.add(Trial(cfg, self.space.to_unit(cfg), f(cfg, 1.0)))
        return h


def hyperband_brackets(max_budget: float = 1.0, min_budget: float = 1 / 27, eta: int = 3):
    """List of brackets; each is a list of (n_configs, budget) rungs (Li et al. 2017)."""
    s_max = int(round(math.log(max_budget / min_budget, eta)))
    out = []
    for s in range(s_max, -1, -1):
        n = int(math.ceil((s_max + 1) / (s + 1) * eta**s))
        rungs = []
        for i in range(s + 1):
            rungs.append((int(n * eta ** (-i)), max_budget * eta ** (i - s)))
        out.append(rungs)
    return out


class Hyperband:
    name = "hyperband"

    def __init__(self, space: Space, seed: int = 0, eta: int = 3, min_budget: float = 1 / 27, sampler: str = "random"):
        self.space, self.rng, self.eta, self.min_budget, self.seed = space, np.random.default_rng(seed), eta, min_budget, seed
        self.sampler = sampler
        if sampler == "tpe":
            self.name = "bohb-lite"
        self._tpe = TPE(space, seed=seed, n_init=0)

    def _new_configs(self, n: int, h: History) -> list[np.ndarray]:
        if self.sampler == "tpe":
            # Model the largest budget with enough observations (as in BOHB).
            for b in sorted({t.budget for t in h.trials}, reverse=True):
                obs = [t for t in h.trials if t.budget == b]
                if len(obs) >= self.space.dim + 2:
                    U, y = np.array([t.u for t in obs]), np.array([t.value for t in obs])
                    out = []
                    for _ in range(n):
                        out.append(self._tpe.suggest(U, y) if self.rng.random() > 1 / 3 else self.space.sample_unit(1, self.rng)[0])
                    return out
        return list(self.space.sample_unit(n, self.rng))

    def run(self, f, max_cost: float) -> History:
        """Cycle through brackets until `max_cost` full-budget-equivalents are spent."""
        h = History()
        while True:
            for bracket in hyperband_brackets(1.0, self.min_budget, self.eta):
                configs = [self.space.from_unit(u) for u in self._new_configs(bracket[0][0], h)]
                for i, (n_keep, budget) in enumerate(bracket):
                    configs = configs[:n_keep]
                    scored = []
                    for cfg in configs:
                        if (h.cost[-1] if h.cost else 0) + budget > max_cost:
                            return h
                        v = f(cfg, budget)
                        h.add(Trial(cfg, self.space.to_unit(cfg), v, budget))
                        scored.append((v, cfg))
                    scored.sort(key=lambda s: s[0])
                    nxt = bracket[i + 1][0] if i + 1 < len(bracket) else 0
                    configs = [c for _, c in scored[:nxt]]
