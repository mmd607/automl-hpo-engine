"""Gaussian-process regression with a Matern-5/2 ARD kernel, written in numpy/scipy.

Kernel hyper-parameters (per-dimension length scales, signal variance, noise) are fit
by maximising the log marginal likelihood with L-BFGS-B from several restarts.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


def matern52(A: np.ndarray, B: np.ndarray, ls: np.ndarray, var: float) -> np.ndarray:
    d = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) / ls) ** 2, 0).sum(-1))
    s5 = np.sqrt(5.0) * d
    return var * (1 + s5 + 5.0 / 3.0 * d**2) * np.exp(-s5)


class GP:
    def __init__(self, n_restarts: int = 4, seed: int = 0):
        self.n_restarts, self.rng = n_restarts, np.random.default_rng(seed)

    def _nll(self, theta, X, y):
        ls, var, noise = np.exp(theta[:-2]), np.exp(theta[-2]), np.exp(theta[-1])
        K = matern52(X, X, ls, var) + (noise + 1e-8) * np.eye(len(X))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve(c, y)
        return 0.5 * y @ alpha + np.log(np.diag(c[0])).sum() + 0.5 * len(X) * np.log(2 * np.pi)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GP":
        self.X = np.asarray(X, float)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y) + 1e-12)
        yn = (np.asarray(y, float) - self.y_mean) / self.y_std
        d = X.shape[1]
        bounds = [(np.log(0.01), np.log(10.0))] * d + [(np.log(0.05), np.log(20.0)), (np.log(1e-6), np.log(0.5))]
        best = None
        starts = [np.r_[np.full(d, np.log(0.3)), 0.0, np.log(1e-3)]] + [
            np.array([self.rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(self.n_restarts)]
        for s in starts:
            r = minimize(self._nll, s, args=(self.X, yn), method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        self.theta = best.x
        ls, var, noise = np.exp(self.theta[:-2]), np.exp(self.theta[-2]), np.exp(self.theta[-1])
        self.ls, self.var, self.noise = ls, var, noise
        K = matern52(self.X, self.X, ls, var) + (noise + 1e-8) * np.eye(len(self.X))
        self.chol = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.chol, yn)
        return self

    def predict(self, Xs: np.ndarray):
        Ks = matern52(np.asarray(Xs, float), self.X, self.ls, self.var)
        mu = Ks @ self.alpha
        v = cho_solve(self.chol, Ks.T)
        var = np.maximum(self.var - np.einsum("ij,ji->i", Ks, v), 1e-12)
        return mu * self.y_std + self.y_mean, np.sqrt(var) * self.y_std


def expected_improvement(mu, sigma, best, xi: float = 0.01):
    """EI for MINIMISATION."""
    imp = best - mu - xi
    z = imp / sigma
    return imp * norm.cdf(z) + sigma * norm.pdf(z)
