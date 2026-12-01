"""Search-space definition with a bijection to the unit hypercube.

Every optimiser works in [0, 1]^d. Log-scaled floats, integers and categoricals are
mapped there and back, so the same GP/TPE code handles mixed spaces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Float:
    low: float
    high: float
    log: bool = False

    def to_unit(self, v):
        if self.log:
            return (math.log(v) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        return (v - self.low) / (self.high - self.low)

    def from_unit(self, u):
        u = min(max(u, 0.0), 1.0)
        if self.log:
            return float(math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low))))
        return float(self.low + u * (self.high - self.low))


@dataclass(frozen=True)
class Int:
    low: int
    high: int
    log: bool = False

    def _cont(self) -> Float:
        # Each integer owns an equal-width slice of the unit interval (on log scale if requested).
        return Float(self.low, self.high + 0.999, True) if self.log else Float(self.low - 0.4999, self.high + 0.4999)

    def to_unit(self, v):
        return self._cont().to_unit(v + 0.5 if self.log else v)

    def from_unit(self, u):
        x = self._cont().from_unit(u)
        v = math.floor(x) if self.log else round(x)
        return int(min(self.high, max(self.low, v)))


@dataclass(frozen=True)
class Categorical:
    choices: tuple

    def to_unit(self, v):
        return (self.choices.index(v) + 0.5) / len(self.choices)

    def from_unit(self, u):
        return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]


class Space:
    def __init__(self, params: dict):
        self.params = dict(params)
        self.names = list(params)

    @property
    def dim(self) -> int:
        return len(self.names)

    def to_unit(self, config: dict) -> np.ndarray:
        return np.array([self.params[n].to_unit(config[n]) for n in self.names])

    def from_unit(self, u) -> dict:
        return {n: self.params[n].from_unit(float(v)) for n, v in zip(self.names, u)}

    def sample_unit(self, n: int, rng) -> np.ndarray:
        return rng.random((n, self.dim))

    def categorical_mask(self) -> np.ndarray:
        return np.array([isinstance(self.params[n], Categorical) for n in self.names])
