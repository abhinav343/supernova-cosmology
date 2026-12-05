"""Cosmological models compared in this project, with their (uniform) priors."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Model:
    name: str
    params: list[str]
    labels: list[str]
    bounds: list[tuple[float, float]]
    _cosmology: Callable[[np.ndarray], tuple]
    constraint: Callable[[np.ndarray], np.ndarray] | None = field(default=None)

    @property
    def ndim(self) -> int:
        return len(self.params)

    def cosmology(self, theta: np.ndarray):
        """Map parameter vectors (k, ndim) to (om, ok, w0, wa) arrays of length k."""
        return self._cosmology(np.atleast_2d(theta))

    def in_support(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        ok = np.all((theta >= lo) & (theta <= hi), axis=1)
        if self.constraint is not None:
            ok &= self.constraint(theta)
        return ok

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        """Uniform prior over the box (normalised), restricted by any physical constraint."""
        vol = np.prod([hi - lo for lo, hi in self.bounds])
        return np.where(self.in_support(theta), -np.log(vol), -np.inf)

    def from_unit_cube(self, u: np.ndarray) -> np.ndarray:
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        return lo + np.atleast_2d(u) * (hi - lo)


def _zeros(t):
    return np.zeros(len(t))


FLAT_LCDM = Model(
    name="flat_lcdm",
    params=["om"],
    labels=[r"$\Omega_m$"],
    bounds=[(0.0, 1.0)],
    _cosmology=lambda t: (t[:, 0], _zeros(t), -np.ones(len(t)), _zeros(t)),
)

LCDM = Model(
    name="lcdm",
    params=["om", "ol"],
    labels=[r"$\Omega_m$", r"$\Omega_\Lambda$"],
    bounds=[(0.0, 1.0), (0.0, 1.6)],
    # Omega_k = 1 - Omega_m - Omega_Lambda
    _cosmology=lambda t: (t[:, 0], 1.0 - t[:, 0] - t[:, 1], -np.ones(len(t)), _zeros(t)),
)

FLAT_WCDM = Model(
    name="flat_wcdm",
    params=["om", "w"],
    labels=[r"$\Omega_m$", r"$w$"],
    bounds=[(0.0, 1.0), (-3.0, 0.0)],
    _cosmology=lambda t: (t[:, 0], _zeros(t), t[:, 1], _zeros(t)),
)

FLAT_W0WA = Model(
    name="flat_w0wa",
    params=["om", "w0", "wa"],
    labels=[r"$\Omega_m$", r"$w_0$", r"$w_a$"],
    bounds=[(0.0, 1.0), (-3.0, 1.0), (-8.0, 4.0)],
    _cosmology=lambda t: (t[:, 0], _zeros(t), t[:, 1], t[:, 2]),
    # Dark energy must stay subdominant in the early Universe: w0 + wa < 0.
    constraint=lambda t: (t[:, 1] + t[:, 2]) < 0.0,
)

MODELS = {m.name: m for m in (FLAT_LCDM, LCDM, FLAT_WCDM, FLAT_W0WA)}
