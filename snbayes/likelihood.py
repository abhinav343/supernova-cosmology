"""Gaussian supernova likelihood with the absolute magnitude marginalised analytically.

Supernovae measure *relative* distances: the absolute magnitude M_B and the Hubble constant
enter only through the combination  script-M = M_B + 5 log10(c/H0) + 25,  so we integrate that
offset out exactly (Goliath et al. 2001; Conley et al. 2011). For residuals r = m - mu(theta) and
inverse covariance C^-1:

    A = r^T C^-1 r,   B = 1^T C^-1 r,   S = 1^T C^-1 1
    chi2_marg = A - B^2 / S + ln(S / 2 pi)

The ln S term is the same for every model, so it cancels in Bayes factors.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .cosmology import DistanceGrid
from .data import SupernovaSample
from .models import Model


class SNLikelihood:
    def __init__(self, sample: SupernovaSample, model: Model, grid: DistanceGrid | None = None):
        self.sample = sample
        self.model = model
        self.grid = grid or DistanceGrid(z_max=float(sample.z_hd.max()) * 1.05)
        # Invert once via Cholesky; a dense mat-vec is then much faster than two triangular
        # solves per evaluation (important for nested sampling, which evaluates one point at a time).
        cho = cho_factor(sample.cov, lower=True)
        self._cinv = cho_solve(cho, np.eye(len(sample)))
        self._cinv = 0.5 * (self._cinv + self._cinv.T)
        ones = np.ones(len(sample))
        self._cinv_one = self._cinv @ ones
        self._S = float(ones @ self._cinv_one)
        self.n_data = len(sample)

    # -- core ---------------------------------------------------------------
    def mu_model(self, theta: np.ndarray) -> np.ndarray:
        om, ok, w0, wa = self.model.cosmology(np.atleast_2d(theta))
        return self.grid.distance_modulus(self.sample.z_hd, self.sample.z_hel, om, ok, w0, wa)

    def chi2_components(self, theta: np.ndarray):
        r = self.sample.m_b[None, :] - self.mu_model(theta)          # (k, N)
        # Unphysical models (e.g. "bouncing" universes with E(z)^2 < 0) give NaN distances.
        good = np.all(np.isfinite(r), axis=1)
        A = np.full(len(r), np.inf)
        B = np.zeros(len(r))
        if good.any():
            rg = r[good]
            cinv_r = rg @ self._cinv                                     # (k, N)
            A[good] = np.einsum("ij,ij->i", rg, cinv_r)
            B[good] = rg @ self._cinv_one
        return A, B

    def chi2_profiled(self, theta: np.ndarray) -> np.ndarray:
        """chi^2 minimised over the magnitude offset (used for AIC/BIC and best fits)."""
        A, B = self.chi2_components(theta)
        return A - B**2 / self._S

    def best_offset(self, theta: np.ndarray) -> np.ndarray:
        """Best-fitting script-M for given cosmology (mag)."""
        _, B = self.chi2_components(theta)
        return B / self._S

    def log_likelihood(self, theta: np.ndarray) -> np.ndarray:
        chi2 = self.chi2_profiled(theta) + np.log(self._S / (2 * np.pi))
        out = -0.5 * chi2
        return np.where(np.isfinite(out), out, -np.inf)

    def log_posterior(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        lp = self.model.log_prior(theta)
        out = np.full(len(theta), -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            out[ok] = lp[ok] + self.log_likelihood(theta[ok])
        return out
