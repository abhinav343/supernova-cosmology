"""Baryon acoustic oscillation (BAO) distances from DESI DR2, and their combination with supernovae.

BAO surveys measure distances in units of the sound horizon r_d, a standard ruler:

    D_M / r_d   transverse comoving distance (separation across the sky)
    D_H / r_d   c / (H(z) r_d)               (separation along the line of sight)
    D_V / r_d   [z D_M^2 D_H]^(1/3) / r_d    (angle average, used where the data cannot be split)

Every distance is c/H0 times a dimensionless function of the expansion history, so H0 and r_d enter only as a
product. The free parameter is h r_d in Mpc, with h = H0 / (100 km/s/Mpc), and D / r_d = (c / 100) / (h r_d) x (D in
units of c/H0). BAO alone therefore measure the shape of the expansion history but not H0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cosmology import C_KM_S, DistanceGrid, hubble_E
from .data import DATA_DIR
from .models import Model

MEAN_FILE = "desi_gaussian_bao_ALL_GCcomb_mean.txt"
COV_FILE = "desi_gaussian_bao_ALL_GCcomb_cov.txt"
KINDS = ("DV_over_rs", "DM_over_rs", "DH_over_rs")


@dataclass
class BAOData:
    z: np.ndarray          # effective redshift
    value: np.ndarray      # measured D / r_d
    kind: np.ndarray       # which distance each row holds, one of KINDS
    cov: np.ndarray

    def __len__(self) -> int:
        return len(self.z)

    def without_redshift(self, z: float) -> "BAOData":
        """The same data with every measurement at effective redshift ``z`` removed."""
        keep = ~np.isclose(self.z, z)
        if keep.all():
            raise ValueError(f"no measurement at z = {z}")
        return BAOData(self.z[keep], self.value[keep], self.kind[keep], self.cov[np.ix_(keep, keep)])


def load_desi(data_dir: Path | str = DATA_DIR) -> BAOData:
    """Read the DESI DR2 compilation (13 measurements in 7 redshift bins).

    The quantity is read from each row, not inferred from its position: the Lyman-alpha pair at z = 2.33 lists
    D_H before D_M, the reverse of every other bin.
    """
    data_dir = Path(data_dir)
    rows = [line.split() for line in (data_dir / MEAN_FILE).read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    kind = np.array([r[2] for r in rows])
    if not set(kind) <= set(KINDS):
        raise ValueError(f"unknown BAO quantities: {set(kind) - set(KINDS)}")
    cov = np.loadtxt(data_dir / COV_FILE)
    if cov.shape != (len(rows), len(rows)):
        raise ValueError(f"covariance is {cov.shape} for {len(rows)} measurements")
    return BAOData(np.array([float(r[0]) for r in rows]), np.array([float(r[1]) for r in rows]), kind, cov)


def predict_bao(data: BAOData, om, ok, w0, wa, hrd, grid: DistanceGrid | None = None) -> np.ndarray:
    """Predicted D / r_d for a batch of k models, shape (k, len(data))."""
    om, ok, w0, wa, hrd = np.broadcast_arrays(*(np.atleast_1d(np.asarray(p, float)) for p in (om, ok, w0, wa, hrd)))
    grid = grid or DistanceGrid()
    dm = grid.transverse_dimless(data.z, om, ok, w0, wa)
    dh = 1.0 / hubble_E(data.z[None, :], om[:, None], ok[:, None], w0[:, None], wa[:, None])
    dv = np.cbrt(data.z * dm**2 * dh)
    out = np.where(data.kind == "DM_over_rs", dm, np.where(data.kind == "DH_over_rs", dh, dv))
    return (C_KM_S / 100.0) / hrd[:, None] * out


class BAOLikelihood:
    """Gaussian BAO likelihood. The last column of ``theta`` is h r_d [Mpc]; the others belong to ``model``."""

    def __init__(self, data: BAOData, model: Model):
        self.data, self.model = data, model
        self.grid = DistanceGrid(z_max=float(data.z.max()) * 1.05)
        self._cinv = np.linalg.inv(data.cov)

    def chi2(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        r = self.data.value - predict_bao(self.data, *self.model.cosmology(theta[:, :-1]), theta[:, -1], self.grid)
        return np.einsum("ij,jk,ik->i", r, self._cinv, r)

    def log_likelihood(self, theta: np.ndarray) -> np.ndarray:
        ll = -0.5 * self.chi2(theta)
        return np.where(np.isfinite(ll), ll, -np.inf)


class JointPosterior:
    """Posterior for (model parameters, h r_d) from any combination of BAO and supernova likelihoods.

    The two probes are independent, so their log-likelihoods add. They share the expansion history but each has its
    own calibration nuisance: h r_d for BAO (sampled), the magnitude offset for supernovae (marginalised
    analytically inside ``SNLikelihood``).
    """

    def __init__(self, model: Model, bao: BAOLikelihood | None = None, sn=None, hrd_bounds=(50.0, 200.0)):
        if bao is None and sn is None:
            raise ValueError("give at least one likelihood")
        self.model, self.bao, self.sn, self.hrd_bounds = model, bao, sn, hrd_bounds
        self.ndim = model.ndim + (bao is not None)

    def split(self, theta):
        theta = np.atleast_2d(theta)
        return theta[:, : self.model.ndim], theta

    def in_support(self, theta: np.ndarray) -> np.ndarray:
        cosmo, theta = self.split(theta)
        ok = self.model.in_support(cosmo)
        if self.bao is not None:
            ok &= (theta[:, -1] >= self.hrd_bounds[0]) & (theta[:, -1] <= self.hrd_bounds[1])
        return ok

    def log_likelihood(self, theta: np.ndarray) -> np.ndarray:
        cosmo, theta = self.split(theta)
        out = np.zeros(len(theta))
        if self.bao is not None:
            out += self.bao.log_likelihood(theta)
        if self.sn is not None:
            out += self.sn.log_likelihood(cosmo)
        return out

    def log_posterior(self, theta: np.ndarray) -> np.ndarray:
        """Uniform priors, so this is the log-likelihood inside the support and -inf outside."""
        theta = np.atleast_2d(theta)
        out = np.full(len(theta), -np.inf)
        ok = self.in_support(theta)
        if ok.any():
            out[ok] = self.log_likelihood(theta[ok])
        return out

    def chi2_profiled(self, theta: np.ndarray) -> np.ndarray:
        """Total chi^2 with the supernova magnitude offset minimised rather than marginalised."""
        cosmo, theta = self.split(theta)
        out = np.zeros(len(theta))
        if self.bao is not None:
            out += self.bao.chi2(theta)
        if self.sn is not None:
            out += self.sn.chi2_profiled(cosmo)
        return out
