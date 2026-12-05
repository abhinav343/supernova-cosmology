"""Loading the public Pantheon+ supernova compilation (Scolnic et al. 2022; Brout et al. 2022)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TABLE = "PantheonPlusSH0ES.dat"
COVARIANCE = "PantheonPlusSH0ES_STAT+SYS.cov"


@dataclass
class SupernovaSample:
    name: np.ndarray
    z_hd: np.ndarray      # Hubble-diagram redshift (CMB frame, peculiar-velocity corrected)
    z_hel: np.ndarray     # heliocentric redshift
    m_b: np.ndarray       # standardised, bias-corrected peak magnitude m_B,corr
    cov: np.ndarray       # full statistical + systematic covariance [mag^2]
    survey: np.ndarray

    def __len__(self) -> int:
        return len(self.z_hd)

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


def read_covariance(path: Path) -> np.ndarray:
    """Read the Pantheon+ covariance: first line is N, then N*N values in row-major order."""
    raw = np.loadtxt(path)
    n = int(raw[0])
    return raw[1:].reshape(n, n)


def load_pantheon(z_min: float = 0.01, data_dir: Path | str = DATA_DIR, diag_only: bool = False) -> SupernovaSample:
    """Return the cosmology sample used in Brout et al. (2022): all SNe with z_HD > z_min.

    The covariance matrix is cut consistently with the table, so off-diagonal systematic terms
    between the kept supernovae are preserved.
    """
    data_dir = Path(data_dir)
    table = pd.read_csv(data_dir / TABLE, sep=r"\s+")
    cov = read_covariance(data_dir / COVARIANCE)
    if cov.shape[0] != len(table):
        raise ValueError(f"covariance is {cov.shape}, table has {len(table)} rows")
    keep = (table["zHD"] > z_min).to_numpy()
    cov = cov[np.ix_(keep, keep)]
    if diag_only:
        cov = np.diag(np.diag(cov))
    t = table[keep]
    return SupernovaSample(
        name=t["CID"].to_numpy(),
        z_hd=t["zHD"].to_numpy(float),
        z_hel=t["zHEL"].to_numpy(float),
        m_b=t["m_b_corr"].to_numpy(float),
        cov=cov,
        survey=t["IDSURVEY"].to_numpy(int),
    )
