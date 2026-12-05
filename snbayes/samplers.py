"""MCMC from scratch: the affine-invariant ensemble sampler and convergence diagnostics.

The sampler implements the "stretch move" of Goodman & Weare (2010) with the parallel
red/blue split of Foreman-Mackey et al. (2013). Because the target density is evaluated
for half of the ensemble at once, a vectorised log-posterior makes it very fast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class ChainResult:
    chain: np.ndarray          # (n_steps, n_walkers, ndim)
    log_prob: np.ndarray       # (n_steps, n_walkers)
    acceptance: np.ndarray     # per-walker acceptance fraction

    def flat(self, burn: int = 0, thin: int = 1) -> np.ndarray:
        c = self.chain[burn::thin]
        return c.reshape(-1, c.shape[-1])


class EnsembleSampler:
    def __init__(self, log_prob: Callable[[np.ndarray], np.ndarray], ndim: int,
                 n_walkers: int = 32, a: float = 2.0, seed: int | None = None):
        if n_walkers < 2 * ndim or n_walkers % 2:
            raise ValueError("use an even number of walkers, at least 2 * ndim")
        self.log_prob = log_prob
        self.ndim, self.n_walkers, self.a = ndim, n_walkers, a
        self.rng = np.random.default_rng(seed)

    def _sample_z(self, n: int) -> np.ndarray:
        # g(z) ∝ 1/sqrt(z) on [1/a, a]  ->  z = ((a - 1) u + 1)^2 / a
        u = self.rng.random(n)
        return ((self.a - 1.0) * u + 1.0) ** 2 / self.a

    def run(self, p0: np.ndarray, n_steps: int) -> ChainResult:
        x = np.array(p0, dtype=float)
        lp = self.log_prob(x)
        if not np.all(np.isfinite(lp)):
            raise ValueError("all initial walkers must have finite log-probability")
        half = self.n_walkers // 2
        chain = np.empty((n_steps, self.n_walkers, self.ndim))
        lps = np.empty((n_steps, self.n_walkers))
        accepted = np.zeros(self.n_walkers)
        for step in range(n_steps):
            for first, second in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
                active, partners = x[first], x[second]
                n = len(active)
                z = self._sample_z(n)
                c = partners[self.rng.integers(len(partners), size=n)]
                proposal = c + z[:, None] * (active - c)
                lp_new = self.log_prob(proposal)
                log_ratio = (self.ndim - 1) * np.log(z) + lp_new - lp[first]
                accept = np.log(self.rng.random(n)) < log_ratio
                idx = np.arange(self.n_walkers)[first][accept]
                x[idx] = proposal[accept]
                lp[idx] = lp_new[accept]
                accepted[idx] += 1
            chain[step], lps[step] = x, lp
        return ChainResult(chain, lps, accepted / n_steps)


# --------------------------------------------------------------------------- diagnostics
def autocorr_function(x: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation function of a 1-D series, via FFT."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    f = np.fft.rfft(x - x.mean(), n=2 * _next_pow2(n))
    acf = np.fft.irfft(f * np.conjugate(f))[:n]
    return acf / acf[0]


def _next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def integrated_autocorr_time(chain: np.ndarray, c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time per parameter for a (n_steps, n_walkers, ndim) chain.

    The ACF is averaged over walkers and summed up to the automatic window of Sokal (1997):
    the smallest M with M >= c * tau(M).
    """
    n_steps, n_walkers, ndim = chain.shape
    taus = np.empty(ndim)
    for k in range(ndim):
        rho = np.mean([autocorr_function(chain[:, w, k]) for w in range(n_walkers)], axis=0)
        tau_m = 2.0 * np.cumsum(rho) - 1.0
        m = np.arange(len(tau_m))
        window = np.argmax(m >= c * tau_m) if np.any(m >= c * tau_m) else len(tau_m) - 1
        taus[k] = tau_m[window]
    return taus


def split_rhat(chain: np.ndarray) -> np.ndarray:
    """Split-R-hat (Gelman et al. 2013) treating each walker half as a separate chain."""
    n_steps = chain.shape[0] // 2 * 2
    halves = np.concatenate([chain[: n_steps // 2], chain[n_steps // 2: n_steps]], axis=1)
    n = halves.shape[0]
    chain_means = halves.mean(axis=0)               # (m, ndim)
    chain_vars = halves.var(axis=0, ddof=1)
    W = chain_vars.mean(axis=0)
    B = n * chain_means.var(axis=0, ddof=1)
    var_hat = (n - 1) / n * W + B / n
    return np.sqrt(var_hat / W)


def summarize(samples: np.ndarray, names: list[str]) -> dict:
    """Median and 68% equal-tailed credible interval for each parameter."""
    out = {}
    for i, n in enumerate(names):
        lo, med, hi = np.percentile(samples[:, i], [15.865, 50, 84.135])
        out[n] = {"median": float(med), "minus": float(med - lo), "plus": float(hi - med),
                  "mean": float(samples[:, i].mean()), "std": float(samples[:, i].std())}
    return out
