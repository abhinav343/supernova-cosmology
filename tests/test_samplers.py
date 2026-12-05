import numpy as np
import pytest

from snbayes.nested import nested_sampling
from snbayes.samplers import EnsembleSampler, integrated_autocorr_time, split_rhat


def gaussian_logp(mean, cov):
    icov = np.linalg.inv(cov)

    def logp(x):
        d = np.atleast_2d(x) - mean
        return -0.5 * np.einsum("ij,jk,ik->i", d, icov, d)
    return logp


def test_ensemble_sampler_recovers_correlated_gaussian():
    rng = np.random.default_rng(1)
    ndim = 4
    a = rng.normal(size=(ndim, ndim))
    cov = a @ a.T + ndim * np.eye(ndim)
    mean = rng.normal(size=ndim)
    s = EnsembleSampler(gaussian_logp(mean, cov), ndim, n_walkers=24, seed=2)
    res = s.run(mean + 0.1 * rng.normal(size=(24, ndim)), 4000)
    flat = res.flat(burn=1000)
    np.testing.assert_allclose(flat.mean(0), mean, atol=0.25)
    np.testing.assert_allclose(np.cov(flat.T), cov, rtol=0.2, atol=0.4)
    assert 0.2 < res.acceptance.mean() < 0.8
    assert np.all(split_rhat(res.chain[1000:]) < 1.05)


def test_autocorr_time_of_ar1_process():
    # AR(1) with coefficient phi has tau_int = (1 + phi) / (1 - phi)
    rng = np.random.default_rng(3)
    phi, n, walkers = 0.9, 40_000, 8
    x = np.zeros((n, walkers, 1))
    for t in range(1, n):
        x[t, :, 0] = phi * x[t - 1, :, 0] + rng.normal(size=walkers)
    tau = integrated_autocorr_time(x)[0]
    assert tau == pytest.approx((1 + phi) / (1 - phi), rel=0.15)


def test_nested_sampling_gaussian_evidence():
    # Normalised Gaussian likelihood well inside a unit-box prior -> Z = 1, log Z = 0.
    ndim, sigma = 2, 0.05

    def loglike(x):
        d = np.atleast_2d(x) - 0.5
        return -0.5 * np.sum(d**2, axis=1) / sigma**2 - ndim * np.log(np.sqrt(2 * np.pi) * sigma)

    res = nested_sampling(loglike, lambda u: np.atleast_2d(u), lambda t: np.ones(len(np.atleast_2d(t)), bool),
                          ndim, n_live=300, seed=4)
    assert res.log_z == pytest.approx(0.0, abs=4 * res.log_z_err + 0.1)
    np.testing.assert_allclose(res.samples.std(axis=0), sigma, rtol=0.2)
