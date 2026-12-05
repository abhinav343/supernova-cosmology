import numpy as np
from scipy.integrate import quad

from snbayes.data import SupernovaSample
from snbayes.likelihood import SNLikelihood
from snbayes.models import FLAT_LCDM


def toy_sample(n=60, om=0.3, offset=-19.3 + 25 + 5 * np.log10(299792.458 / 70), seed=0):
    from snbayes.cosmology import DistanceGrid

    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.02, 1.2, n))
    a = rng.normal(scale=0.03, size=(n, n))
    cov = np.diag(rng.uniform(0.08, 0.15, n) ** 2) + a @ a.T / n
    mu = DistanceGrid().distance_modulus(z, z, om)[0]
    # m = mu(H0=70) + M_B ; here we fold everything into one offset relative to mu(H0=70)
    m = mu - 25 - 5 * np.log10(299792.458 / 70) + offset + rng.multivariate_normal(np.zeros(n), cov)
    return SupernovaSample(np.arange(n), z, z, m, cov, np.zeros(n, int))


def test_analytic_marginalisation_matches_numerical_integral():
    sample = toy_sample()
    like = SNLikelihood(sample, FLAT_LCDM)
    theta = np.array([[0.31]])
    analytic = like.log_likelihood(theta)[0]

    icov = np.linalg.inv(sample.cov)
    r0 = sample.m_b - like.mu_model(theta)[0]
    m_hat = like.best_offset(theta)[0]

    def integrand(m):
        r = r0 - m
        return np.exp(-0.5 * (r @ icov @ r) - analytic)

    numeric = np.log(quad(integrand, m_hat - 1, m_hat + 1, points=[m_hat])[0]) + analytic
    assert abs(numeric - analytic) < 1e-6


def test_likelihood_peaks_near_truth():
    sample = toy_sample(n=400, om=0.3, seed=5)
    like = SNLikelihood(sample, FLAT_LCDM)
    grid = np.linspace(0.05, 0.6, 221)[:, None]
    best = grid[np.argmax(like.log_likelihood(grid)), 0]
    assert abs(best - 0.3) < 0.08


def test_prior_rejects_out_of_bounds():
    sample = toy_sample()
    like = SNLikelihood(sample, FLAT_LCDM)
    assert np.isneginf(like.log_posterior(np.array([[-0.1]]))[0])
    assert np.isneginf(like.log_posterior(np.array([[1.2]]))[0])
