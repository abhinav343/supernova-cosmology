import numpy as np
import pytest

from snbayes.bao import COV_FILE, MEAN_FILE, BAOData, BAOLikelihood, JointPosterior, load_desi, predict_bao
from snbayes.cosmology import C_KM_S
from snbayes.models import FLAT_LCDM, FLAT_W0WA

Z = np.array([0.3, 0.5, 0.5, 2.33, 2.33])
KIND = np.array(["DV_over_rs", "DM_over_rs", "DH_over_rs", "DH_over_rs", "DM_over_rs"])


def bao_data(value=None, cov=None):
    return BAOData(Z, np.zeros(5) if value is None else value, KIND, np.eye(5) if cov is None else cov)


def test_matter_only_universe_matches_closed_form():
    # Omega_m = 1: E = (1+z)^1.5, so D_H = (1+z)^-1.5 and D_M = 2 [1 - (1+z)^-0.5] in units of c/H0
    hrd = 100.0
    dh, dm = (1 + Z) ** -1.5, 2 * (1 - (1 + Z) ** -0.5)
    expected = np.where(KIND == "DH_over_rs", dh, np.where(KIND == "DM_over_rs", dm, np.cbrt(Z * dm**2 * dh)))
    np.testing.assert_allclose(predict_bao(bao_data(), 1.0, 0.0, -1.0, 0.0, hrd)[0], C_KM_S / 100 / hrd * expected, rtol=1e-5)


def test_predictions_match_astropy_including_curvature():
    cosmology = pytest.importorskip("astropy.cosmology")
    h, hrd = 0.7, 98.0
    ref = cosmology.w0waCDM(H0=100 * h, Om0=0.25, Ode0=0.70, w0=-0.9, wa=-0.3, Tcmb0=0)
    dm = ref.comoving_transverse_distance(Z).value
    dh = C_KM_S / ref.H(Z).value
    expected = np.where(KIND == "DH_over_rs", dh, np.where(KIND == "DM_over_rs", dm, np.cbrt(Z * dm**2 * dh))) / (hrd / h)
    np.testing.assert_allclose(predict_bao(bao_data(), 0.25, 0.05, -0.9, -0.3, hrd)[0], expected, rtol=1e-4)


def test_batch_matches_single_models():
    om, hrd = np.array([0.25, 0.3, 0.35]), np.array([95.0, 100.0, 105.0])
    batch = predict_bao(bao_data(), om, 0.0, -1.0, 0.0, hrd)
    for i in range(3):
        np.testing.assert_allclose(batch[i], predict_bao(bao_data(), om[i], 0.0, -1.0, 0.0, hrd[i])[0])


def test_loader_reads_the_quantity_from_each_row(tmp_path):
    # the z = 2.33 pair is listed D_H first, unlike the other bins
    (tmp_path / MEAN_FILE).write_text("# [z] [value at z] [quantity]\n0.51 13.6 DM_over_rs\n0.51 21.9 DH_over_rs\n"
                                      "2.33 8.6 DH_over_rs\n2.33 39.0 DM_over_rs\n")
    np.savetxt(tmp_path / COV_FILE, np.diag([1.0, 2.0, 3.0, 4.0]))
    d = load_desi(tmp_path)
    assert d.kind.tolist() == ["DM_over_rs", "DH_over_rs", "DH_over_rs", "DM_over_rs"]
    assert d.value[2] == 8.6 and len(d) == 4
    cut = d.without_redshift(0.51)
    assert cut.value.tolist() == [8.6, 39.0]
    np.testing.assert_allclose(cut.cov, np.diag([3.0, 4.0]))
    with pytest.raises(ValueError):
        d.without_redshift(1.0)


def test_likelihood_uses_off_diagonal_covariance_and_peaks_at_truth():
    a = np.random.default_rng(0).normal(size=(5, 5))
    cov = 0.01 * (a @ a.T + np.eye(5))
    truth = np.array([[0.3, 100.0]])
    value = predict_bao(bao_data(), 0.3, 0.0, -1.0, 0.0, 100.0)[0]
    like = BAOLikelihood(bao_data(value, cov), FLAT_LCDM)
    assert like.chi2(truth)[0] == pytest.approx(0.0, abs=1e-5)      # the two calls use different integration grids
    other = np.array([[0.32, 99.0]])
    r = value - predict_bao(bao_data(), 0.32, 0.0, -1.0, 0.0, 99.0)[0]
    assert like.chi2(other)[0] == pytest.approx(r @ np.linalg.solve(cov, r), rel=1e-3)
    assert like.log_likelihood(truth)[0] > like.log_likelihood(other)[0]


def test_joint_posterior_adds_likelihoods_and_respects_priors():
    value = predict_bao(bao_data(), 0.3, 0.0, -1.0, 0.0, 100.0)[0]
    bao = BAOLikelihood(bao_data(value), FLAT_W0WA)

    class FakeSN:
        def log_likelihood(self, theta):
            return -theta[:, 0]

    joint = JointPosterior(FLAT_W0WA, bao, FakeSN())
    theta = np.array([[0.3, -0.9, -0.2, 101.0], [0.3, 0.5, 1.0, 101.0], [0.3, -0.9, -0.2, 500.0]])
    out = joint.log_posterior(theta)
    assert joint.ndim == 4
    assert out[0] == pytest.approx(bao.log_likelihood(theta[:1])[0] - 0.3)
    assert np.isneginf(out[1]) and np.isneginf(out[2])      # w0 + wa > 0, and h r_d outside its prior
