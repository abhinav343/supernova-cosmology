"""Full analysis: fits, MCMC, evidences, derived quantities and all figures.

Usage:  python scripts/run_analysis.py [--quick]
Outputs go to figures/ and results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snbayes import (DistanceGrid, EnsembleSampler, MODELS, SNLikelihood, deceleration_q,  # noqa: E402
                     integrated_autocorr_time, load_pantheon, split_rhat, summarize)
from snbayes.nested import nested_sampling  # noqa: E402
from snbayes.plotting import COLORS, contour2d, corner  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def fit_map(like: SNLikelihood, rng) -> tuple[np.ndarray, float]:
    """Maximum a posteriori point from several Nelder-Mead starts drawn from the prior."""
    m = like.model
    best_x, best_f = None, np.inf
    starts = [s for s in m.from_unit_cube(rng.random((200, m.ndim))) if m.in_support(s[None])[0]][:8]
    for x0 in starts:
        r = minimize(lambda t: -like.log_posterior(t[None])[0] if m.in_support(t[None])[0] else 1e30,
                     x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        if r.fun < best_f:
            best_x, best_f = r.x, r.fun
    return best_x, float(like.chi2_profiled(best_x[None])[0])


def run_mcmc(like: SNLikelihood, x_map: np.ndarray, n_steps: int, seed: int):
    nd = like.model.ndim
    n_walkers = max(32, 4 * nd)
    rng = np.random.default_rng(seed)
    p0 = x_map + 1e-3 * rng.standard_normal((n_walkers, nd))
    p0 = np.array([p if like.model.in_support(p[None])[0] else x_map for p in p0])
    sampler = EnsembleSampler(like.log_posterior, nd, n_walkers=n_walkers, seed=seed)
    res = sampler.run(p0, n_steps)
    burn = n_steps // 5
    tau = integrated_autocorr_time(res.chain[burn:])
    rhat = split_rhat(res.chain[burn:])
    thin = max(1, int(np.min(tau) / 2))
    return res, res.flat(burn=burn, thin=thin), tau, rhat


# MCMC length per model: the 3-parameter CPL model has much longer autocorrelation times (strong
# w0-wa degeneracy), so it gets a longer chain to reach split-R-hat < 1.01 and thousands of effective samples.
STEPS = {"flat_lcdm": 6000, "lcdm": 10000, "flat_wcdm": 12000, "flat_w0wa": 40000}


def analyse_model(args):
    """Fit one model (runs in its own process): MAP, MCMC with diagnostics, and nested-sampling evidence."""
    name, n_steps, n_live, diag_only = args
    sample = load_pantheon(diag_only=diag_only)
    model = MODELS[name]
    like = SNLikelihood(sample, model)
    x_map, chi2 = fit_map(like, np.random.default_rng(2026))
    res, flat, tau, rhat = run_mcmc(like, x_map, n_steps, seed=11)
    if diag_only:
        return name, None, flat, None
    ns = nested_sampling(like.log_likelihood, lambda u, m=model: m.from_unit_cube(u), model.in_support,
                         model.ndim, n_live=n_live, seed=7)
    k = model.ndim + 1  # + the marginalised magnitude offset
    n = like.n_data
    burn = n_steps // 5
    out = {
        "params": summarize(flat, model.params),
        "map": dict(zip(model.params, map(float, x_map))),
        "chi2_min": chi2, "dof": n - k, "chi2_per_dof": chi2 / (n - k),
        "aic": chi2 + 2 * k, "bic": chi2 + k * np.log(n),
        "log_evidence": ns.log_z, "log_evidence_err": ns.log_z_err,
        "mcmc_steps": n_steps, "walkers": int(res.chain.shape[1]),
        "acceptance": float(res.acceptance.mean()),
        "tau": dict(zip(model.params, map(float, tau))),
        "rhat": dict(zip(model.params, map(float, rhat))),
        "n_effective": int((n_steps - burn) * res.chain.shape[1] / np.max(tau)),
    }
    traces = res if name == "flat_lcdm" else None
    return name, out, flat, traces


def main(quick: bool = False):
    import os
    from concurrent.futures import ProcessPoolExecutor

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    sample = load_pantheon()
    print(f"Pantheon+ cosmology sample: {len(sample)} SNe, z = {sample.z_hd.min():.4f} - {sample.z_hd.max():.3f}", flush=True)
    n_live = 120 if quick else 400
    jobs = [(name, 1500 if quick else STEPS[name], n_live, False) for name in MODELS]
    jobs.append(("lcdm", 1500 if quick else STEPS["lcdm"], n_live, True))       # diagonal-covariance comparison
    summary = {"n_sne": len(sample), "models": {}}
    chains = {}
    flat_diag = None
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for name, out, flat, traces in ex.map(analyse_model, jobs):
            if out is None:
                flat_diag = flat
                continue
            summary["models"][name] = out
            chains[name] = flat
            np.savez_compressed(RES / f"chain_{name}.npz", samples=flat.astype(np.float32), params=MODELS[name].params)
            print(f"  {name:10s} chi2={out['chi2_min']:8.2f}  logZ={out['log_evidence']:8.2f}+-{out['log_evidence_err']:.2f}  "
                  f"tau={[round(v, 1) for v in out['tau'].values()]}  Rhat={[round(v, 3) for v in out['rhat'].values()]}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if traces is not None:
                plot_traces(traces, MODELS[name])
    summary["models"] = {k: summary["models"][k] for k in MODELS}

    # ---- relative model comparison (reference: flat LCDM)
    ref = summary["models"]["flat_lcdm"]
    for name, s in summary["models"].items():
        s["delta_aic"] = s["aic"] - ref["aic"]
        s["delta_bic"] = s["bic"] - ref["bic"]
        s["ln_bayes_factor_vs_flat_lcdm"] = s["log_evidence"] - ref["log_evidence"]

    # ---- derived quantities
    om = chains["flat_lcdm"][:, 0]
    q0 = 1.5 * om - 1.0
    z_t = (2 * (1 - om) / om) ** (1 / 3) - 1
    lc = chains["lcdm"]
    q0_nonflat = lc[:, 0] / 2 - lc[:, 1]
    summary["derived"] = {
        "flat_lcdm_q0": summarize(q0[:, None], ["q0"])["q0"],
        "flat_lcdm_transition_redshift": summarize(z_t[:, None], ["z_t"])["z_t"],
        "lcdm_omega_k": summarize((1 - lc[:, 0] - lc[:, 1])[:, None], ["ok"])["ok"],
        "lcdm_prob_accelerating_q0_lt_0": float(np.mean(q0_nonflat < 0)),
        "lcdm_prob_omega_lambda_gt_0": float(np.mean(lc[:, 1] > 0)),
    }

    # Diagonal-only covariance comparison for the Omega_m - Omega_Lambda plane
    summary["lcdm_diag_only_cov"] = summarize(flat_diag, MODELS["lcdm"].params)

    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_table(summary)

    plot_hubble(sample, summary)
    for name, model in MODELS.items():
        fig = corner(chains[name], model.labels, color=COLORS[list(MODELS).index(name)])
        fig.suptitle(f"Posterior: {name.replace('_', ' ')}", y=1.0)
        fig.savefig(FIG / f"corner_{name}.png", bbox_inches="tight")
        plt.close(fig)
    plot_om_ol(chains["lcdm"], flat_diag)
    plot_w0wa(chains["flat_w0wa"])
    plot_q_of_z(chains["flat_lcdm"], chains["flat_w0wa"])
    print(f"done in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- figures
def plot_traces(res, model):
    fig, axes = plt.subplots(model.ndim + 1, 1, figsize=(8, 2.2 * (model.ndim + 1)), sharex=True)
    for k in range(model.ndim):
        axes[k].plot(res.chain[:, :, k], lw=0.4, alpha=0.5, color=COLORS[0])
        axes[k].set_ylabel(model.labels[k])
    axes[-1].plot(res.log_prob, lw=0.4, alpha=0.5, color=COLORS[1])
    axes[-1].set_ylabel("log posterior")
    axes[-1].set_xlabel("step")
    fig.suptitle("Walker traces (flat ΛCDM)")
    fig.tight_layout()
    fig.savefig(FIG / "traces_flat_lcdm.png")
    plt.close(fig)


def plot_hubble(sample, summary):
    from snbayes.models import FLAT_LCDM

    like = SNLikelihood(sample, FLAT_LCDM)
    om = summary["models"]["flat_lcdm"]["map"]["om"]
    offset = like.best_offset(np.array([[om]]))[0]
    mu_obs = sample.m_b - offset
    zz = np.geomspace(0.009, 2.4, 400)
    grid = DistanceGrid(z_max=2.5)
    mu_best = grid.distance_modulus(zz, zz, om)[0]
    mu_empty = grid.distance_modulus(zz, zz, 0.0, ok=1.0)[0]          # coasting, empty universe
    mu_eds = grid.distance_modulus(zz, zz, 1.0)[0]                     # Einstein-de Sitter

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.errorbar(sample.z_hd, mu_obs, yerr=sample.sigma, fmt=".", ms=2.5, color="0.35", ecolor="0.8", elinewidth=0.6, alpha=0.8,
                label=f"Pantheon+ ({len(sample)} SNe Ia)")
    a1.plot(zz, mu_best, color=COLORS[0], lw=2, label=fr"flat ΛCDM, $\Omega_m$ = {om:.3f}")
    a1.set_xscale("log"); a1.set_ylabel(r"distance modulus $\mu$ [mag]")
    a1.legend(loc="lower right")

    model_at_sn = grid.distance_modulus(sample.z_hd, sample.z_hel, om)[0]
    resid = mu_obs - model_at_sn
    a2.scatter(sample.z_hd, resid, s=2, color="0.6", alpha=0.5)
    bins = np.geomspace(0.01, 2.3, 16)
    idx = np.digitize(sample.z_hd, bins)
    w = 1 / sample.sigma**2
    bc, bm, be = [], [], []
    for i in range(1, len(bins)):
        sel = idx == i
        if sel.sum() > 3:
            bc.append(np.exp(np.mean(np.log(sample.z_hd[sel])))); bm.append(np.average(resid[sel], weights=w[sel]))
            be.append(1 / np.sqrt(w[sel].sum()))
    a2.errorbar(bc, bm, be, fmt="o", color=COLORS[0], ms=4, label="binned (diag. errors)")
    a2.plot(zz, mu_empty - mu_best, color=COLORS[2], ls="--", label=r"empty universe ($\Omega_k$ = 1)")
    a2.plot(zz, mu_eds - mu_best, color=COLORS[3], ls=":", label=r"matter only ($\Omega_m$ = 1)")
    a2.axhline(0, color=COLORS[0], lw=1)
    a2.set_ylim(-0.9, 0.6); a2.set_xlabel("redshift $z$"); a2.set_ylabel(r"$\Delta\mu$ vs ΛCDM")
    a2.legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "hubble_diagram.png")
    plt.close(fig)


def plot_om_ol(chain, chain_diag):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    rng_ = [[0.0, 0.8], [0.0, 1.4]]
    contour2d(ax, chain_diag[:, 0], chain_diag[:, 1], COLORS[1], ranges=rng_, bins=70)
    contour2d(ax, chain[:, 0], chain[:, 1], COLORS[0], ranges=rng_, bins=70)
    x = np.linspace(0, 1, 50)
    ax.plot(x, 1 - x, "k--", lw=1); ax.text(0.62, 0.30, "flat", rotation=-38, fontsize=9)
    ax.plot(x, x / 2, color="0.4", lw=1); ax.text(0.58, 0.22, "accelerating ↑ / decelerating ↓", rotation=24, fontsize=8, color="0.3")
    ax.plot([], [], color=COLORS[0], label="full stat+sys covariance")
    ax.plot([], [], color=COLORS[1], label="diagonal errors only")
    ax.set_xlim(*rng_[0]); ax.set_ylim(*rng_[1])
    ax.set_xlabel(r"$\Omega_m$"); ax.set_ylabel(r"$\Omega_\Lambda$")
    ax.set_title("ΛCDM with free curvature (68% / 95%)")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "omegam_omegalambda.png"); plt.close(fig)


def plot_w0wa(chain):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    contour2d(ax, chain[:, 1], chain[:, 2], COLORS[4], ranges=[[-2.0, 0.0], [-7.5, 3.5]], bins=60, smooth=1.6)
    ax.plot(-1, 0, "k*", ms=12, label="cosmological constant")
    ax.set_xlabel(r"$w_0$"); ax.set_ylabel(r"$w_a$"); ax.legend(loc="lower left")
    ax.set_title(r"CPL dark energy $w(a) = w_0 + w_a(1-a)$")
    fig.tight_layout(); fig.savefig(FIG / "w0_wa.png"); plt.close(fig)


def plot_q_of_z(flat, w0wa):
    z = np.linspace(0, 2, 120)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for chain, color, label, cos in (
        (flat, COLORS[0], "flat ΛCDM", lambda s: (s[0], 0.0, -1.0, 0.0)),
        (w0wa, COLORS[4], r"flat $w_0w_a$CDM", lambda s: (s[0], 0.0, s[1], s[2])),
    ):
        sub = chain[np.random.default_rng(0).choice(len(chain), 1500, replace=False)]
        qs = np.array([deceleration_q(z, *cos(s)) for s in sub])
        lo, med, hi = np.nanpercentile(qs, [15.865, 50, 84.135], axis=0)
        lo2, hi2 = np.nanpercentile(qs, [2.275, 97.725], axis=0)
        ax.fill_between(z, lo2, hi2, color=color, alpha=0.15)
        ax.fill_between(z, lo, hi, color=color, alpha=0.3)
        ax.plot(z, med, color=color, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.text(1.55, 0.05, "decelerating", fontsize=9); ax.text(1.55, -0.12, "accelerating", fontsize=9)
    ax.set_xlabel("redshift $z$"); ax.set_ylabel("deceleration parameter $q(z)$")
    ax.set_title("When did the expansion start to accelerate?")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "deceleration_parameter.png"); plt.close(fig)


def write_markdown_table(s):
    rows = ["| Model | Parameters (median ± 68%) | χ²/dof | ΔAIC | ΔBIC | ln B vs flat ΛCDM |",
            "|---|---|---|---|---|---|"]
    for name, m in s["models"].items():
        ps = ", ".join(f"{k} = {v['median']:.3f} +{v['plus']:.3f}/−{v['minus']:.3f}" for k, v in m["params"].items())
        rows.append(f"| {name} | {ps} | {m['chi2_min']:.1f}/{m['dof']} | {m['delta_aic']:+.1f} | {m['delta_bic']:+.1f} | "
                    f"{m['ln_bayes_factor_vs_flat_lcdm']:+.2f} ± {np.hypot(m['log_evidence_err'], s['models']['flat_lcdm']['log_evidence_err']):.2f} |")
    (RES / "summary.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short chains for a fast smoke test")
    main(ap.parse_args().quick)
