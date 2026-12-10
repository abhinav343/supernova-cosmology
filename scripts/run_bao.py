"""Is dark energy constant? DESI DR2 BAO combined with Pantheon+ supernovae.

1. Flat LCDM, wCDM and w0waCDM fitted to DESI alone and to DESI + Pantheon+ (plus supernovae alone for wCDM)
2. Significance of evolving dark energy from the improvement in chi^2 over LCDM
3. Robustness: leave out one DESI redshift bin at a time; raise the minimum supernova redshift

Priors follow the DESI analysis: w0 in [-3, 1], wa in [-3, 2], w0 + wa < 0.

Usage:  python scripts/run_bao.py [--quick] [--workers 7]
Writes results/bao_summary.json and the figures/bao_*.png files.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snbayes import EnsembleSampler, SNLikelihood, integrated_autocorr_time, load_pantheon, split_rhat, summarize  # noqa: E402
from snbayes.bao import BAOLikelihood, JointPosterior, load_desi, predict_bao  # noqa: E402
from snbayes.models import FLAT_LCDM, FLAT_W0WA, FLAT_WCDM  # noqa: E402
from snbayes.plotting import COLORS, contour2d  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
MODELS = {
    "lcdm": replace(FLAT_LCDM, bounds=[(0.01, 0.99)]),
    "wcdm": replace(FLAT_WCDM, bounds=[(0.01, 0.99), (-3.0, 1.0)]),
    "w0wa": replace(FLAT_W0WA, bounds=[(0.01, 0.99), (-3.0, 1.0), (-3.0, 2.0)]),
}
STEPS = {"lcdm": 10_000, "wcdm": 14_000, "w0wa": 50_000}
STARTS = {"lcdm": [[0.3]], "wcdm": [[0.3, -1.0], [0.25, -0.8]], "w0wa": [[0.3, -0.9, -0.2], [0.35, -0.5, -1.5], [0.3, -1.0, 0.5]]}
SN_CUTS = (0.01, 0.023, 0.05, 0.1)
PUBLISHED = {   # DESI DR2, arXiv:2503.14738, Table V (and its Delta chi^2 table)
    "desi/lcdm": {"om": "0.2975 +/- 0.0086", "hrd": "101.54 +/- 0.73"},
    "desi/wcdm": {"om": "0.2969 +/- 0.0089", "w": "-0.916 +/- 0.078"},
    "desi+sn/wcdm": {"om": "0.2976 +/- 0.0087", "w": "-0.914 +/- 0.040"},
    "desi+sn/w0wa": {"om": "0.298 +0.025/-0.011", "w0": "-0.888 +0.055/-0.064", "wa": "-0.17 +/- 0.46", "delta_chi2": -4.9, "sigma": 1.7},
}


def build(name: str, use_bao: bool, use_sn: bool, drop_z=None, z_min=0.01) -> JointPosterior:
    model = MODELS[name]
    bao = None
    if use_bao:
        data = load_desi()
        bao = BAOLikelihood(data if drop_z is None else data.without_redshift(drop_z), model)
    return JointPosterior(model, bao, SNLikelihood(load_pantheon(z_min=z_min), model) if use_sn else None)


def best_fit(post: JointPosterior, name: str):
    """Minimum chi^2 (magnitude offset profiled) over several starting points."""
    best = None
    for start in STARTS[name]:
        x0 = np.array(start + ([100.0] if post.bao is not None else []))
        f = minimize(lambda t: float(post.chi2_profiled(t)[0]) if post.in_support(t)[0] else 1e30, x0, method="Nelder-Mead",
                     options={"maxiter": 8000, "maxfev": 8000, "xatol": 1e-6, "fatol": 1e-6})
        if best is None or f.fun < best.fun:
            best = f
    return best.x, float(best.fun)


def run(job: dict) -> dict:
    name, steps = job["model"], job["steps"]
    post = build(name, job["bao"], job["sn"], job.get("drop_z"), job.get("z_min", 0.01))
    x, chi2 = best_fit(post, name)
    names = MODELS[name].params + (["hrd"] if job["bao"] else [])
    out = {"key": job["key"], "model": name, "best_fit": dict(zip(names, map(float, x))), "chi2": chi2}
    if not steps:
        return out
    rng = np.random.default_rng(5)
    scale = np.array([0.005, 0.02, 0.05][: MODELS[name].ndim] + ([0.3] if job["bao"] else []))
    p0 = x + scale * rng.standard_normal((32, len(x)))
    p0[~post.in_support(p0)] = x + 1e-4 * rng.standard_normal((int((~post.in_support(p0)).sum()), len(x)))
    res = EnsembleSampler(post.log_posterior, len(x), n_walkers=32, seed=17).run(p0, steps)
    burn = steps // 5
    tau, rhat = integrated_autocorr_time(res.chain[burn:]), split_rhat(res.chain[burn:])
    flat = res.flat(burn=burn, thin=max(1, int(tau.min() / 2)))
    out.update(params=summarize(flat, names), tau_max=float(tau.max()), rhat_max=float(rhat.max()),
               n_effective=int((steps - burn) * 32 / tau.max()), steps=steps, samples=flat)
    return out


def significance(delta_chi2: float, extra_params: int) -> float:
    """Two-sided Gaussian equivalent of a chi^2 improvement with ``extra_params`` degrees of freedom (Wilks)."""
    return float(stats.norm.isf(stats.chi2.sf(max(-delta_chi2, 0.0), extra_params) / 2))


def main(quick: bool, workers: int):
    t0 = time.time()
    desi = load_desi()
    bins = [float(z) for z in np.unique(desi.z)]
    n = (lambda m: 1500) if quick else STEPS.get
    jobs = [{"key": f"desi/{m}", "model": m, "bao": True, "sn": False, "steps": n(m)} for m in MODELS]
    jobs += [{"key": f"desi+sn/{m}", "model": m, "bao": True, "sn": True, "steps": n(m)} for m in MODELS]
    jobs += [{"key": "sn/wcdm", "model": "wcdm", "bao": False, "sn": True, "steps": n("wcdm")}]
    variants = [(f"drop z={z:g}", {"drop_z": z}) for z in bins] + [(f"SN z>{c:g}", {"z_min": c}) for c in SN_CUTS[1:]]
    for label, options in variants:
        for m in MODELS:   # sample wCDM for the error on w; best fits are enough for the w0wa significance
            jobs.append({"key": f"{label}/{m}", "model": m, "bao": True, "sn": True, "steps": n(m) if m == "wcdm" else 0, **options})
    jobs.sort(key=lambda j: -j["steps"])
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(run, jobs):
            out[r["key"]] = r
            if "params" in r:
                print(f"  {r['key']:22s} chi2={r['chi2']:8.2f} Rhat={r['rhat_max']:.4f} Neff={r['n_effective']:6d} "
                      + "  ".join(f"{k}={v['median']:.4f}+{v['plus']:.4f}-{v['minus']:.4f}" for k, v in r["params"].items())
                      + f"  ({time.time() - t0:.0f}s)", flush=True)

    def evolving(prefix):
        d1 = out[f"{prefix}/wcdm"]["chi2"] - out[f"{prefix}/lcdm"]["chi2"]
        d2 = out[f"{prefix}/w0wa"]["chi2"] - out[f"{prefix}/lcdm"]["chi2"]
        return {"delta_chi2_wcdm": d1, "sigma_wcdm": significance(d1, 1), "delta_chi2_w0wa": d2, "sigma_w0wa": significance(d2, 2)}

    tests = {"DESI only": evolving("desi"), "baseline": evolving("desi+sn")} | {label: evolving(label) for label, _ in variants}
    w = {"baseline": out["desi+sn/wcdm"]["params"]["w"]} | {label: out[f"{label}/wcdm"]["params"]["w"] for label, _ in variants}
    n_sn = {f"SN z>{c:g}": len(load_pantheon(z_min=c)) for c in SN_CUTS}
    summary = {"fits": {k: {a: b for a, b in r.items() if a not in ("samples", "key")} for k, r in out.items()},
               "dark_energy_tests": tests, "w_by_variant": w, "n_supernovae_by_cut": n_sn, "published_desi_dr2": PUBLISHED,
               "runtime_s": time.time() - t0}
    if not quick:
        (RES / "bao_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(RES / "bao_chains.npz", **{k.replace("/", "__"): out[k]["samples"].astype(np.float32)
                                                       for k in ("sn/wcdm", "desi/wcdm", "desi+sn/wcdm", "desi/w0wa", "desi+sn/w0wa")})
        plot_distances(desi, out)
        plot_contours(out)
        plot_robustness(w, tests, n_sn)
    for k, v in tests.items():
        print(f"  {k:12s} wCDM dchi2={v['delta_chi2_wcdm']:6.2f} ({v['sigma_wcdm']:.1f} sigma)   "
              f"w0wa dchi2={v['delta_chi2_w0wa']:6.2f} ({v['sigma_w0wa']:.1f} sigma)")
    print(f"done in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- figures
def plot_distances(desi, out):
    ref = out["desi+sn/lcdm"]["best_fit"]
    base = predict_bao(desi, ref["om"], 0.0, -1.0, 0.0, ref["hrd"])[0]
    zz = np.linspace(0.1, 2.5, 300)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kinds, title in zip(axes, (("DM_over_rs", "DV_over_rs"), ("DH_over_rs",)),
                                ("across the sky ($D_M$; open: $D_V$)", "along the line of sight ($D_H$)")):
        for kind in kinds:
            s = desi.kind == kind
            ax.errorbar(desi.z[s], desi.value[s] / base[s], np.sqrt(np.diag(desi.cov))[s] / base[s], fmt="o", color="k", ms=5,
                        capsize=2, mfc="white" if kind == "DV_over_rs" else "k", label="DESI DR2" if kind != "DV_over_rs" else None)
        grid = type(desi)(zz, np.zeros(300), np.full(300, kinds[0]), np.eye(300))
        model0 = predict_bao(grid, ref["om"], 0.0, -1.0, 0.0, ref["hrd"])[0]
        b = out["desi+sn/w0wa"]["best_fit"]
        ax.plot(zz, predict_bao(grid, b["om"], 0.0, b["w0"], b["wa"], b["hrd"])[0] / model0, color=COLORS[4],
                label=fr"best $w_0w_a$CDM ($w_0$ = {b['w0']:.2f}, $w_a$ = {b['wa']:.2f})")
        ax.axhline(1, color=COLORS[0], label=fr"best ΛCDM ($\Omega_m$ = {ref['om']:.3f})")
        ax.set_xlabel("redshift $z$"); ax.set_title(title)
    axes[0].set_ylabel("distance relative to best ΛCDM"); axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("DESI distances with both models fitted to DESI + Pantheon+")
    fig.tight_layout(); fig.savefig(FIG / "bao_distances.png"); plt.close(fig)


def plot_contours(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    r1 = [[0.0, 0.55], [-1.6, -0.5]]
    for key, color, label in (("sn/wcdm", COLORS[1], "Pantheon+"), ("desi/wcdm", COLORS[2], "DESI DR2"), ("desi+sn/wcdm", COLORS[0], "combined")):
        s = out[key]["samples"]
        contour2d(a1, s[:, 0], s[:, 1], color, ranges=r1, bins=80)
        a1.plot([], [], color=color, label=label)
    a1.axhline(-1, color="k", ls="--", lw=1)
    a1.set_xlim(*r1[0]); a1.set_ylim(*r1[1]); a1.set_xlabel(r"$\Omega_m$"); a1.set_ylabel("$w$")
    a1.set_title("Constant equation of state (68% / 95%)"); a1.legend(loc="lower left")
    r2 = [[-1.4, 0.4], [-3.0, 2.0]]
    for key, color, label in (("desi/w0wa", COLORS[2], "DESI DR2"), ("desi+sn/w0wa", COLORS[0], "combined")):
        s = out[key]["samples"]
        contour2d(a2, s[:, 1], s[:, 2], color, ranges=r2, bins=70, smooth=1.5)
        a2.plot([], [], color=color, label=label)
    a2.plot(-1, 0, "k*", ms=13, label="cosmological constant")
    a2.set_xlim(*r2[0]); a2.set_ylim(*r2[1]); a2.set_xlabel("$w_0$"); a2.set_ylabel("$w_a$")
    a2.set_title("Evolving dark energy (68% / 95%)"); a2.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "bao_dark_energy.png"); plt.close(fig)


def plot_robustness(w, tests, n_sn):
    labels = list(w)
    y = np.arange(len(labels))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    b = w["baseline"]
    a1.axvspan(b["median"] - b["minus"], b["median"] + b["plus"], color=COLORS[0], alpha=0.15)
    for yi, k in zip(y, labels):
        v = w[k]
        a1.errorbar(v["median"], yi, xerr=[[v["minus"]], [v["plus"]]], fmt="o", color=COLORS[0] if k == "baseline" else "k", capsize=3)
        a2.barh(yi, tests[k]["sigma_w0wa"], height=0.55, color=COLORS[4], alpha=1 if k == "baseline" else 0.55)
    a1.axvline(-1, color="k", ls="--", lw=1)
    a1.set_yticks(y, [f"{k}  ({n_sn[k]} SNe)" if k in n_sn else k for k in labels])
    a1.set_xlabel("$w$ (constant)"); a1.set_title("DESI + Pantheon+: changing one ingredient at a time")
    a2.axvline(3, color="0.4", ls=":", lw=1); a2.text(2.95, y[0] + 0.3, "3σ", ha="right", fontsize=9)
    a2.set_xlim(0, 3.2); a2.set_xlabel("preference for evolving dark energy [σ]"); a2.set_title(r"$w_0w_a$CDM vs ΛCDM")
    fig.tight_layout(); fig.savefig(FIG / "bao_robustness.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short chains, no files written")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    main(a.quick, a.workers)
