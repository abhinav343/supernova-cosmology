"""Plotting helpers, including a small corner-plot implementation with HPD contours."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
}
plt.rcParams.update(STYLE)
COLORS = ["#2b6cb0", "#c05621", "#2f855a", "#9b2c2c", "#6b46c1"]


def hpd_levels(hist: np.ndarray, fractions=(0.954, 0.683)) -> list[float]:
    """Density thresholds enclosing the given posterior mass (highest-density regions)."""
    flat = np.sort(hist.ravel())[::-1]
    cdf = np.cumsum(flat) / flat.sum()
    levels = [flat[np.searchsorted(cdf, f)] for f in fractions]
    return sorted(set(levels))


def contour2d(ax, x, y, color, bins=60, smooth=1.2, ranges=None, fill=True, label=None):
    hist, xe, ye = np.histogram2d(x, y, bins=bins, range=ranges)
    hist = gaussian_filter(hist, smooth)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    levels = hpd_levels(hist)
    if fill:
        ax.contourf(xc, yc, hist.T, levels=levels + [hist.max() * 1.01], colors=[color], alpha=0.25)
        ax.contourf(xc, yc, hist.T, levels=levels[-1:] + [hist.max() * 1.01], colors=[color], alpha=0.35)
    cs = ax.contour(xc, yc, hist.T, levels=levels, colors=[color], linewidths=1.3)
    if label:
        cs.collections[0].set_label(label) if hasattr(cs, "collections") else None
    return cs


def corner(samples: np.ndarray, labels: list[str], truths=None, color=COLORS[0], bins=50, fig=None):
    ndim = samples.shape[1]
    fig = fig or plt.figure(figsize=(2.4 * ndim + 0.6, 2.4 * ndim + 0.6))
    axes = fig.subplots(ndim, ndim, squeeze=False) if not fig.axes else np.array(fig.axes).reshape(ndim, ndim)
    ranges = [np.percentile(samples[:, i], [0.2, 99.8]) for i in range(ndim)]
    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                h, e = np.histogram(samples[:, i], bins=bins, range=ranges[i], density=True)
                ax.step(0.5 * (e[1:] + e[:-1]), gaussian_filter(h, 0.8), where="mid", color=color, lw=1.4)
                q = np.percentile(samples[:, i], [15.865, 50, 84.135])
                for v, ls in zip(q, ["--", "-", "--"]):
                    ax.axvline(v, color=color, ls=ls, lw=0.9, alpha=0.8)
                med, lo, hi = q[1], q[1] - q[0], q[2] - q[1]
                ax.set_title(f"{labels[i]} = ${med:.3f}^{{+{hi:.3f}}}_{{-{lo:.3f}}}$", fontsize=9)
                ax.set_yticks([])
                ax.set_xlim(ranges[i])
            else:
                contour2d(ax, samples[:, j], samples[:, i], color, ranges=[ranges[j], ranges[i]])
                ax.set_xlim(ranges[j]); ax.set_ylim(ranges[i])
            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j])
            if j > 0 and i != j:
                ax.set_yticklabels([])
            elif i != j:
                ax.set_ylabel(labels[i])
    fig.subplots_adjust(hspace=0.06, wspace=0.06)
    return fig
