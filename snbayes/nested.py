"""A compact nested sampler (Skilling 2006) for Bayesian evidence.

Live points are drawn from the prior (a unit hypercube mapped to parameter space). At each
iteration the worst live point is replaced by a new point with higher likelihood, found by a
short constrained random walk that starts from a randomly chosen surviving live point. The
walk's step size adapts so that roughly half of the proposals are accepted, and steps are scaled
by the spread of the live points so the walk tracks the shrinking constrained region.

The evidence is accumulated as Z = sum_i L_i * w_i with prior-volume shrinkage X_i = exp(-i/N),
and its statistical uncertainty is sqrt(H / N), where H is the information (KL divergence).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import logsumexp


@dataclass
class NestedResult:
    log_z: float
    log_z_err: float
    information: float
    n_iter: int
    n_calls: int
    samples: np.ndarray      # posterior-weighted samples (resampled to equal weight)


def nested_sampling(log_like: Callable[[np.ndarray], np.ndarray],
                    prior_transform: Callable[[np.ndarray], np.ndarray],
                    in_support: Callable[[np.ndarray], np.ndarray],
                    ndim: int, n_live: int = 400, walk_steps: int = 25,
                    dlogz: float = 0.01, seed: int | None = None, max_iter: int = 200_000) -> NestedResult:
    rng = np.random.default_rng(seed)

    # Initial live points, drawn uniformly from the (possibly constrained) prior.
    u_live = np.empty((0, ndim))
    while len(u_live) < n_live:
        u = rng.random((4 * n_live, ndim))
        u_live = np.vstack([u_live, u[in_support(prior_transform(u))]])
    u_live = u_live[:n_live]
    l_live = log_like(prior_transform(u_live))
    n_calls = n_live

    dead_u, dead_l, dead_logw = [], [], []
    log_z, h_info = -np.inf, 0.0
    log_x_prev, scale = 0.0, 0.1

    for it in range(1, max_iter + 1):
        worst = int(np.argmin(l_live))
        l_min = l_live[worst]
        log_x = -it / n_live
        log_w = np.log(np.exp(log_x_prev) - np.exp(log_x)) + l_min
        log_z_new = np.logaddexp(log_z, log_w)
        if np.isfinite(l_min):  # points outside the physical region (L = 0) carry no information
            if np.isfinite(log_z):
                h_info = (np.exp(log_w - log_z_new) * l_min
                          + np.exp(log_z - log_z_new) * (h_info + log_z) - log_z_new)
            else:
                h_info = l_min - log_z_new
        log_z = log_z_new
        dead_u.append(u_live[worst].copy()); dead_l.append(l_min); dead_logw.append(log_w)
        log_x_prev = log_x

        # Stop when the remaining live points could change log Z by less than dlogz.
        if it > n_live and np.log1p(np.exp(np.max(l_live) + log_x - log_z)) < dlogz:
            break

        # Replace the worst point with a constrained random walk from another live point.
        start = rng.integers(n_live - 1)
        start = start + (start >= worst)
        u = u_live[start].copy()
        lu = l_live[start]
        spread = u_live.std(axis=0) + 1e-12
        n_acc = 0
        for _ in range(walk_steps):
            prop = u + scale * spread * rng.standard_normal(ndim)
            if np.all((prop > 0) & (prop < 1)) and in_support(prior_transform(prop[None]))[0]:
                lp = log_like(prior_transform(prop[None]))[0]
                n_calls += 1
                if lp > l_min:
                    u, lu = prop, lp
                    n_acc += 1
        # Adapt the step scale towards ~50% acceptance.
        acc = n_acc / walk_steps
        scale *= np.exp(acc - 0.5)
        u_live[worst], l_live[worst] = u, lu

    # Add the contribution of the final live points.
    log_w_live = log_x_prev - np.log(n_live) + l_live
    log_z_final = logsumexp(np.concatenate([[log_z], log_w_live]))
    all_u = np.vstack([np.array(dead_u), u_live])
    all_logw = np.concatenate([dead_logw, log_w_live])
    weights = np.exp(all_logw - logsumexp(all_logw))
    idx = rng.choice(len(all_u), size=min(4000, len(all_u)), p=weights)
    return NestedResult(
        log_z=float(log_z_final),
        log_z_err=float(np.sqrt(max(h_info, 0.0) / n_live)),
        information=float(h_info),
        n_iter=it,
        n_calls=n_calls,
        samples=prior_transform(all_u[idx]),
    )
