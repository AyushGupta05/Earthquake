"""P259. Paired relative loss under a common uncertain outcome."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import isotonic_regression


def inputs(a, b, w, lo, hi):
    a, b, w = (np.asarray(x, float) for x in (a, b, w))
    if (a.ndim != 1 or not len(a) or b.shape != a.shape or w.shape != a.shape
            or not np.isfinite([a, b, w]).all() or np.any(w < 0.)
            or not np.isfinite([lo, hi]).all() or lo > hi or not (w > 0.).any()):
        raise ValueError("Use finite matched forecasts, nonnegative mass and a closed interval")
    active = w > 0.
    v = w[active]/w.max()
    v /= v.sum()
    if v.min() <= 0.:
        raise ArithmeticError("Mass underflow")
    return a[active], b[active], v


def pinball(residual, tau):
    if not 0. <= tau <= 1.:
        raise ValueError("Quantile outside the unit interval")
    return np.maximum(tau*residual, (tau-1.)*residual)


@dataclass(frozen=True)
class Projection:
    targets: np.ndarray  # original order with zero-weight rows dropped
    label: float
    excess: float
    clipping: float
    distance: float


def project(a, b, w, lo, hi):
    """Pool-adjacent-violators projection on the common weighted quantile mesh."""
    a, b, w = inputs(a, b, w, lo, hi)
    c = np.clip(b, lo, hi)
    i = np.argsort(a, kind="stable")
    j = np.argsort(c, kind="stable")
    # Mesh endpoints may differ at intermediate sums across permutations.
    # Keep the full span from both sides and force the last common endpoint.
    def ends(order):
        u = np.cumsum(w[order], dtype=np.longdouble)
        u[-1] = 1.
        if np.any(np.diff(u) <= 0.):
            raise ArithmeticError("Unresolved quantile atoms")
        return u
    p, q = ends(i), ends(j)
    grid = np.unique(np.r_[0., p, q])
    m = np.diff(grid).astype(float)
    rows = i[np.searchsorted(p, grid[1:])]
    x = a[rows]
    v = c[j[np.searchsorted(q, grid[1:])]]
    d = isotonic_regression(x-v, weights=m).x
    fit = x-d
    z = np.empty_like(a)
    z[rows] = fit
    if not np.isfinite(fit).all() or not np.allclose(z[rows], fit, atol=1.e-12, rtol=1.e-12):
        raise ArithmeticError("Unresolved atom split in the projection")
    y = v[d < 0.].max(initial=lo)
    clip = w@abs(b-c)
    dist = w@abs(a-z)
    return Projection(z, float(y), float(dist-clip), float(clip), float(dist))


def match(a, b, w, lo, hi):
    """Return rowwise excess and mass saved in each direction (half the MAE gap)."""
    a, b, w = inputs(a, b, w, lo, hi)
    c = np.clip(b, lo, hi)
    sep = w@(abs(a-c)-abs(b-c))
    x = np.clip(a, lo, hi)
    knots, order = np.unique(np.r_[x, c], return_inverse=True)
    # Each signed density is D-U. Excess demand can never be matched later.
    jump = np.bincount(order, weights=np.r_[w, -w])
    width = np.diff(knots)
    deficit = np.cumsum(np.cumsum(jump)[:-1]*width)
    down = w@np.maximum(c-x, 0.)
    paired = down-max(0., float(deficit.max(initial=0.)))
    return float(sep), float(max(paired, 0.))


def common(baselines, weights, lo, hi):
    """Best worst excess and a common constant action for unrestricted reports."""
    b = np.asarray(baselines, float)
    if b.ndim != 2 or not len(b) or not np.isfinite(b).all():
        raise ValueError("Expected one row per baseline")
    _, _, w = inputs(b[0], b[0], weights, lo, hi)
    b = b[:, np.asarray(weights) > 0.]
    c = np.clip(b, lo, hi)
    mean = np.einsum("ij,j->i", c, w)
    credit = np.einsum("ij,j->i", abs(b-c), w)
    left, right = (mean-credit).max(), (mean+credit).min()
    return float((left-right)*.5), float((left+right)*.5)
