"""One-sided postprocessing for an ordered target with rare high values.

Tail dominance holds deterministically. Any conditional all-record guarantee
relies on an upper bound for the true CDF over the interval being traversed.
A set of model predictions by itself is not such a guarantee.
"""
from dataclasses import dataclass

import numpy as np


class UniformBins:
    """Finite support, uniform probability density in each equal-width bin."""

    def __init__(self, masses, lower=-.55, width=.1):
        p = np.asarray(masses, dtype=np.float64)
        if p.ndim != 2 or not p.shape[1] or width <= 0 or not np.isfinite([lower, width]).all():
            raise ValueError("Need a batch of valid histograms")
        if not np.isfinite(p).all() or (p < 0).any() or (p.sum(axis=1) <= 0).any():
            raise ValueError("Invalid masses")
        self.p = p / p.sum(1, keepdims=True)
        self.lower, self.width = float(lower), float(width)
        self.n, self.k = p.shape
        self.rows = np.arange(self.n)
        self.cdf = np.zeros((self.n, self.k+1))
        np.cumsum(self.p, axis=1, out=self.cdf[:, 1:])
        self.cdf[:, -1] = 1.
        self.area = np.zeros_like(self.cdf)
        np.cumsum((self.cdf[:, :-1]+self.cdf[:, 1:])*(.5*width), axis=1, out=self.area[:, 1:])

    def vector(self, x):
        out = np.broadcast_to(np.asarray(x, dtype=float), (self.n,))
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite input")
        return out

    def quantile(self, q):
        q = self.vector(q)
        if ((q < 0) | (q > 1)).any():
            raise ValueError("Probability must lie in [0,1]")
        k = (self.cdf[:, 1:] < q[:, None]).sum(1).clip(0, self.k-1)
        frac = (q-self.cdf[self.rows, k])/np.maximum(self.p[self.rows, k], 1.e-30)
        return self.lower+self.width*(k+frac.clip(0, 1))

    def _position(self, x):
        u = ((x-self.lower) / self.width).clip(0, self.k)
        i = u.astype(np.int64).clip(0, self.k-1)
        return i, u-i

    def prob(self, x):
        i, f = self._position(self.vector(x))
        return self.cdf[self.rows, i]+self.p[self.rows, i]*f

    def integral(self, x):
        """Integral of F from -infinity to x, including the right exterior."""
        x = self.vector(x)
        i, f = self._position(x)
        area = self.area[self.rows, i]
        area += (self.width*f)*(self.cdf[self.rows, i]+.5*f*self.p[self.rows, i])
        return area + np.maximum(x-(self.lower+self.width*self.k), 0)


@dataclass
class Projection:
    point: np.ndarray
    minimum: np.ndarray
    bound: np.ndarray
    minimum_bound: np.ndarray


def project(cdf, reference, threshold, fraction, epsilon=.03, iterations=23):
    """Maximize the upward move subject to retaining 1-fraction of robust gain.

    For a diagnostic or fallback, use fraction=0 to return the cost minimum.
    All inputs are current-deadline predictions, a declared threshold,
    model uncertainty assumptions, or training-only statistics.
    """
    r, t, s, e = map(cdf.vector, (reference, threshold, fraction, epsilon))
    if (s.min() < 0 or s.max() > 1 or e.min() < 0 or e.max() >= .5 or iterations < 1):
        raise ValueError("Invalid uncertainty or budget")
    top = np.maximum(t, r)
    c = cdf.quantile(.5-e).clip(r, top)
    cutoff = cdf.quantile(1-e)

    def integral_upper(a):
        u = np.minimum(a, cutoff)
        return cdf.integral(u) + e*u + (a-u)

    base = integral_upper(r)

    def cost(a):
        return 2*(integral_upper(a)-base) - (a-r)

    minimum_bound = np.minimum(cost(c), 0)
    target = (1-s) * minimum_bound
    lo, hi = c.copy(), top.copy()
    # Keep r unchanged on a flat objective without evidence of an improvement.
    active = (s > 0) & (minimum_bound < -1e-13) & (top > c)
    if active.any():
        affordable = cost(top) <= target
        lo = np.where(active & affordable, top, lo)
        hi = np.where(active, hi, lo)
        for _ in range(iterations):
            mid = .5*(lo+hi)
            step = cost(mid) <= target
            lo, hi = np.where(step, mid, lo), np.where(step, hi, mid)
    return Projection(lo, c, cost(lo), minimum_bound)


def prior_from_train(mag, fold, threshold):
    """Smoothed prevalence in the complement of each original sequence fold."""
    y, f = np.asarray(mag), np.asarray(fold)
    if len(np.unique(f)) < 2 or y.shape != f.shape:
        raise ValueError("Need at least two folds")
    out = np.empty(len(y))
    for j in np.unique(f):
        train = f != j
        out[~train] = ((y[train] >= threshold).sum()+.5)/(train.sum()+1.)
    return out


def preserve_alert(r, a, cut=3.95):
    """Keep the reference whenever the model would change alert status."""
    return np.where((r >= cut) == (a >= cut), a, r)


def pooled_projection(base, members, threshold, prior, epsilon=.03):
    """Five-head pool or another specified set of posterior experts.

    Shapes are (n,bins). No observations or true distances are passed here.
    """
    center = UniformBins(np.mean(members, axis=0, dtype=np.float64))
    prob = 1 - center.prob(threshold - .05)
    prob = np.clip(prob, 0, 1)
    s = prob/(prob+prior)
    return project(center, base, threshold, s, epsilon), prob
