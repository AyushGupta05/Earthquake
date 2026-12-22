"""Minimum worst weighted absolute-loss regret for two uniform-bin laws.

Each row has its own pair of probability models. Each column is a different
high-label price. Work on histogram edges before solving one quadratic.
"""
from dataclasses import dataclass
from math import ceil, log2

import numpy as np

from experiments.frontier import wmed


def _inputs(a, b, t, k):
    k = np.asarray(k, float)
    if ((a.n, a.k, a.lower, a.width) != (b.n, b.k, b.lower, b.width)
            or not a.n or np.ndim(t) or not np.isfinite(t) or k.ndim != 1
            or not len(k) or not np.isfinite(k).all() or np.any(k <= 0.)
            or np.any(np.diff(k) < 0.)):
        raise ValueError("Need matching grids, a finite cutoff and positive ordered prices")
    return k


def area(f, x):
    """Matrix version of UniformBins.integral on one set of inputs."""
    u = ((x-f.lower)/f.width).clip(0., f.k)
    i = u.astype(int).clip(0, f.k-1)
    idx = f.rows[:, None], i
    v = u-i
    return (f.area[idx]+f.width*v*(f.cdf[idx]+.5*v*f.p[idx])
            + np.maximum(x-(f.lower+f.width*f.k), 0.))


@dataclass
class Costs:
    f: object
    q: np.ndarray
    t: float
    inc: np.ndarray
    cut: np.ndarray
    at_cut: np.ndarray
    norm: np.ndarray
    optimal: np.ndarray

    def relative(self, x):
        """Integrated price-weighted loss minus the same loss at the cutoff."""
        d = x-self.t
        u = 2.*(area(self.f, x)-self.at_cut)-d
        h = np.where(d < 0., -(1.-self.cut)*d, u-self.cut*d)
        return u+self.inc*h

    def excess(self, x, normalized=False):
        e = self.relative(x)-self.optimal
        return e/self.norm if normalized else e

    @classmethod
    def fit(cls, f, t, k):
        q = wmed(f, t, k)
        cut = f.prob(t).clip(0., 1.)[:, None]
        inc = k[None, :]-1.
        obj = cls(f, q, t, inc, cut, f.integral(t)[:, None], 1.+inc*(1.-cut),
                  np.empty_like(q))
        obj.optimal = obj.relative(q)
        return obj


@dataclass
class Pair:
    a: Costs
    b: Costs

    @classmethod
    def fit(cls, a, b, t, k):
        k = _inputs(a, b, t, k)
        return cls(Costs.fit(a, t, k), Costs.fit(b, t, k))

    def worst(self, x, normalized=False):
        return np.maximum(self.a.excess(x, normalized), self.b.excess(x, normalized))

    def balance(self, normalized=False):
        a, b = self.a, self.b
        lo = np.minimum(a.q, b.q)
        hi = np.maximum(a.q, b.q)
        first = a.q <= b.q
        f = a.f

        def value(x):
            d = a.excess(x, normalized)-b.excess(x, normalized)
            return np.where(first, d, -d)

        # The difference increases between the two optima. First remove
        # the possible kink at the class boundary, then search bin edges.
        split = np.clip(a.t, lo, hi)
        left = value(split) >= 0.
        hi = np.where(left, split, hi)
        lo = np.where(left, lo, split)
        i = np.floor((lo-f.lower)/f.width).astype(int).clip(0, f.k-1)
        j = np.ceil((hi-f.lower)/f.width).astype(int).clip(1, f.k)
        for _ in range(ceil(log2(f.k))):
            active = j > i+1
            if not active.any():
                break
            m = (i+j)//2
            x = np.clip(f.lower+f.width*m, lo, hi)
            left = value(x) >= 0.
            hi = np.where(active & left, x, hi)
            lo = np.where(active & ~left, x, lo)
            i = np.where(active & ~left, m, i)
            j = np.where(active & left, m, j)
        # Solve v0 + slope*u + c*u^2 = 0, u in [0,1]. Rationalize
        # the increasing root so small quadratic terms are harmless.
        v0 = np.minimum(value(lo), 0.)
        vm = value(.5*(lo+hi))
        v1 = np.maximum(value(hi), 0.)
        c = 2.*(v1+v0-2.*vm)
        slope = np.maximum(v1-v0-c, 0.)
        den = slope+np.sqrt(np.maximum(slope*slope-4.*c*v0, 0.))
        u = np.divide(-2.*v0, den, out=np.full_like(v0, .5), where=den > 0.)
        u = np.where(v1 == 0., 1., np.where(v0 == 0., 0., u)).clip(0., 1.)
        x = lo+(hi-lo)*u
        # For a flat interval of minimizing reports, ties need to be
        # resolved consistently. Prefix maxima only repair ordering.
        y = np.maximum.accumulate(x, axis=1)
        if (np.any(y > np.maximum(a.q, b.q)+1.e-10) or
                np.any(abs(value(y)) > 1.e-8) or not np.isfinite(y).all()):
            raise ArithmeticError("Unbalanced regrets or a report outside both endpoints")
        return y
