"""P240. Worst excess expected shortfall over all population mixes and tail masses."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


def _band(lo, hi):
    if not 0. < lo <= hi <= 1.:
        raise ValueError("Expected 0 < lower tail mass <= upper tail mass <= 1")


@dataclass(frozen=True)
class Tail:
    """Descending loss knots with cumulative mass and cumulative loss."""
    x: np.ndarray
    p: np.ndarray
    area: np.ndarray

    @classmethod
    def fit(cls, losses, weights):
        y, w = np.asarray(losses, float), np.asarray(weights, float)
        if (y.ndim != 1 or y.shape != w.shape or not len(y)
                or not np.isfinite([y, w]).all() or np.any(y < 0.) or np.any(w < 0.)):
            raise ValueError("Expected aligned nonnegative losses and weights")
        idx = np.flatnonzero(w > 0.)
        if not len(idx):
            raise ValueError("All population weights vanish")
        idx = idx[np.argsort(-y[idx], kind="stable")]
        z = y[idx]
        v = w[idx]/w[idx].max()
        p = np.r_[0., np.cumsum(v)]
        area = np.r_[0., np.cumsum(v*z)]
        if not np.isfinite(area).all():
            raise ArithmeticError("Unrepresentable loss integral")
        return cls(z, p/p[-1], area/p[-1])

    def mean(self, p):
        return np.interp(p, self.p, self.area)/p

    def quantile(self, p):
        return self.x[np.searchsorted(self.p[1:], p)]

    def at(self, t, p):
        """Objective and right derivative at a candidate threshold."""
        j = np.searchsorted(-self.x, -t, side="left")
        d = 1.-self.p[j]/p
        return self.area[j]/p+d*t, d

    def knot_range(self, lo, hi):
        # Strictly inside the interval. Repeated values are harmless.
        a, b = np.searchsorted(-self.x, [-hi, -lo])
        return self.x[a:b]


@dataclass(frozen=True)
class Peak:
    value: float
    fraction: float
    first: int
    second: int
    share: float  # weight of first

    def weights(self, count):
        x = np.zeros(count)
        x[self.first] += self.share
        x[self.second] += 1.-self.share
        return x


def _single(a, b, lo, hi, i):
    q = np.unique(np.r_[lo, hi, a.p[(a.p > lo) & (a.p < hi)], b.p[(b.p > lo) & (b.p < hi)]])
    delta = a.mean(q)-b.mean(q)
    k = int(delta.argmax())
    return Peak(float(delta[k]), float(q[k]), i, i, 1.)


def _grid(f, g, x, y):
    lo, hi = min(x, y), max(x, y)
    return np.unique(np.r_[lo, hi, f.knot_range(lo, hi), g.knot_range(lo, hi)])


def _pair(a, b, p, i, j):
    """Minimize over a common candidate threshold for each reference knot."""
    x, y = a[i].quantile(p), a[j].quantile(p)
    if y < x:
        x, y, i, j = y, x, j, i
    if x == y:
        # One candidate threshold solves every mixture. Subtracting the
        # concave reference shortfall then gives a convex gap in the mixture.
        return max((_single(a[h], b[h], p, p, h) for h in (i, j)), key=lambda r: r.value)
    t = _grid(a[i], a[j], x, y)
    v = _grid(b[i], b[j], b[i].quantile(p), b[j].quantile(p))
    f, df = a[i].at(t, p)
    g, dg = a[j].at(t, p)
    left = b[i].at(v, p)[0]
    right = b[j].at(v, p)[0]
    gap = np.maximum.accumulate(f-g)
    target = left-right
    r = np.searchsorted(gap, target)
    k = np.clip(r-1, 0, len(t)-2)
    width = gap[k+1]-gap[k]
    frac = np.divide(target-gap[k], width, out=np.zeros_like(target), where=width > 0.)
    frac = np.where(r == len(t), 1., frac.clip(0., 1.))
    cost = np.maximum((1.-frac)*f[k]+frac*f[k+1]-left,
                      (1.-frac)*g[k]+frac*g[k+1]-right)
    h = int(cost.argmax())
    if r[h] == 0:
        w = 1.
    elif r[h] == len(t):
        w = 0.
    else:
        # At an interior crossing, choose a mixture giving zero slope on
        # the adjacent affine piece. At knots a one-sided slope suffices.
        pos = max(float(df[k[h]]), 0.)
        neg = max(float(-dg[k[h]]), 0.)
        w = neg/(pos+neg) if pos+neg else .5
    return Peak(float(cost[h]), float(p), i, j, w)


def _witness_value(a, b, peak):
    """Evaluate the original tail integral at the returned population mix."""
    p = peak.fraction
    weights = peak.weights(len(a))
    def value(tails):
        if np.count_nonzero(weights) == 1:
            return tails[int(weights.argmax())].mean(p)
        losses, mass = [], []
        for tail, w in zip(tails, weights, strict=True):
            if w:
                losses.append(tail.x)
                mass.append(w*np.diff(tail.p))
        return Tail.fit(np.concatenate(losses), np.concatenate(mass)).mean(p)
    return float(value(a)-value(b))


def worst(candidate, reference, lo=.01, hi=.05, *, mixed=True, verify=True):
    """A list of Tail objects per side. Uses the same population weights on both."""
    _band(lo, hi)
    if not len(candidate) or len(candidate) != len(reference):
        raise ValueError("Need the same nonempty set of populations on both sides")
    peaks = [_single(a, b, lo, hi, j)
             for j, (a, b) in enumerate(zip(candidate, reference, strict=True))]
    if mixed:
        for i, j in combinations(range(len(candidate)), 2):
            for p in ((lo,) if lo == hi else (lo, hi)):
                peaks.append(_pair(candidate, reference, p, i, j))
    best = max(peaks, key=lambda z: z.value)
    if verify:
        check = _witness_value(candidate, reference, best)
        bound = max(1., max(t.x[0] for t in (*candidate, *reference)))
        if not np.isfinite(check) or abs(check-best.value) > 1.e-8*bound:
            raise ArithmeticError(f"Shortfall witness mismatch {check} vs {best.value}")
    return best
