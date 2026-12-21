"""P113. Paired absolute gains on a ray, using fixed or sequential evidence."""
from math import log

import numpy as np
from scipy.special import logsumexp


BETS = (.03125, .0625, .125, .25, .5, .75, .95, .99)


def vector(a):
    v = np.asarray(a, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("Need a finite vector")
    return v


def direction(r, v, cutoff, cap, locks=()):
    """Upward distance to the proposal, capped by the high-label threshold.

    Acceptance at the high threshold can change when it is reached exactly.
    Supply every threshold requiring unchanged decisions in locks.
    """
    r, v = map(vector, (r, v))
    if r.shape != v.shape or not np.isfinite([cutoff, cap, *locks]).all() or cap <= 0.:
        raise ValueError("Invalid movement settings")
    u = np.minimum(np.minimum(v, cutoff), r+cap)
    for t in locks:
        u = np.where(r < t, np.minimum(u, np.nextafter(float(t), -np.inf)), u)
    return np.clip(u-r, 0., cap)


def act(r, d, s, cutoff, locks=()):
    r, d = map(vector, (r, d))
    if (r.shape != d.shape or (d < 0.).any() or not 0. <= s <= 1.
            or not np.isfinite([cutoff, *locks]).all()):
        raise ValueError("Invalid ray")
    y = np.minimum(r+s*d, cutoff)
    for t in locks:
        y = np.where(r < t, np.minimum(y, np.nextafter(float(t), -np.inf)), y)
    return np.maximum(r, y)


def slope(d, gap, s):
    """Gain per unit of s. Gap is y-r and zero denotes the right limit."""
    d, gap = map(vector, (d, gap))
    if d.shape != gap.shape or (d < 0.).any() or not 0. <= s <= 1.:
        raise ValueError("Invalid gain inputs")
    if not s:
        return np.where(gap > 0., d, -d)
    return 2.*np.minimum(d, np.maximum(gap, 0.)/s)-d


def largest(test, grid=1024):
    """Test must be decreasing in the step. Never deploy the zero-limit test."""
    if type(grid) is not int or grid < 1 or grid > 2**32:
        raise ValueError("Invalid grid")
    if test(1.):
        return 1.
    lo, hi = 0, grid
    while hi-lo > 1:
        j = (lo+hi)//2
        if test(j/grid):
            lo = j
        else:
            hi = j
    return lo/grid


def transfer(d, gap, cutoff, grid=1024):
    """Use the observed portion only. cutoff is in total gain units."""
    d, gap = map(vector, (d, gap))
    if (d.shape != gap.shape or (d < 0.).any() or not np.isfinite(cutoff) or cutoff < 0.):
        raise ValueError("Invalid observed records or gain threshold")
    total = float(d.sum())
    guard = cutoff+1.e-10*total
    pos = (gap > 0.) & (d > 0.)
    x, m = gap[pos], d[pos]
    if 2.*float(m.sum())-total <= guard:
        return 0.

    def accepts(s):
        return 2.*float(np.minimum(m, x/s).sum())-total > guard

    return largest(accepts, grid)


def log_capital(gains):
    """Log mixture of fixed nonnegative bets. Each observation is one unit."""
    gains = vector(gains)
    if (np.abs(gains) > 1.+1.e-12).any():
        raise ValueError("Observations must be bounded by one")
    logs = [np.log1p(b*np.clip(gains, -1., 1.)).sum() for b in BETS]
    return float(logsumexp(logs)-log(len(BETS)))


def sequential(d, gap, group, cap, prob, grid=1024):
    """Use equal weight per sequence. Requires an independent sequence sample."""
    d, gap = map(vector, (d, gap))
    group = np.asarray(group)
    if (not np.isfinite(cap) or cap <= 0. or not 0. < prob < 1. or (d > cap).any()
            or d.shape != gap.shape or group.shape != d.shape or (d < 0.).any()
            or group.dtype.kind not in "iu"):
        raise ValueError("Invalid sequence data")
    _, g, n = np.unique(group, return_inverse=True, return_counts=True)
    limit = -log(prob)+1.e-10*len(n)

    def accepts(s):
        z = np.bincount(g, weights=slope(d, gap, s))/n/cap
        return log_capital(z) > limit

    return largest(accepts, grid) if accepts(0.) else 0.


def high_count(prob):
    """Fair split. Observing this many movable high groups suffices for strictness."""
    if not 0. < prob < 1.:
        raise ValueError("Invalid probability")
    k = 1
    while 2.**(-k) > prob:
        k += 1
    return k
