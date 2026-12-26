"""P249. Tail contrasts based on paired outcomes, with fixed-family margins."""
from dataclasses import dataclass
import math

import numpy as np


def _sample(candidate, baseline, weight, p):
    x, y = (np.asarray(z, dtype=float) for z in (candidate, baseline))
    w = np.ones(len(x)) if weight is None and x.ndim == 1 else np.asarray(weight, float)
    if (x.ndim != 1 or not len(x) or x.shape != y.shape or x.shape != w.shape
            or not np.isfinite([x, y, w]).all() or np.any(x < 0.) or np.any(y < 0.)
            or np.any(w < 0.) or w.max() <= 0. or not 0. < p <= 1.):
        raise ValueError("Require nonnegative paired losses, positive total mass and valid p")
    active = w > 0.
    w = w[active]/w.max()
    return x[active], y[active], w/np.sum(w)


def _threshold(x, w, p):
    order = np.argsort(-x, kind="stable")
    k = np.searchsorted(np.cumsum(w[order]), p)
    return float(x[order[min(k, len(x)-1)]])


def contrast(candidate, baseline, p, weight=None):
    """Mean of the largest p fraction, candidate minus baseline. Fractional ties.

    Cancel common terms before averaging. Use long precision on platforms where
    available. The inputs must themselves preserve the differences of interest.
    """
    x, y, w = _sample(candidate, baseline, weight, p)
    if p == 1.:
        return float(np.sum((x-y)*w, dtype=np.longdouble))
    a, b = _threshold(x, w, p), _threshold(y, w, p)
    if abs(a-b) > np.max(abs(x-y)):
        # Floating cumulative sums in differing orders can straddle a mass knot.
        # Moving one threshold through its minimizing interval is harmless in
        # exact arithmetic. Clamp to prevent huge, cancelling threshold terms.
        d = float(np.max(abs(x-y)))
        a = min(max(a, b-d), b+d)
    diff = np.where((x > a) & (y > b), (x-y)-(a-b),
                    np.maximum(x-a, 0.)-np.maximum(y-b, 0.))
    return float((a-b)+np.sum(diff.astype(np.longdouble)*w, dtype=np.longdouble)/p)


def path(candidate, baseline, p, weight=None, *, max_size=64):
    """Independent small-sample integral of top-ranked paired differences."""
    x, y, w = _sample(candidate, baseline, weight, p)
    if len(x) > max_size:
        raise ValueError("Exact crossing enumeration is for small samples")
    v = x-y
    i, j = np.triu_indices(len(v), 1)
    keep = v[i] != v[j]
    i, j = i[keep], j[keep]
    root = (y[j]-y[i])/(v[i]-v[j])
    knots = np.unique(np.r_[0., root[(root > 0.) & (root < 1.)], 1.])
    total = 0.
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        z = y+(.5*a+.5*b)*v
        order = np.argsort(-z, kind="stable")
        coeff = np.diff(np.r_[0., np.minimum(1., np.cumsum(w[order])/p)])
        total += (b-a)*np.dot(coeff, v[order])
    return float(total)


def _parameters(d, max_weight, p, error):
    if not (0. <= d < np.inf and 0. < max_weight <= 1. and 0. < p <= 1.
            and 0. < error < 1.):
        raise ValueError("Invalid movement bound, group weight, tail mass or error level")


def fixed_margin(d, max_weight, p, error=.05, *, two_sided=True):
    """Equation (2). Fixed independent groups and one fixed comparison."""
    _parameters(d, max_weight, p, error)
    if type(two_sided) is not bool:
        raise ValueError("Use two_sided=True or False")
    level = math.log(4. if two_sided else 2.)-math.log(error)
    z = max_weight*level/p
    return d*min(2., 2.*(math.sqrt(2.*z)+z/3.))


def uniform_margin(d, max_weight, lower, populations, pairs, error=.05):
    """Equation (4). Simultaneous over a fixed list, all mixtures and p >= lower."""
    _parameters(d, max_weight, lower, error)
    if any(type(k) is not int or k <= 0 for k in (populations, pairs)):
        raise ValueError("Need positive integer counts")
    z = max_weight*(math.log(8*populations*pairs)-math.log(error))/lower
    return d*min(2., 16.*(math.sqrt(2.*z/(1.+lower))+z/3.))


@dataclass(frozen=True)
class Bounds:
    estimate: float
    lower: float
    upper: float


def fixed_interval(candidate, baseline, p, movement_limit, groups, weight=None, error=.05):
    """Group masses must be fixed by design and groups independent.

    Supply a known population bound on the absolute loss change. Do not estimate
    it by taking the largest observed change. Both models must be fixed without
    using the evaluation data. This is not a post-selection guarantee.
    """
    g = np.asarray(groups)
    if g.ndim != 1 or g.dtype.kind not in "iu" or g.shape != np.shape(candidate):
        raise ValueError("Expected aligned integer group identifiers")
    x, y, w = _sample(candidate, baseline, weight, p)
    if np.any(abs(x-y) > movement_limit):
        raise ValueError("Observed pair exceeds the stated movement limit")
    if weight is not None:
        g = g[np.asarray(weight) > 0.]
    inv = np.unique(g, return_inverse=True)[1]
    size = min(float(np.bincount(inv, weights=w).max()), 1.)
    margin = fixed_margin(movement_limit, size, p, error)
    theta = contrast(candidate, baseline, p, weight)
    return Bounds(theta, max(-movement_limit, theta-margin), min(movement_limit, theta+margin))
