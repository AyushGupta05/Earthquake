"""P253. Construct one comparator from queried pure or pair values."""
from __future__ import annotations

import numpy as np

from experiments.paired_shortfall import Tail, _band
from experiments.tail_edges import curve, pair_data

EPS = 1.e-9


def _observations(x, f, h):
    x, f = np.asarray(x, float), np.asarray(f, float)
    if (not np.isfinite(h) or h <= 0. or x.ndim != 1 or x.shape != f.shape or not len(x)
            or not np.isfinite([x, f]).all() or (np.diff(x) <= 0.).any()
            or f.min() < -h*EPS or f.max() > h*(1.+EPS)):
        raise ValueError("Bad sample or height")
    # Normalize exact saturation despite a few ulps from averaging tail mass.
    # Otherwise (1-u)/(1-b) can spuriously be negative when b and u are 1.
    y = np.clip(f/h, 0., 1.)
    y[1.-y <= 32.*np.finfo(float).eps] = 1.
    return x, y


def _survival(length, prob, h):
    length, prob = np.asarray(length, float), np.asarray(prob, float)
    if (not np.isfinite([length, prob]).all() or length.min() < -EPS
            or prob.min() < -EPS or prob.max() > 1.+EPS
            or np.any(np.diff(prob) > EPS) or length.sum() > 1.+EPS):
        raise ArithmeticError("Invalid survival construction")
    x = np.minimum(1., np.cumsum(np.maximum(0., length)))
    s = np.minimum.accumulate(np.clip(prob, 0., 1.))
    return Tail.fit(h*np.r_[0., x], -np.diff(np.r_[1., s, 0.]))


def pure_law(x, f, h=1.):
    """Interpolate on the inverse-mass axis by one finite loss law."""
    x, y = _observations(x, f, h)
    if x[0] < 1.:
        raise ValueError("Inverse masses must be at least one")
    slopes = np.r_[np.diff(y)/np.diff(x), 0.]
    length = np.r_[y[0]-x[0]*slopes[0], -x[1:]*np.diff(slopes)]
    if length.min() < -EPS:
        raise ValueError("Incompatible pure observations")
    out = _survival(length, np.r_[1., 1./x[1:]], h)
    if np.max(abs(out.mean(1./x)/h-y)) > 5.*EPS:
        raise ArithmeticError("Failed pure recovery")
    return out


def _pivot(u, b, r):
    if u > 1.+EPS:
        return None
    if u <= b or (b == 1. and u <= 1.+EPS):
        m = 1.
    else:
        m = (1.-u)/(1.-b)
    return None if m <= 0. else (m, m/(m+r))


def _oriented(x, y, p, h):
    a, b = y[0], y[-1]
    slopes = np.diff(y)/np.diff(x)
    if np.any(np.diff(slopes) > EPS):
        return None
    if np.max(abs(y-(a+(b-a)*x))) <= EPS:
        return tuple(Tail.fit([0., h], [1.-p*v, p*v]) for v in (a, b))
    if p == 1.:
        return None
    r = (1.-p)/p
    u0, v0 = max(b, b-slopes[-1]), a+slopes[0]
    cap = _pivot(u0, b, r)
    if cap is None or v0 > b/p+EPS:
        return None
    _, c = cap
    value = np.interp(c, x, y)
    minimum = 1.-c/p+c*v0
    if minimum > value+EPS:
        if np.any(x == c) or minimum > 1.+EPS:
            return None
        j = np.searchsorted(x, c)
        x, y = np.insert(x, j, c), np.insert(y, j, min(1., minimum))
    slope = np.diff(y)/np.diff(x)
    if (np.any(np.diff(slope) > EPS) or slope[0] > slopes[0]+EPS
            or slope[-1] < b-u0-EPS):
        return None
    u = min(1., b-slope[-1])
    cap = _pivot(u, b, r)
    if cap is None:
        return None
    m = cap[0]
    loc = x[1:-1]
    drops = np.maximum(0., -np.diff(slope))
    w = np.maximum(loc/m, (1.-loc)/r)
    widths = drops*w
    q = min(u, b)
    if widths.sum() > q+EPS:
        return None
    s0 = (u-q)/(1.-q) if q < 1. else 0.
    s1 = (b-q)/(1.-q) if q < 1. else 0.
    lengths = np.r_[q-widths.sum(), widths, 1.-q]
    return (_survival(lengths, np.r_[1., p*(1.-loc/w), p*s0], h),
            _survival(lengths, np.r_[1., p*(1.+(1.-loc)/w), p*s1], h))


def pair_laws(x, f, p, h=1.):
    """Return two losses for compatible observations, or None if they fail both ways.

    Samples include endpoints. All tests are floating-point diagnostics for
    well-separated knots, not exact arithmetic at the feasibility boundary.
    """
    _band(p, p)
    x, y = _observations(x, f, h)
    if x[0] != 0. or x[-1] != 1.:
        raise ValueError("Include both endpoints")
    result = _oriented(x, y, p, h)
    if result is None:
        result = _oriented(1.-x[::-1], y[::-1], p, h)
        if result is None:
            return None
        result = result[::-1]
    a, b = result
    c, drops = pair_data(a, b, p)
    replay = curve(x, a.mean(p), b.mean(p), c, drops)
    if np.max(abs(replay/h-y)) > 5.*EPS:
        raise ArithmeticError("Failed pair recovery")
    return result
