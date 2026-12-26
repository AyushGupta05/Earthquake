"""P253. Sharp chord errors and finite extremizers on either scenario edge."""
from __future__ import annotations

from dataclasses import dataclass
import math
import operator

import numpy as np
from scipy.optimize import brentq

from experiments.paired_shortfall import Tail, _band


def _inputs(k, h):
    if operator.index(k) < 1 or not 0. < h < np.inf:
        raise ValueError("Need positive segment budget and finite positive height")


@dataclass(frozen=True)
class Extremal:
    knots: np.ndarray
    kinks: np.ndarray
    gap: float
    laws: tuple[Tail, ...]
    kind: str


def pure_extremal(lo, hi, k, h=1.):
    _inputs(k, h)
    _band(lo, hi)
    if lo == hi:
        raise ValueError("Use a nonempty open interval")
    x = np.geomspace(1./hi, 1./lo, k+1)
    c = np.sqrt(x[:-1])*np.sqrt(x[1:])
    z = Tail.fit(np.linspace(0., h, k+1), -np.diff(np.r_[1., 1./c, 0.]))
    d = h/k*np.tanh(np.log(hi/lo)/(4*k))
    return Extremal(x, c, float(d), (z,), "pure")


def maxima(a, b, p):
    """Maximizing interior kink and weighted triangular height on each interval."""
    if not 0. < p < 1.:
        raise ValueError("Use an interior mass")
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not ((a >= 0.) & (b <= 1.) & (a < b)).all():
        raise ValueError("Invalid pair segment")
    # Rationalize 1 - sqrt((1-a)(1-b)).
    left = (a+(1.-a)*b)/(1.+np.sqrt((1.-a)*(1.-b)))
    right = np.sqrt(a)*np.sqrt(b)
    c = np.minimum(left, np.maximum(right, p))
    w = np.maximum(c, (1.-c)*p/(1.-p))
    return c, (c-a)*(b-c)/((b-a)*w)


def _split(i, j, r):
    def equation(x):
        if x <= 0.:
            return -math.inf
        if x >= 1.:
            return math.inf
        s, t = -math.log1p(-x), -math.log(x)
        return (.5*(t-s+math.log(r))+math.log(math.sinh(s/(4*i)))
                -math.log(math.sinh(t/(4*j))))
    return brentq(equation, 0., 1., xtol=1.e-15, rtol=2.e-15)


def designs(p, k):
    """Candidate minimizers, including the case where an extremal kink equals p."""
    r = (1.-p)/p
    lft, rgt = -math.log1p(-p), -math.log(p)
    for i in range(k):
        j = k-i-1
        left = (i+.5)/(r*math.tanh(lft/(4*i+2)))-.5/r
        right = (j+.5)/math.tanh(rgt/(4*j+2))-.5
        yield left+right, i, j, 2*i*lft/(2*i+1), 2*j*rgt/(2*j+1), "pivot"
    for i in range(1, k):
        j = k-i
        x = _split(i, j, r)
        s, t = -math.log1p(-x), -math.log(x)
        if s*(1.-.5/i) > lft or t*(1.-.5/j) > rgt:
            continue
        total = i/(r*math.tanh(s/(4*i)))+j/math.tanh(t/(4*j))
        yield total, i, j, s, t, "split"


def pair_extremal(p, k, h=1.):
    """Construct a worst-case pair of actual probability laws, in the original orientation."""
    _inputs(k, h)
    if not 0. < p < 1.:
        raise ValueError("Use an interior mass")
    cost, i, j, s, t, kind = min(designs(p, k))
    left = -np.expm1(-np.linspace(0., s, i+1))
    right = np.exp(-np.linspace(t, 0., j+1))
    x = np.r_[left, right if kind == "pivot" else right[1:]]
    c, ratios = maxima(x[:-1], x[1:], p)
    if (np.any(ratios <= 0.) or not np.isfinite(cost)
            or abs(np.sum(1./ratios)/cost-1.) > 5.e-9):
        raise ArithmeticError("Extremal partition does not match formula")
    widths = 1./ratios
    levels = h*np.r_[0., np.cumsum(widths)/widths.sum()]
    w = np.maximum(c, (1.-c)*p/(1.-p))
    survival = (p*(1.-c/w), p*(1.+(1.-c)/w))
    def law(prob):
        z = np.minimum.accumulate(np.clip(prob, 0., 1.))
        if np.max(abs(z-prob)) > 1.e-9:
            raise ArithmeticError("Invalid survival probabilities")
        return Tail.fit(levels, -np.diff(np.r_[1., z, 0.]))
    return Extremal(x, c, h/cost, tuple(map(law, survival)), kind)
