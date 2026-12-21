"""P190. Full switching and recovery, a small-panel numerical reference.

The proposed statements use exact integration. Here we split at the two
possible crossings of log B. On either side the integrand is a polynomial.
Between them we use an antiderivative of the log of each affine factor.
This implements one local factor per test and averages only after clipping.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from experiments import resolvent
from experiments import power_rule
from experiments.evidence_switch import prior_probabilities
from experiments.leave_out import omit

MAX_GROUPS = 16384


def _groups(values, counts):
    x = np.asarray(values, dtype=float)
    c = np.asarray(counts)
    if (x.ndim != 1 or x.shape != c.shape or c.dtype.kind not in "iu"
            or (c < 0).any() or not np.isfinite(x).all() or (x < 0.).any()
            or sum(map(int, c)) > MAX_GROUPS):
        raise ValueError("Need nonnegative factors with small integer multiplicities")
    active = c > 0
    return x[active], c[active].astype(float)


def _log_at(x, u):
    # Near one, keep even a tiny positive x. At u=1 a zero gives -infinity.
    if u == 1.:
        if x == 0.:
            return -math.inf
        return math.log(x)
    if u > .5 and x < .5:
        return math.log((1.-u)+u*x)
    return math.log1p(u*(x-1.))


def _average_log(x, a, b):
    """Mean of log(1-u+u*x) over a nonempty interval in [0,1]."""
    lo, hi = sorted((_log_at(x, a), _log_at(x, b)))
    if lo == -math.inf:
        return hi-1.
    width = hi-lo
    if width > 700.:
        return hi-1.
    if width < 1.e-3:
        # hi - 1 + width/(exp(width)-1)
        return hi-.5*width+width**2*(1./12.-width**2/720.)
    return hi-1.+width/math.expm1(width)


def _above(x, c, t):
    """Return the positive-length interval of P>B, or (0,0) if empty."""
    def gap(u):
        return math.fsum(v*_log_at(z, u) for z, v in zip(x, c))-t

    def slope(u):
        # Only its sign is used. Normalize before summing to avoid overflow.
        if u == 1. and x.min() == 0.:
            return -1.
        if u == 0.:
            return math.fsum((z-1.)/max(1., x.max())*v for z, v in zip(x, c))
        # At u=1, an extremely small positive factor rules out a positive slope
        # since every positive term is bounded by one.
        if u == 1. and x.min() < 1./(2.*MAX_GROUPS):
            return -1.
        scale = max(1., 1./u)
        return math.fsum(((z-1.)/scale)/((1.-u)+u*z)*v for z, v in zip(x, c))

    if slope(0.) <= 0.:
        return 0., 0.
    right = gap(1.)
    if right >= 0.:
        if right == 0. and slope(1.) >= 0.:
            return 0., 0.
        # A root exactly at one might be the descending crossing.
        peak = 1. if right > 0. else None
    elif slope(1.) >= 0.:
        return 0., 0.
    else:
        peak = None
    if peak is None:
        low, high = 0., 1.
        for _ in range(64):
            mid = .5*(low+high)
            if slope(mid) > 0.:
                low = mid
            else:
                high = mid
        peak = .5*(low+high)
    if gap(peak) <= 0.:
        return 0., 0.
    def outside(endpoint):
        # A root can be closer to 1 than the spacing of doubles. Keep the
        # bracket endpoint *outside* the softened interval. The tiny excluded
        # piece then goes to an analytic log integral instead of an enormous
        # extrapolation of the polynomial.
        low, high = endpoint, peak
        for _ in range(80):
            mid = .5*(low+high)
            if mid == high or mid == low:
                break
            if gap(mid) <= 0.:
                low = mid
            else:
                high = mid
        return low

    a = outside(0.)
    b = 1. if right >= 0. else outside(1.)
    return a, b


def integral(values, counts, t):
    """Return V/B. Accounts for zero factors and an arbitrary upper endpoint."""
    if not 0. <= t <= 600.:
        raise ValueError("Supported log level is in [0,600]")
    x, c = _groups(values, counts)
    k = int(c.sum())
    if k == 0:
        return math.exp(-t)
    a, b = _above(x, c, t)
    u, v, w = resolvent.gauss(resolvent.grid(k).count)

    def lower(left, right):
        if left >= right:
            return 0.
        y = left*v+right*u
        z = (1.-left)*v+(1.-right)*u
        lp = np.zeros_like(y)
        for val, mass in zip(x, c):
            if val == 1.:
                continue
            lp += mass*np.log(z+val*y)
        # P<=B on a polynomial piece, up to errors in splitting the interval.
        if lp.max() > t+1.e-6:
            raise ArithmeticError("Unresolved logarithmic interval")
        return (right-left)*np.dot(w, np.exp(lp-t))

    value = lower(0., a)+lower(b, 1.)
    if b > a:
        log_average = math.fsum(v0*_average_log(z0, a, b) for z0, v0 in zip(x, c))
        value += (b-a)*(1.+max(0., log_average-t))
    if not (math.isfinite(value) and value > 0.):
        raise ArithmeticError("Integral calculation failed")
    return value


@lru_cache(maxsize=256)
def parameters(n, eta, delta=None):
    if (not isinstance(n, (int, np.integer)) or not 2 <= n <= MAX_GROUPS
            or not 1.e-200 <= eta < 1.):
        raise ValueError("Check group count and covariance budget")
    if delta is None:
        delta = 1./(1.-math.log(eta))
    if not (0. < delta < 1.):
        raise ValueError("Need two positive budget shares")
    xi, gamma = delta*eta, (1.-delta)*eta
    if min(xi, gamma) < 1.e-245:
        raise ValueError("Budget share too small")
    return xi, gamma, resolvent.level(n-1, gamma)


def deleted(values, counts, t):
    """Return V/B on a full list and after removing one of each type."""
    x, c = _groups(values, counts)
    if len(x) != len(values) or not len(x):
        raise ValueError("Expected positive multiplicities")
    c = c.astype(np.int64)
    full = integral(x, c, t)
    answer = np.empty(len(c))
    for j in range(len(c)):
        d = c.copy()
        d[j] -= 1
        answer[j] = integral(x, d, t)
    return full, answer


def response(factors, gamma, t):
    """Single-test response at the specified multiplier and threshold."""
    x = np.asarray(factors, float)
    if x.ndim != 1 or not len(x) or not 0. < gamma <= 1.:
        raise ValueError("Expected factors in one column and a positive fraction")
    a, ix, c = np.unique(x, return_inverse=True, return_counts=True)
    full, values = deleted(a, c, t)
    multiplier = math.exp(math.log(gamma)+t)
    return min(1., multiplier*full), np.minimum(1., multiplier*values[ix])


def guard(norm, energy, xi):
    u, r = power_rule.upper(energy, .5, xi)
    return np.clip((norm-r-2.)/np.sqrt(u), 0., 1.)


def movement(energy, xi, t):
    """Deterministic bound for n/b times distance to direct measurement."""
    u, r = power_rule.upper(energy, .5, xi)
    a = 1.+max(1., t)
    return (np.maximum(r+2.+np.sqrt(u), np.sqrt(2.*a*energy)+2.*a)
            +5.*energy/np.sqrt(u-3.))


def estimate(measured, supplied, bound, factors, eta=.25, delta=None, prior=None):
    y, h = (np.asarray(a, float) for a in (measured, supplied))
    bank = resolvent._matrix(factors)
    n = len(bank)
    if (y.ndim != 2 or not min(y.shape) or y.shape != h.shape or len(y) != n
            or not np.isfinite(y).all() or not np.isfinite(h).all()
            or not math.isfinite(bound) or bound <= 0.):
        raise ValueError("Check measured and supplied means and the fixed envelope")
    xi, gamma, t = parameters(n, eta, delta)
    prior = prior_probabilities(bank.shape[1], prior)
    x = (y-h)/bound
    energy = np.einsum("ij,ij->i", x, x)
    if not (energy <= 1.+1.e-12).all():
        raise ValueError("Observation exceeds supplied envelope")
    weight = np.zeros(n)
    for p, column in zip(prior, bank.T):
        weight += p*response(column, gamma, t)[1]
    extra = guard(np.linalg.norm(omit(x), axis=1), omit(energy), xi)
    weight = np.maximum(np.minimum(weight, 1.), extra)
    mean = h.mean(0)+(bound/n)*np.einsum("i,ij->j", weight, x)
    return mean, weight, (bound/n)*movement(energy.sum(), xi, t)
