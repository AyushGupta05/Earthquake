"""P183. Leave-one-group-out weights from products of evidence.

Given k other independent groups, choose the smallest evidence threshold for
switching entirely to direct measurement at a specified null covariance budget.
The guarantee uses factors local to each group with expectations at most one.
For multiple tests, allocate the budget before looking at their realized scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import operator

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from experiments.leave_out import omit


@dataclass(frozen=True)
class Switch:
    threshold: float  # log evidence
    floor: float
    power: float

    def __call__(self, log_z):
        z = np.asarray(log_z, dtype=float)
        if np.isnan(z).any():
            raise ValueError("NaN is not a valid log product")
        if self.floor == 1.:
            return np.ones_like(z)
        if self.power == 0.:
            return (z > -np.inf).astype(float)
        # Negative infinity is the log of a zero factor.
        x = self.power * np.minimum(z-self.threshold, 0.)
        return self.floor + (1.-self.floor)*np.exp(x)


def _size(k):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("Expected an integer group count")
    try:
        m = operator.index(k)
    except TypeError as e:
        raise ValueError("Expected an integer group count") from e
    if not 1 <= m <= 2**53:
        raise ValueError("Invalid number of other groups")
    return m


def _terms(t, k, zero):
    # All quantities on the log scale or bounded. No exp(t) needed.
    d = -k*math.expm1(-t/k)
    z = -math.expm1(-t)
    a = 0. if zero else (math.exp(-t)*(d/z) if t else 1.)
    return d, a


def log_price(t, k, zero=False):
    """Minimum log covariance ratio over common product responses at log level t."""
    k = _size(k)
    if not math.isfinite(t) or t < 0.:
        raise ValueError("Expected finite nonnegative log threshold")
    d, a = _terms(t, k, zero)
    return -t + math.log1p(d/(1.+a))


def at_level(k, t, zero=False, *, critical=False):
    """An optimal free-floor or zero-floor rule. critical selects (4) for zero."""
    k = _size(k)
    if not math.isfinite(t) or t <= 0.:
        raise ValueError("The log threshold must be positive and finite")
    d, a = _terms(t, k, zero)
    power = .5
    if zero and (critical or t < k*math.log1p(1./(k+1))):
        power = .5*(d + d/k)/(1.+d)
    return Switch(t, a/(1.+a), power)


@lru_cache(maxsize=8192)
def _solve(k, eta, zero):
    if eta == 1.:
        return Switch(0., 0. if zero else 1., 0.)
    target = math.log(eta)
    upper = -target + math.log1p(k) + 1.
    t = brentq(lambda x: log_price(x, k, zero)-target, 0., upper,
               xtol=1.e-24, rtol=1.e-15)
    return at_level(k, t, zero)


def calibrate(k, eta=.25, zero=False):
    """Return a response at covariance fraction eta, for k other groups."""
    k = _size(k)
    if not 0. < eta <= 1.:
        raise ValueError("Expected a covariance budget in (0,1]")
    return _solve(k, float(eta), bool(zero))


def other_products(factors):
    """Exclusive log products, one row per independent group, one column per test."""
    x = np.asarray(factors, dtype=float)
    if x.ndim != 2 or not min(x.shape) or (x < 0.).any() or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty matrix of finite nonnegative test factors")
    # Never subtract log zero from itself. The sole zero is omitted on its own row.
    positive = x > 0.
    logs = np.log(x, out=np.zeros_like(x), where=positive)
    return np.where(omit((~positive).astype(float)) == 0., omit(logs), -np.inf)


def prior_probabilities(size, prior):
    if prior is None:
        return np.full(size, 1./size)
    p = np.asarray(prior, dtype=float)
    if (p.shape != (size,) or not (p > 0.).all() or not np.isfinite(p).all()
            or abs(p.sum()-1.) > 1.e-11):
        raise ValueError("Expected positive prior probabilities summing to one")
    return p/p.sum()


def combined(logs, eta=.25, *, prior=None, zero=False, maximum=False):
    """Aggregate separately calibrated responses by clipped Euclidean norm or max."""
    z = np.asarray(logs, dtype=float)
    if z.ndim != 2 or not min(z.shape) or np.isnan(z).any() or not 0. < eta <= 1.:
        raise ValueError("Invalid log products or covariance budget")
    n, size = z.shape
    p = prior_probabilities(size, prior)
    if n == 1:
        # With no other observations, spend the budget on a constant share.
        return np.array([math.sqrt(eta)])
    if (p == p[0]).all():
        values = calibrate(n-1, eta/size, zero)(z)
    else:
        values = np.column_stack([calibrate(n-1, eta*x, zero)(col)
                                  for x, col in zip(p, z.T)])
    if maximum:
        return values.max(1)
    return np.minimum(1., np.sqrt(np.einsum("ij,ij->i", values, values)))


def averaged(logs, eta=.25, *, prior=None):
    """Take a square root AFTER mixing products, using the finite upper bound (8)."""
    z = np.asarray(logs, dtype=float)
    if z.ndim != 2 or not min(z.shape) or np.isnan(z).any() or not 0. < eta <= 1.:
        raise ValueError("Invalid log products or covariance budget")
    n, size = z.shape
    p = prior_probabilities(size, prior)
    if n == 1:
        return np.array([math.sqrt(eta)])
    k = n-1
    target = math.log(eta)
    lp = np.log(p)

    def residual(t):
        d = -k*np.expm1((lp-t)/k)
        return -t + math.log1p(np.sum(p*d)) - target

    t = (1. if residual(1.) <= 0. else
         brentq(residual, 1., 1.+math.log1p(k)-target))
    return Switch(t, 0., .5)(logsumexp(z+lp, axis=1))


def estimate(measured, supplied, factors, eta=.25, *, prior=None, zero=False):
    """Use a common scalar weight across all columns of a vector measurement."""
    y, h = (np.asarray(v, dtype=float) for v in (measured, supplied))
    logs = other_products(factors)
    if (y.ndim != 2 or not min(y.shape) or len(y) != len(logs) or h.shape != y.shape
            or not np.isfinite(y).all() or not np.isfinite(h).all()):
        raise ValueError("Misaligned or invalid observations")
    weights = combined(logs, eta, prior=prior, zero=zero)
    return (h+weights[:, None]*(y-h)).mean(0), weights
