"""P186-187. A switch based on all the individual test factors.

The inputs have one row per independent group and one column per fixed test.
Products in this module always use a single test across all the given rows.
Integration weights are independent of the observed factors.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre, logsumexp

from experiments.evidence_switch import _size, prior_probabilities


def log_price(t, k):
    """Log of the exact minimax covariance fraction at log threshold t."""
    k = _size(k)
    if not math.isfinite(t) or t < 0.:
        raise ValueError("Invalid log threshold")
    if t == 0.:
        return 0.
    # -log of the mean of exp(s*t/k) for s=0,...,k.
    if t < 1.e-5:
        # The next Taylor term of this symmetric grid is O(t**4).
        return -.5*t-((1.+2./k)*t*t)/24.
    return (-t+math.log1p(k)+math.log(-math.expm1(-t/k))
            -math.log(-math.expm1(-t-t/k)))


def level(k, eta=.25):
    """Log product sufficient for a complete switch with the exact integral."""
    k = _size(k)
    if not 0. < eta <= 1.:
        raise ValueError("Invalid budget")
    if eta == 1.:
        return 0.
    target = math.log(eta)
    return brentq(lambda x: log_price(x, k)-target, 0., 1.+math.log1p(k)-target,
                  xtol=1.e-22, rtol=1.e-15)


def relative_bound(k, m):
    """Analytic error of the mathematical Gauss rule, excluding roundoff."""
    k, m = _size(k), _size(m)
    if 2*m > k:
        return 0.
    return 4.*(k+1)*math.exp(-2.*m*m/k)/(-math.expm1(-2.*m/k))


def node_count(k, tolerance):
    k = _size(k)
    if not 0. <= tolerance < 1.:
        raise ValueError("Need a relative tolerance in [0,1)")
    high = k//2+1
    if tolerance == 0.:
        return high
    low = 0
    while high-low > 1:
        mid = (high+low)//2
        if relative_bound(k, mid) <= tolerance:
            high = mid
        else:
            low = mid
    return high


def _polys(x, m, unit):
    """Legendre polynomials of degrees m and m-1 by fixed-point recurrence."""
    before, now = unit, x
    for j in range(2, m+1):
        before, now = now, ((2*j-1)*x*now-(j-1)*unit*before)//(j*unit)
    return now, before


@lru_cache(maxsize=256)
def gauss(m):
    """Nodes, their complements and weights on [0,1].

    Refine in integer fixed point to avoid amplified endpoint errors in the
    returned weights. Round each complement independently before evaluation.
    """
    m = _size(m)
    x0 = roots_legendre(m)[0]
    unit = 1 << 132
    nodes, weights = np.empty(m), np.empty(m)
    for j in range((m+1)//2):
        x = round(float(x0[j])*unit)
        for _ in range(2):
            f, prev = _polys(x, m, unit)
            x -= f*(unit*unit-x*x)//(m*(unit*prev-x*f))
        f, prev = _polys(x, m, unit)
        # -1 and +1 endpoints are both excluded.
        weight = (unit*unit-x*x)*unit*unit/(m*(unit*prev-x*f))**2
        nodes[j] = (unit+x)/(2*unit)
        nodes[-1-j] = (unit-x)/(2*unit)
        weights[j] = weights[-1-j] = weight
    if (not (0. < nodes[0] <= nodes[-1] < 1.) or not (np.diff(nodes) > 0.).all()
            or not (weights > 0.).all() or abs(math.fsum(weights)-1.) > 1.e-14):
        raise ArithmeticError("Invalid Gauss rule")
    nodes.flags.writeable = weights.flags.writeable = False
    return nodes, nodes[::-1], weights


@dataclass(frozen=True)
class Grid:
    count: int
    error: float
    adjustment: float


def grid(k, exact=False):
    """Default high-accuracy rule. Use exact=True for polynomial exactness."""
    k = _size(k)
    m = node_count(k, 0. if exact else 1.e-12/(1.+math.sqrt(k+1)))
    error = relative_bound(k, m)
    return Grid(m, error, 1./(1.+math.sqrt(k+1)*error)**2)


def _matrix(factors):
    x = np.asarray(factors, dtype=float)
    if x.ndim != 2 or not min(x.shape) or not (x >= 0.).all() or not np.isfinite(x).all():
        raise ValueError("Need a finite nonnegative group by test matrix")
    return x


def _exclusive(d):
    """Other-column sums, blocked so the omitted input is never added then removed."""
    def scan(x):
        total = np.zeros_like(x)
        np.cumsum(x[..., :-1], axis=-1, out=total[..., 1:])
        total[..., -2::-1] += np.cumsum(x[..., :0:-1], axis=-1)
        return total

    if d.shape[1] <= 64:
        return scan(d)
    pad = (-d.shape[1]) % 64
    x = np.pad(d, ((0, 0), (0, pad))).reshape(len(d), -1, 64)
    y = scan(x)
    y += _exclusive(x.sum(-1))[..., None]
    return y.reshape(len(d), -1)[:, :d.shape[1]]


def log_integrals(factors, *, exact=False, ceiling=None):
    """Return log integrals of products omitting each row, for all columns.

    ceiling is an optional cap in LOG units. A column already over the cap on
    every deletion need not be integrated further. O(m n J) time and O(n J)
    memory, apart from the O(m^2) initialization of the reusable nodes.
    """
    x = _matrix(factors)
    n, columns = x.shape
    if ceiling is not None and not math.isfinite(ceiling):
        raise ValueError("Need a finite log cap")
    cap = np.inf if ceiling is None else ceiling
    if n == 1:
        return np.full_like(x, min(0., cap))
    nodes, left, weights = gauss(grid(n-1, exact).count)
    result = np.full((columns, n), -np.inf)
    # Early, interior nodes often certify clipping of a large discrepancy.
    order = np.argsort(np.abs(nodes-.5), kind="stable")
    # Use contiguous group arrays for blocked sums of log factors.
    for start in range(0, columns, 32):
        end = min(columns, start+32)
        a = np.ascontiguousarray(x[:, start:end].T)
        out = result[start:end]
        active = np.arange(end-start)
        for node in order:
            d = np.log(left[node]+nodes[node]*a)
            log_weight = math.log(weights[node])
            # Even a zero factor gives positive d's argument at an interior node.
            term = _exclusive(d)+log_weight
            if len(active) == len(out):
                np.logaddexp(out, term, out=out)
            else:
                out[active] = np.logaddexp(out[active], term)
            if ceiling is not None:
                complete = np.min(term, axis=1) >= cap
                if complete.any():
                    out[active[complete]] = cap
                    active = active[~complete]
                    if len(active) == 0:
                        break
                    a = a[~complete]
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite log integral")
    return np.minimum(result.T, cap)


def weights_from_logs(logs, eta=.25, *, prior=None, exact=False):
    """Clip the scaled average of the integrals, correcting the quadrature budget."""
    z = np.asarray(logs, dtype=float)
    if (z.ndim != 2 or not min(z.shape) or not np.isfinite(z).all()
            or not 0. < eta <= 1.):
        raise ValueError("Invalid log integrals or budget")
    p = prior_probabilities(z.shape[1], prior)
    if len(z) == 1:
        return np.array([eta])
    adjust = grid(len(z)-1, exact).adjustment
    log_e = logsumexp(z+np.log(p), axis=1)
    return np.exp(np.minimum(0., log_e+math.log(eta)+math.log(adjust)))


def weights(factors, eta=.25, *, prior=None, exact=False):
    x = _matrix(factors)
    if not 0. < eta <= 1.:
        raise ValueError("Invalid covariance fraction")
    p = prior_probabilities(x.shape[1], prior)
    if len(x) == 1:
        return np.array([eta])
    adjust = grid(len(x)-1, exact).adjustment
    cap = 1.-math.log(eta)-math.log(adjust)-math.log(p.min())
    return weights_from_logs(log_integrals(x, exact=exact, ceiling=cap), eta,
                             prior=p, exact=exact)


def estimate(measured, supplied, factors, eta=.25, *, prior=None, exact=False):
    y, h = (np.asarray(v, float) for v in (measured, supplied))
    w = weights(factors, eta, prior=prior, exact=exact)
    if (y.ndim != 2 or not min(y.shape) or len(y) != len(w) or y.shape != h.shape
            or not np.isfinite(y).all() or not np.isfinite(h).all()):
        raise ValueError("Misaligned or invalid observations")
    return (h+w[:, None]*(y-h)).mean(0), w
