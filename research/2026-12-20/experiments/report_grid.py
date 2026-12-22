"""P229–231. Coverage of two risks by scalarized decisions.

A risk line takes value (1-t)*risk[0]+t*risk[1]. The exact final batch
assumes that the supplied risk pairs were optimal at their prices.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atanh, expm1, log, log1p, sqrt
from operator import index

import numpy as np


def _count(n, minimum=0):
    n = index(n)
    if n < minimum:
        raise ValueError("Insufficient calls")
    return n


def _prices(q, endpoints=False):
    q = np.asarray(q, dtype=float)
    if (q.ndim != 1 or not len(q) or not (0. <= q[0] <= q[-1] <= 1.)
            or not np.all(np.diff(q) > 0.)):
        raise ValueError("Expected strictly increasing prices in [0,1]")
    if endpoints and (q[0] != 0. or q[-1] != 1.):
        raise ValueError("Missing endpoint")
    return q


def _pairs(pairs):
    p = np.asarray(pairs, dtype=float)
    if (p.ndim != 2 or not len(p) or p.shape[1] != 2 or
            not np.all((p >= 0.) & (p <= 1.))):
        raise ValueError("Expected risk pairs in the unit square")
    return p


def values(pairs, t):
    """Matrix of risk values with one row per price."""
    p = _pairs(pairs)
    x = np.asarray(t, dtype=float).reshape(-1, 1)
    if not np.all((x >= 0.) & (x <= 1.)):
        raise ValueError("Prices outside the unit interval")
    return (1.-x)*p[:, 0]+x*p[:, 1]


def intersections(pairs):
    """All interior crossings. Intended for small, independent exact checks."""
    p = _pairs(pairs)
    i, j = np.triu_indices(len(p), 1)
    a, b = (p[i]-p[j]).T
    k = ((a < 0.) & (b > 0.)) | ((b < 0.) & (a > 0.))
    return a[k]/(a[k]-b[k])


@dataclass(frozen=True)
class Coverage:
    delta: float
    price: float
    uniform: float
    designed: float
    alternative: float


def coverage(available, extras):
    """Compare a library B to A = B union extras. Both inputs are nonempty."""
    b, e = _pairs(available), _pairs(extras)
    a = np.vstack([b, e])
    q = np.unique(np.r_[0., .25, .5, .75, 1., intersections(a)])
    d = values(b, q).min(axis=1)-values(a, q).min(axis=1)
    area = np.diff(q)*(d[1:]+d[:-1])/2
    uniform = float(area.sum())
    cost = uniform+.75*(d[0]+d[-1])
    edge = area[(q[1:] <= .25) | (q[:-1] >= .75)].sum()
    atom = d[np.searchsorted(q, [0., .25, .75, 1.])].sum()/8.
    j = int(d.argmax())
    return Coverage(float(d[j]), float(q[j]), uniform, float(cost/2.5),
                    float((cost+.1*(atom-edge))/2.5))


def cell_peak(l, u, z):
    """Peak location and unit-cost radius conditional on switch mean z."""
    if not (0. <= l < u <= 1. and 0. <= z <= 1.):
        raise ValueError("Invalid cell")
    a, b = sqrt(1.-l), sqrt(1.-u)
    c, d = sqrt(l), sqrt(u)
    if 1.-a*b <= z:
        return 1.-a*b, (1.-z)*(u-l)/(a+b)**2
    if c*d >= z:
        return c*d, z*(u-l)/(c+d)**2
    return z, (z-l)*(u-z)/(u-l)


def fixed_errors(prices, left=0., right=1.):
    """Exact worst errors on exterior, interior, exterior gaps, in that order."""
    q = _prices(prices)
    if not (0. <= left <= q[0] and q[-1] <= right <= 1.):
        raise ValueError("Invalid region of interest")
    middle = [2.*cell_peak(l, u, .5)[1] for l, u in zip(q, q[1:])]
    return np.array([(q[0]-left)/max(q[0], 1.-q[0]), *middle,
                     (right-q[-1])/max(q[-1], 1.-q[-1])])


def fixed_grid(n, endpoints=False):
    """Optimal fixed queries for the full interval. Use log-space equations."""
    n = _count(n, 2 if endpoints else 1)
    if n == 1:
        return np.array([.5])
    k, odd = divmod(n, 2)
    lo, hi = 0., .5
    for _ in range(65):
        d = .5*(lo+hi)
        lhs = (0. if endpoints else log1p(d))+(0. if odd else log1p(2.*d))
        if lhs+4.*(k-1+odd)*atanh(d) >= log(2.):
            hi = d
        else:
            lo = d
    step = 4.*atanh(hi)
    start = 0. if endpoints else log1p(hi)
    left = np.array([-expm1(-start-j*step) for j in range(k)])
    return _prices(np.r_[left, [.5] if odd else [], 1.-left[::-1]], endpoints)


def _advance(l, z, e):
    """Rightmost reachable knot for positive cost e and interior z."""
    if l >= 1. or cell_peak(l, 1., z)[1] <= e:
        return 1.
    if e < 1.-z and (1.-l)*(1.-z-e) >= (1.-z)*(1.-z+e):
        return min(1., l+4.*(1.-l)*(1.-z)*e/(1.-z+e)**2)
    if e < z and l*(z+e) >= z*(z-e):
        return min(1., l+4.*l*z*e/(z-e)**2)
    if z-l <= e:  # Ambiguous inverse within floating-point resolution.
        lo, hi = l, 1.
        for _ in range(55):
            u = .5*(lo+hi)
            if u <= l or cell_peak(l, u, z)[1] <= e:
                lo = u
            else:
                hi = u
        return lo
    return min(1., z+e*(z-l)/(z-l-e))


def cell_grid(k, z):
    """Optimal k interior queries in a unit cell, including both old endpoints."""
    k = _count(k)
    if not 0. <= z <= 1.:
        raise ValueError("Invalid switch position")
    if k == 0 or z in (0., 1.):
        return np.linspace(0., 1., k+2)
    # Reflect very asymmetric cases before bisection.
    if z > .5:
        return _prices(1.-cell_grid(k, 1.-z)[::-1], True)
    lo, hi = 0., z*(1.-z)
    for _ in range(60):
        e = .5*(lo+hi)
        l = 0.
        for _ in range(k):
            l = _advance(l, z, e)
            if l == 1.:
                break
        if l == 1. or cell_peak(l, 1., z)[1] <= e:
            hi = e
        else:
            lo = e
    q = [0.]
    for _ in range(k):
        q.append(_advance(q[-1], z, hi))
    return _prices([*q, 1.], True)


def cell_error(q, z):
    q = _prices(q, True)
    return max(cell_peak(l, u, z)[1] for l, u in zip(q, q[1:]))


def first_batch(n):
    """Uniform first grid for the asymptotically optimal exact procedure."""
    n = _count(n, 2)
    c = 4./log(2.)
    m = min(n-1, max(1, round(c*n/(4.*(c-2.)))))
    return np.linspace(0., 1., m+1)


@dataclass(frozen=True)
class Batch:
    new: np.ndarray
    counts: np.ndarray
    bound: float


def _assemble(q, local, bound):
    counts = np.array([len(g)-2 for g in local])
    extra = np.concatenate([l+w*g[1:-1] for l, w, g in zip(q, np.diff(q), local)])
    _prices(np.sort(np.r_[q, extra]), True)
    return Batch(extra, counts, float(bound))


def last_batch(first, answers, k):
    """Conditional optimal last batch given one exact answer per first price."""
    k = _count(k)
    q = _prices(first, True)
    a = _pairs(answers)
    if len(q) != len(a):
        raise ValueError("One answer per price required")
    cost = values(a, q)
    if (cost.diagonal()-cost.min(axis=1)).max() > 2.e-12:
        raise ValueError("Replies conflict with exact optimization")
    slope = a[:, 1]-a[:, 0]
    mass = np.maximum(0., -np.diff(slope))
    scale = mass*np.diff(q)
    # Normalize with the two endpoint differences. Subtracting slopes and
    # multiplying by width separately can move an exact tie just inside a cell.
    gain = np.maximum(0., np.diag(cost, 1)-np.diag(cost)[:-1])
    other = np.maximum(0., np.diag(cost, -1)-np.diag(cost)[1:])
    total = gain+other
    z = np.divide(gain, total, out=np.zeros_like(gain), where=total > 0.)
    local = [np.array([0., 1.]) for _ in scale]
    error = scale*z*(1.-z)
    for step in range(k):
        i = int(np.argmax(error))
        if error[i] <= 8.*np.finfo(float).eps:
            # Further equalization at machine precision can round the next
            # price into a known one. Keep the current bound and split the
            # widest remaining gaps. Extra calls cannot increase that bound.
            for _ in range(step, k):
                sizes = [w*np.diff(g).max() for w, g in zip(np.diff(q), local)]
                cell = int(np.argmax(sizes))
                g = local[cell]
                j = int(np.argmax(np.diff(g)))
                local[cell] = np.insert(g, j+1, (g[j]+g[j+1])/2.)
            break
        local[i] = cell_grid(len(local[i])-1, z[i])
        error[i] = scale[i]*cell_error(local[i], z[i])
    return _assemble(q, local, error.max())


def approximate_batch(first, answers, k, tolerance):
    """Allow suboptimal decisions, still with known risks. Use all k queries."""
    q = _prices(first, True)
    a = _pairs(answers)
    k = _count(k)
    if not (0. <= tolerance <= 1.) or len(q) != len(a):
        raise ValueError("Expected a valid tolerance and one answer per price")
    cost = values(a, q)
    if (cost.diagonal()-cost.min(axis=1)).max() > tolerance+2.e-12:
        raise ValueError("Answers inconsistent with stated accuracy")
    active = a[cost.argmin(axis=1)]
    slope = active[:, 1]-active[:, 0]
    load = np.maximum(0., -np.diff(slope))*np.diff(q)
    # Each list contains load/(4*r) for r=1,2,... equal subintervals.
    pieces = np.ones(len(load), dtype=int)
    for _ in range(k):
        i = int(np.argmax(load/pieces)) if load.max() else int(np.argmax(np.diff(q)/pieces))
        pieces[i] += 1
    local = [np.linspace(0., 1., r+1) for r in pieces]
    return _assemble(q, local, min(1., 2.*tolerance+.25*float(np.max(load/pieces))))
