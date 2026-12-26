"""P170, P172. A predictable correction that can start again.

The literal implementation accepts contributions whose individual Euclidean
norm is bounded by one, and estimates their SUM. Multiply by the group
envelope and divide by n for the average in docs/restart.md. All decisions
are taken before the next observation except in the explicit bias control.
"""
from dataclasses import dataclass
import math

import numpy as np

VARIANCES = ("menu", "group", "record", "exact")
SMOOTH = {"main": ("menu", .25), "group": ("group", .25), "record": ("record", .25),
          "exact": ("exact", .25), "small": ("menu", .0625), "big": ("menu", 1.),
          "free": ("menu", .25)}
RULES = (*SMOOTH, "raw", "fixed", "adaptive", "root")


def radius(s, n, eta, adaptive=False):
    """Return r(s) using the observation count cap, with the right root."""
    if not 0. <= s < math.inf or not 0. < eta <= 1. or not n >= 1:
        raise ValueError("Invalid cumulative size, sample count or budget")
    if adaptive:
        def cost(v):
            x = math.log1p(v)
            return math.log(12.)-math.log(eta)+x+2.*math.log1p(x)
        l, r = 0., float(n)
        if r-math.sqrt(2.*r*cost(r)) > s:
            for _ in range(64):
                v = (l+r)/2.
                if v-math.sqrt(2.*v*cost(v)) <= s:
                    l = v
                else:
                    r = v
        u, h = r, cost(r)
    else:
        h = math.log(3.)-math.log(eta)
        u = min(n, s+h+math.sqrt(h*h+2.*h*s))
    return math.sqrt(2.*u*h)+2.*h/3.


def ratio(z, v, factor):
    if z == 0.:
        return 0.
    if v == 0.:
        return 1.
    return min(1., z*math.sqrt(factor/v))


def decision(rule, n, z, s, v):
    """Return measured share and an indicator that the hard guard fired."""
    if rule in SMOOTH:
        column, eta = SMOOTH[rule]
        forced = rule != "free" and z > radius(s, n, eta/2.)
        weight = ratio(z, v[VARIANCES.index(column)], eta/2.)
    elif rule == "raw":
        forced, weight = False, ratio(z, s, .25)
    elif rule in ("fixed", "adaptive", "root"):
        if rule == "root":
            boundary = math.sqrt(s)
        else:
            boundary = radius(s, n, 1. if rule == "adaptive" else .25, rule == "adaptive")
        forced, weight = z > boundary, 0.
    else:
        raise KeyError(rule)
    return (1. if forced else weight), forced


@dataclass
class Trace:
    total: np.ndarray
    weights: np.ndarray
    forced: np.ndarray
    path: np.ndarray
    energy: np.ndarray

    def stats(self):
        return np.array([self.weights.mean(), self.forced.mean(),
                         np.sum(self.forced[:-1] & ~self.forced[1:]),
                         np.linalg.norm(self.path[-1])])


def inputs(observed, supplied, variance):
    y, h, v = (np.require(a, dtype=np.float64, requirements=["C", "A"])
               for a in (observed, supplied, variance))
    if (y.ndim != 2 or min(y.shape) < 1 or h.shape != y.shape
            or v.shape != (len(y), len(VARIANCES)) or (v < 0.).any()
            or not all(np.isfinite(a).all() for a in (y, h, v))
            or not np.isfinite(v.sum(0)).all()):
        raise ValueError("Check dimensions, variances and finiteness")
    for a in (y, h):
        if np.max(np.einsum("ij,ij->i", a, a)) > 1.+1.e-10:
            raise ValueError("Scale both vectors by a common envelope")
    return y, h, v


def trace(observed, supplied, variance, rule="main", *, include_current=False,
          permanent=False):
    """One fixed input order. Optional after-sample and no-restart controls."""
    y, h, v = inputs(observed, supplied, variance)
    n = len(y)
    gap = y-h
    variance_sum = np.vstack((np.zeros(v.shape[1]), np.cumsum(v, axis=0)))
    energy = np.r_[0., np.cumsum(np.einsum("ij,ij->i", y, y))]
    path = np.zeros((n+1, y.shape[1]))
    weights, forced = np.empty(n), np.empty(n, bool)
    for i in range(n):
        k = i+int(include_current)
        z = np.linalg.norm(path[i]+gap[i] if include_current else path[i])
        weights[i], forced[i] = decision(rule, n, z, energy[k], variance_sum[k])
        if permanent and i and forced[i-1]:
            weights[i], forced[i] = 1., True
        path[i+1] = path[i]+(1.-weights[i])*gap[i]
    total = h.sum(0)+np.einsum("i,ij->j", weights, gap)
    return Trace(total, weights, forced, path, energy)
