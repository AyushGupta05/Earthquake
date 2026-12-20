"""Finite-cohort mean protection for just the unlabelled remainder of a random audit.

Labels can be arbitrarily dependent across units. Exposure, grouping and
proposals must be fixed before independent Bernoulli audit coins are drawn.
No claim for a new population follows from this finite-cohort experiment.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from experiments.active import slope


def probabilities(mass, fraction, design="move"):
    """Bernoulli probabilities for the positive-movement units."""
    b = np.asarray(mass, float)
    if (b.ndim!=1 or not len(b) or not np.isfinite(b).all() or (b<=0).any()
            or not 0 < fraction < 1):
        raise ValueError("Invalid exposure design")
    if design=="uniform":
        return np.full_like(b, fraction)
    if design!="move":
        raise ValueError("Unknown audit design")
    # Water filling with exact saturation of the units we must always inspect.
    order = np.argsort(-b)
    z = b[order]
    budget = fraction*len(z)-np.arange(len(z))
    remaining = np.cumsum(z[::-1])[::-1]
    j = np.flatnonzero(z*budget < remaining)[0]
    p = np.ones_like(b)
    p[order[j:]] = z[j:]*(budget[j]/remaining[j])
    if not np.isclose(p.sum(), fraction*len(z), rtol=1.e-10) or (p<=0).any() or (p>1).any():
        raise ArithmeticError("Invalid inclusion probability")
    return p


def deviation(prob, bound, delta):
    """Chernoff bound for sum (p_i - audit_i) * z_i, |z_i|<=bound_i.

    For either sign of z, convexity in z bounds each moment generating
    function by its larger value at the two endpoints, computed in log space.
    """
    p, b = np.asarray(prob, float), np.asarray(bound, float)
    if (p.ndim!=1 or p.shape!=b.shape or (p<0).any() or (p>1).any() or (b<0).any()
            or not np.isfinite([p,b]).all() or not 0 < delta < 1):
        raise ValueError("Invalid bounded Bernoulli design")
    active = (p>0) & (p<1) & (b>0)
    if not active.any():
        return 0.
    p, b = p[active], b[active]
    # The positive endpoint maximizes the MGF of (p-I)z when p >= 1/2,
    # by the monotonicity of sinh(x)/x. Reflect both signs otherwise.
    prob1 = np.maximum(p,1.-p)
    prob0 = np.minimum(p,1.-p)
    scale = b.max()
    z = b/scale
    l0, l1 = np.log(prob0), np.log(prob1)
    def f(logt):
        t = np.exp(logt)
        val = np.logaddexp(l0+prob1*z*t, l1-prob0*z*t)
        return (np.maximum(val, 0.).sum()-np.log(delta))/t
    opt = minimize_scalar(f, bounds=(-20,20), method="bounded")
    # Every fixed t gives an upper bound. The deterministic range is valid too.
    return scale*min(f(opt.x)*(1.+1.e-11), float(np.sum(z*prob1)))


@dataclass(frozen=True)
class Margins:
    unobserved: float
    estimate: float

    @property
    def total(self):
        return self.unobserved+self.estimate


def margins(mass, prob, delta=.05):
    w, p = np.asarray(mass, float), np.asarray(prob, float)
    if (w.shape!=p.shape or (w<=0).any() or (p<=0).any() or not 0 < delta < 1):
        raise ValueError("Invalid mass, probability or confidence")
    return Margins(deviation(p,w,delta/2.), deviation(p,w*(1-p)/p,delta/2.))


def choose_step(y_seen, r_seen, d_seen, p_seen, reserve, iterations=28):
    """Only observed records are inputs, with each unit's probability repeated by row."""
    y, r, d, p = map(lambda x: np.asarray(x, float), (y_seen,r_seen,d_seen,p_seen))
    if (y.ndim!=1 or any(v.shape!=y.shape for v in (r,d,p)) or not np.isfinite([y,r,d,p]).all()
            or (d<0).any() or (p<=0).any() or (p>1).any() or iterations<1
            or not np.isfinite(reserve) or reserve < 0):
        raise ValueError("Invalid observations or reserve")
    def passes(s):
        return float(np.sum((1-p)/p*slope(y,r,d,s))) < -reserve
    if passes(1.):
        return 1.
    if not passes(0.):
        return 0.
    left, right = 0., 1.
    for _ in range(iterations):
        mid = .5*(left+right)
        if passes(mid):
            left = mid
        else:
            right = mid
    return left
