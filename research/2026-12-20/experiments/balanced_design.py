"""P116. Allocate upward motion before drawing any labels or split bits.

Each column is a group and each row a utility tier. The returned allocation
maximizes nominal utility minus the optimized log-cosh cutoff. Utility is a
design choice. Only the later split test measures realized savings.
"""
from dataclasses import dataclass
from math import log

import numpy as np
from scipy.optimize import brentq


def log_cosh(z):
    """Stable for small and moderately large arguments."""
    return np.log1p(2.*np.sinh(.5*np.asarray(z, dtype=float))**2)


def information(z):
    """KL of a tilted sign with natural parameter z from a fair sign."""
    return z*np.tanh(z)-log_cosh(z)


@dataclass(frozen=True)
class Design:
    allocation: np.ndarray
    tilt: float
    cutoff: float
    utility: float
    dual: float
    information: float

    @property
    def margin(self):
        return self.utility-self.cutoff


def inputs(capacities, scores, prob):
    d, s = (np.asarray(x, dtype=float) for x in (capacities, scores))
    if (d.ndim != 2 or not d.shape[0] or s.shape != (d.shape[0],)
            or not np.isfinite(d).all() or not np.isfinite(s).all()
            or (d < 0.).any() or (s < 0.).any() or (s >= 1.).any()
            or (np.diff(s) >= 0.).any() or not 1.e-12 <= prob < .5):
        raise ValueError("Require capacities, descending nominal scores in [0,1), valid level")
    return d, s, -log(prob)


def allocate(capacities, scores, prob):
    """Solve the concave allocation problem. Ties in a group form one tier.

    Use a common change of scale to make very small displacements benign.
    The zero solution also covers equality at the maximum attainable KL.
    """
    d, s, level = inputs(capacities, scores, prob)
    caps = np.arctanh(s)[:, None]
    top = np.max(np.where(d > 0., caps, 0.), axis=0)
    feasible = float(information(top).sum())
    if feasible <= level:
        return Design(np.zeros_like(d), 0., 0., 0., 0., feasible)

    scale = float(d.sum(axis=0).max())
    cumulative = np.cumsum(d/scale, axis=0)

    def logits(t):
        return np.minimum(cumulative*t, caps).max(axis=0)

    def excess(t):
        return float(information(logits(t)).sum())-level

    hi = 1.
    while excess(hi) < 0.:
        hi *= 2.
        if not np.isfinite(hi):
            raise ArithmeticError("Inadequate numeric range for the design")
    t = brentq(excess, 0., hi, xtol=1.e-14, rtol=2.e-14)
    z = logits(t)
    tilt = t/scale
    # Assign the highest scoring capacity first within each group.
    remaining = z/tilt
    take = np.empty_like(d)
    for k, row in enumerate(d):
        take[k] = np.minimum(row, np.maximum(remaining, 0.))
        remaining -= take[k]
    # Use the realized group sums for the primal and a feasible tilt for the dual.
    actual = tilt*take.sum(axis=0)
    cutoff = (level+float(log_cosh(actual).sum()))/tilt
    utility = float((s[:, None]*take).sum())
    divergence = float(information(z).sum())
    bias = np.tanh(z)*min(1., level/divergence)
    dual = float((d*np.maximum(s[:, None]-bias, 0.)).sum())
    gap = dual-(utility-cutoff)
    if abs(gap) > 2.e-10*float(d.sum()):
        raise ArithmeticError("Large primal-dual gap")
    return Design(take, tilt, cutoff, utility, dual, divergence)


def prescribe(d, group, tier, scores, prob):
    """Assign row movement pro rata within each score and group."""
    distance = np.asarray(d, dtype=float)
    group, tier = np.asarray(group), np.asarray(tier)
    scores = np.asarray(scores, dtype=float)
    if (distance.ndim != 1 or group.shape != distance.shape or tier.shape != group.shape
            or scores.ndim != 1 or group.dtype.kind not in "iu" or tier.dtype.kind not in "iu"
            or not np.isfinite(distance).all() or (distance < 0.).any()
            or (tier < 0).any() or (tier >= len(scores)).any()):
        raise ValueError("Invalid group, score tier or distance")
    levels, g = np.unique(group, return_inverse=True)
    tier = tier.astype(np.intp, copy=False)
    flat = tier*len(levels)+g
    mass = np.bincount(flat, weights=distance, minlength=len(levels)*len(scores))
    mass = mass.reshape((len(scores), len(levels)))
    design = allocate(mass, scores, prob)
    ratios = np.divide(design.allocation, mass, out=np.zeros_like(mass, dtype=float), where=mass > 0.)
    return distance*ratios[tier, g], design


def extremal_vector(d, cutoff):
    """All but at most one entry on the box boundary, sum equal to cutoff."""
    d = np.asarray(d, dtype=float)
    if (d.ndim != 1 or not np.isfinite(d).all() or (d < 0.).any()
            or not 0. <= cutoff <= d.sum()):
        raise ValueError("Invalid exposures or cutoff")
    used = np.minimum(float(d.sum())+cutoff, 2.*np.cumsum(d))
    return np.diff(used, prepend=0.)-d
