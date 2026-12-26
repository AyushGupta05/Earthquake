"""P254. Convex point blends in hindsight. Bounds from primal weights and dual cuts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.paired_shortfall import Tail


@dataclass(frozen=True)
class Blend:
    low: float
    high: float
    weights: np.ndarray
    steps: int

    @property
    def gap(self):
        return self.high-self.low


def simplex(z):
    x = np.maximum(0., np.asarray(z, float))
    if x.ndim != 1 or not np.isfinite(x).all() or x.sum() <= 0.:
        raise ValueError("Invalid simplex point")
    return x/x.sum()


def minimize(m, separate, warm=None, tol=2.e-6, limit=180):
    """Minimize a max of homogeneous linear forms, accessing active rows only."""
    if m < 1 or tol <= 0. or limit < 1:
        raise ValueError("Invalid optimization request")
    x = simplex(np.ones(m) if warm is None else warm)
    if x.shape != (m,):
        raise ValueError("Wrong starting dimension")
    upper, lower, best = np.inf, 0., x
    rows = []
    cost = np.r_[np.zeros(m), 1.]
    eq = np.r_[np.ones(m), 0.][None, :]
    for it in range(1, limit+1):
        active = np.atleast_2d(separate(x))
        if active.shape[1] != m or not len(active) or not np.isfinite(active).all():
            raise ArithmeticError("Invalid supporting plane")
        value = float(np.einsum("ij,j->i", active, x).max())
        if value < upper:
            upper, best = value, x.copy()
        rows.extend(active)
        cuts = np.asarray(rows)
        lp = linprog(cost, A_ub=np.column_stack((cuts, -np.ones(len(cuts)))),
                     b_ub=np.zeros(len(cuts)), A_eq=eq, b_eq=[1.], bounds=(0., None),
                     method="highs", options={"primal_feasibility_tolerance":1.e-9,
                                              "dual_feasibility_tolerance":1.e-9})
        if not lp.success:
            raise ArithmeticError(lp.message)
        # Any mixture of cuts gives a lower bound at its smallest coordinate.
        # Do not treat the LP solver's rounded primal value as a lower bound.
        mix = -lp.ineqlin.marginals
        if mix.max() > 0.:
            lower = max(lower, float(np.einsum("i,ij->j", simplex(mix), cuts).min()))
        if lower > upper+1.e-8*max(1., upper):
            raise ArithmeticError("Inconsistent blend certificate")
        if upper-lower <= tol:
            break
        x = simplex(lp.x[:m])
    # Account for negligible roundoff inversions between two attained bounds.
    return Blend(min(lower, upper), upper, best, it)


def all_high(r, high, target, **opts):
    """Smallest maximum ratio to the target across overall and high-label MAE."""
    a, b = target
    if (r.ndim != 2 or high.shape != (len(r),) or high.dtype.kind != "b"
            or not high.any() or min(a, b) <= 0. or not np.isfinite([a, b]).all()):
        raise ValueError("Need a supported positive pair of reference risks")
    rh = r[high]
    def cut(x):
        sign = np.sign(np.einsum("ij,j->i", r, x))
        return np.array([np.einsum("i,ij->j", sign, r)/(len(r)*a),
                         np.einsum("i,ij->j", sign[high], rh)/(len(rh)*b)])
    return minimize(r.shape[1], cut, **opts)


def weights(sequence):
    """Population columns for original recording and equal sequence mass."""
    seq, inv, counts = np.unique(sequence, return_inverse=True, return_counts=True)
    if not len(seq) or np.ndim(sequence) != 1:
        raise ValueError("Expected nonempty sequence identities")
    w = np.column_stack((np.full(len(sequence), 1./len(sequence)), 1./(len(seq)*counts[inv])))
    return w/w.sum(axis=0)


def top_cut(r, capacity, x):
    """Subgradient of upper-tail absolute loss, including fractional ties."""
    signed = np.einsum("ij,j->i", r, x)
    loss = np.abs(signed)
    order = np.argsort(-loss)
    mass = np.cumsum(capacity[order])
    j = int(np.searchsorted(mass, 1.))
    if j == len(mass):
        if not len(mass) or mass[-1] < 1.-1.e-8:
            raise ValueError("Insufficient upper-tail mass")
        j -= 1
    ix = order[:j+1]
    w = capacity[ix].copy()
    w[-1] = max(0., 1.-(mass[j-1] if j else 0.))
    return np.einsum("i,ij->j", w*np.sign(signed[ix]), r[ix])


def prune(r, w, hi):
    """No omitted row can be in any requested tail of any blend."""
    lo, up = r.min(axis=1), r.max(axis=1)
    minimum = np.maximum(0., np.maximum(lo, -up))
    maximum = np.maximum(abs(lo), abs(up))
    # An enlarged tail guarantees slack for ties in the weighted order statistic.
    if hi >= 1.:
        return np.ones(len(r), bool)
    bound = min(Tail.fit(minimum, z).quantile(min(1., hi+1.e-7)) for z in w.T)
    return maximum >= bound-1.e-10*max(1., bound)


def tail(r, w, lam, **opts):
    capacity = np.einsum("ij,j->i", w, lam)
    if np.any(capacity < 0.) or not np.isfinite(capacity).all():
        raise ValueError("Invalid observation weights")
    return minimize(r.shape[1], lambda x: top_cut(r, capacity, x), **opts)
