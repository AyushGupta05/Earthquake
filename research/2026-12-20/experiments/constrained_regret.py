"""Finite-law checks of the constrained population problem. No empirical model selection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import rel_entr


SCORES = ("crps", "distance", "brier", "kl")


def probability(a):
    a = np.asarray(a, float)
    if (a.ndim not in (1, 2) or not np.isfinite(a).all() or np.any(a < 0.)
            or not np.allclose(a.sum(axis=-1), 1., atol=2.e-14, rtol=0.)):
        raise ValueError("Invalid probability mass")
    return a


@dataclass(frozen=True)
class Law:
    x: np.ndarray
    y: np.ndarray
    p: np.ndarray

    def __post_init__(self):
        probability(self.x)
        probability(self.p)
        if (self.x.ndim != 1 or self.y.ndim != 1 or not len(self.y)
                or not np.isfinite(self.y).all() or np.any(np.diff(self.y) <= 0.)
                or self.p.shape != (len(self.x), len(self.y)) or np.max(abs(self.y)) > 1.):
            raise ValueError("Need a common ordered bounded support")

    def marginal(self):
        return np.sum(self.x[:, None]*self.p, axis=0)

    def prevalence(self):
        return self.marginal()[self.y >= 0.].sum()

    def costs(self, actions):
        actions = np.asarray(actions, float)
        if (actions.ndim not in (1, 2) or actions.shape[0] != len(self.x)
                or np.any(abs(actions) > 1.+1.e-12) or not np.isfinite(actions).all()):
            raise ValueError("Bad policy")
        y = self.y[None, :, None]
        loss = abs(actions.reshape(len(self.x), 1, -1)-y)
        mass = loss*self.p[:, :, None]*self.x[:, None, None]
        all_rows = mass.sum(axis=1)
        high = (mass*(y >= 0.)).sum(axis=1)
        return all_rows.reshape(actions.shape), high.reshape(actions.shape)

    def risk(self, a):
        if np.ndim(a) != 1 or self.prevalence() <= 0.:
            raise ValueError("Undefined high risk")
        ordinary, high = self.costs(a)
        return ordinary.sum(), high.sum()/self.prevalence()

    def slack(self, b):
        grid = np.tile(self.y, (len(self.x), 1))
        return self.costs(b)[0].sum()-self.costs(grid)[0].min(1).sum()

    def augment(self, factor):
        """Dilute with a source-only input. Pair it with zero discrepancy under both laws."""
        if not np.isfinite(factor) or factor < 1.:
            raise ValueError("Invalid likelihood ratio")
        added = np.zeros(len(self.y))
        added[0] = 1.
        return Law(np.r_[self.x/factor, 1.-1./factor], self.y, np.vstack([self.p, added]))

    def margin(self, alpha):
        """Smallest constant on 0 < r < 1. The empirical CDF jumps only on this finite support."""
        radii = abs(self.y)
        mass = self.marginal()
        if mass[radii == 0.].sum() > 0.:
            return np.inf
        return max([0.]+[mass[radii <= r].sum()/r**alpha for r in radii if 0. < r < 1.])


def common(p, q):
    if not np.array_equal(p.x, q.x) or not np.array_equal(p.y, q.y):
        raise ValueError("Laws must use common coordinates")


def divergence(p, q):
    """Conditional discrepancies evaluated directly from masses and CDFs."""
    common(p, q)
    high = p.y >= 0.
    delta = p.p-q.p
    crps = np.sum(np.diff(p.y)*np.cumsum(delta, axis=1)[:, :-1]**2, axis=1)
    brier = np.sum(delta[:, high], axis=1)**2
    def moment(a):
        w = (1.+3.*high)*a.p
        d = w.sum(axis=1)
        return d, np.sum(w*abs(p.y), axis=1)/d
    d, r = moment(p)
    extra = d*np.square(r-moment(q)[1])
    entropy = np.sum(rel_entr(p.p, q.p), axis=1)
    def integrate(v):
        use = p.x > 0.
        return np.sum(p.x[use]*v[use])
    return dict(crps=integrate(crps), distance=integrate(crps+extra),
                brier=integrate(crps+brier), kl=integrate(entropy))


def objective(p, q):
    """Independent energy-distance and squared-loss-excess formulas."""
    common(p, q)
    pair = abs(p.y[:, None]-p.y[None, :])
    high = p.y >= 0.
    weights = 1.+3.*high
    value = np.zeros(3)
    for mass, a, b in zip(p.x, p.p, q.p, strict=True):
        # Subtract first to avoid cancellation in the energy discrepancy.
        c = -.5*np.sum(pair*np.outer(a-b, a-b))
        def cost(forecast):
            r = np.average(abs(p.y), weights=weights*forecast)
            return np.sum(a*weights*(r-abs(p.y))**2)
        def cutoff(forecast):
            return np.sum(a*(high-forecast[high].sum())**2)
        value += mass*np.array([c, c+cost(b)-cost(a), c+cutoff(b)-cutoff(a)])
    return value


def linear(laws, baseline, budgets, offsets, radius=None):
    """Minimize worst high regret over all reports satisfying each ordinary budget.

    At a fixed x, both risks are affine between successive outcome knots. A mixture
    over knots therefore spans all action costs of interest. Jensen shows its mean
    report is at least as good in every coordinate. This LP has no case-specific
    slopes or optima hard-coded.
    """
    q = laws[0]
    nx = len(q.x)
    if (np.shape(baseline) != (nx,) or np.shape(offsets) != (len(laws),)
            or np.shape(budgets) != (len(laws),) or not np.isfinite([offsets, budgets]).all()):
        raise ValueError("Incompatible optimization inputs")
    for law in laws:
        common(q, law)
    knots = np.unique(np.r_[q.y, baseline, -1., 0., 1.])
    actions = np.tile(knots, (nx, 1))
    if radius is not None:
        if radius.shape != (nx,) or np.any(radius < 0.) or not np.isfinite(radius).all():
            raise ValueError("Invalid action restrictions")
        actions = np.clip(actions, -radius[:, None], radius[:, None])
    # Work in excess ordinary risk. This avoids subtracting two almost equal totals.
    rows, limits = [], []
    for i, law in enumerate(laws):
        a, h = law.costs(actions)
        excess = a-law.costs(baseline)[0][:, None]
        normalizer = law.prevalence()
        if normalizer <= 0.:
            normalizer = 1.
        rows.extend((np.r_[excess.ravel(), 0.], np.r_[h.ravel()/normalizer, -1.]))
        limits.extend((budgets[i], offsets[i]))
    eq = np.repeat(np.eye(nx), len(knots), axis=1)
    res = linprog(np.r_[np.zeros(actions.size), 1.],
                  A_ub=np.array(rows), b_ub=np.array(limits),
                  A_eq=np.column_stack((eq, np.zeros(nx))), b_eq=np.ones(nx),
                  bounds=[(0., 1.)]*actions.size+[(None, None)], method="highs",
                  options=dict(primal_feasibility_tolerance=1.e-10,
                               dual_feasibility_tolerance=1.e-10))
    if res.status == 2:
        return None
    if not res.success:
        raise ArithmeticError(res.message)
    prob = res.x[:-1].reshape(actions.shape)
    report = np.clip((actions*prob).sum(1), -1., 1.)
    for law, budget, off in zip(laws, budgets, offsets, strict=True):
        a, h = law.costs(report)
        base = law.costs(baseline)[0]
        normalized = h.sum()/(law.prevalence() or 1.)
        if (a-base).sum() > budget+5.e-9 or normalized > res.fun+off+5.e-9:
            raise ArithmeticError("Recovered action violates a risk constraint")
    return report, float(res.fun)


def oracle(p, b):
    if p.prevalence() <= 0.:
        raise ValueError("Missing high outcomes")
    return linear([p], b, [0.], [0.])


def minimax(laws, b):
    values = [oracle(p, b)[1] for p in laws]
    a, r = linear(laws, b, np.zeros(len(laws)), values)
    return a, np.asarray(values), r


def tightened(q, b, z, mode, margin=None):
    """Population witness from the proof. No true law enters the optimization."""
    if mode not in SCORES or z < 0. or not np.isfinite(z):
        raise ValueError("Invalid divergence tolerance")
    radius = None
    if mode == "distance" and z > 0.:
        threshold = z**.25
        if margin is not None:
            c, alpha = margin
            alternative = (z/c)**(1./(alpha+4))
            if c*alternative**(alpha+1) < threshold:
                threshold = alternative
        m = np.sum(q.p*abs(q.y), axis=1)
        radius = np.where(m <= threshold, min(1., 2.*threshold), 1.)
    fit = linear([q], b, [-2.*np.sqrt(2.*z)], [0.], radius)
    return (b.copy(), True) if fit is None else (fit[0], False)
