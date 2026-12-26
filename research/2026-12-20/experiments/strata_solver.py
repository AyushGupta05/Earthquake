"""P192. Cutting planes for the two lower gains and their geometric mean."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.strata import ROLES, Result, expand, collapse


@dataclass(frozen=True)
class Search:
    result: Result
    lower: float
    upper: float
    iterations: int
    reason: str
    scales: tuple

    @property
    def gap(self):
        return self.upper-self.lower


def common(gains, plan=None):
    """The earlier decision uses a 1e-13 score grid. Recheck its original gains."""
    m = gains.shape[1]
    if plan is None:
        if gains[1].any():
            from experiments.ordered_pool import choose
            plan = choose(-gains, np.zeros(2), True)
        else:
            j = int(gains[0].argmax())
            plan = j, j, 0.
    i, j, s = plan
    if not (-1 <= i < m and -1 <= j < m and 0. <= s <= 1.):
        raise ValueError("Invalid common mixture")
    p = np.zeros(m)
    p[max(0, i)] += 1.-s
    p[max(0, j)] += s
    a, b = np.einsum("ij,j->i", gains, p)
    if min(a, b) < 0.:
        return Result(np.eye(1, m).repeat(3, axis=0), 0., 0., 0., 0., 0., False)
    return Result(np.stack([p]*3), 0., a, b, 0., 0., True)


def normalize(gains, oracle):
    spread = np.einsum("i,i->", oracle.w, np.ptp(oracle.table[0], axis=1))
    sa = max(1.e-14, 1.e-5*spread, float(np.max(np.abs(gains))))
    sh = max(sa*1.e-8, float(np.max(np.abs(gains[1]))))
    return sa, sh


def tangent(u, v):
    """Affine upper bound on the utility in normalized coordinates."""
    r = max(1.e-10, min(1.e10, max(v, 1.e-12)/max(u, 1.e-12)))
    t = r**(1./3.)
    return np.array([2.*t/3., 1./(3.*t*t)])


class Master:
    def __init__(self, roles, gains, scales):
        self.roles = roles
        groups = max(roles)+1
        self.shape = (groups, gains.shape[1])
        self.size = np.prod(self.shape)+3
        self.eq = np.zeros((groups, self.size))
        for j in range(groups):
            self.eq[j, :-3].reshape(self.shape)[j] = 1.
        self.scales = scales
        self.rows = []
        self.add(np.array([0.*gains[0], 0.*gains[0], gains[1]]), 0., 1., scales[1])
        self.touch(1., 1.)

    def add(self, plane, first, second, scale):
        sa, sh = self.scales
        row = np.zeros(self.size)
        row[:-3] = -collapse(plane, self.roles).ravel()/scale
        row[-3:-1] = first*sa/scale, second*sh/scale
        self.rows.append(row)

    def touch(self, u, v):
        row = np.zeros(self.size)
        row[-3:-1] = -tangent(u, v)
        row[-1] = 1.
        self.rows.append(row)

    def cut(self, shape):
        self.add(shape.ordinary_plane, 1., 0., self.scales[0])
        self.add(shape.sum_plane, 1., 1., sum(self.scales))

    def upper_bound(self, rows, prices):
        """Validate a dual upper value independently of primal solver status.

        Nonnegative multipliers on utility planes must total one. Positive
        shortfalls for the two gain inequalities can be assigned to individual
        rows (high first, then ordinary). The remaining linear form is maximized
        separately over each simplex. No integer or exact arithmetic is claimed.
        """
        prices = np.maximum(prices, 0.)
        tangents = rows[:, -1] == 1.
        if not np.isfinite(prices).all() or prices[tangents].sum() <= 0.:
            raise ArithmeticError("Missing objective prices")
        prices[tangents] /= prices[tangents].sum()
        combined = np.einsum("i,ij->j", prices, rows)
        for coordinate in (-2, -3):
            missing = max(0., -combined[coordinate])
            if missing > 0.:
                other = -5-coordinate
                j = np.flatnonzero((rows[:, coordinate] == 1.) & (rows[:, other] == 0.))[0]
                combined += missing*rows[j]
        if min(combined[-3:-1]) < -1.e-10 or abs(combined[-1]-1.) > 1.e-9:
            raise ArithmeticError("Invalid dual coverage")
        return float((-combined[:-3]).reshape(self.shape).max(1).sum())

    def next(self):
        rows = np.asarray(self.rows)
        c = np.zeros(self.size)
        c[-1] = -1.
        opts = dict(dual_feasibility_tolerance=1.e-9, primal_feasibility_tolerance=1.e-9)
        # All roles concentrated on the reference with zero gains give a
        # feasible solution. A numerical presolve can discard it on tied
        # inputs, even for both available algorithms. Keep the first valid
        # answer and retry the original constraints without that reduction.
        for method, presolve in (("highs-ds", True), ("highs-ipm", True),
                                 ("highs-ds", False), ("highs-ipm", False)):
            res = linprog(c, rows, np.zeros(len(rows)), self.eq, np.ones(len(self.eq)),
                          method=method, options={**opts, "presolve":presolve})
            if res.success and np.isfinite(res.x).all():
                break
        else:
            raise ArithmeticError("Unsolved outer program: "+str(res.message))
        u, v = np.maximum(0., res.x[-3:-1])
        x = np.maximum(res.x[:-3].reshape(self.shape), 0.)
        x /= x.sum(1, keepdims=True)
        return expand(x, self.roles), u, v, self.upper_bound(rows, -res.ineqlin.marginals)


def solve(oracle, gains, family="three", *, previous=None, max_steps=96,
          relative=2.e-4, absolute=1.e-7):
    """Return the best checked feasible plan, with a numerical optimality gap.

    Bound units are cube root utility after independently scaling the ordinary
    and high gains. Relative gaps are invariant to this normalization.
    """
    if (family not in ROLES or not isinstance(max_steps, int) or max_steps < 1
            or not 0. <= absolute < 1. or not 0. <= relative < 1.):
        raise ValueError("Check comparison family, tolerance and steps")
    gains = oracle.scores(gains)
    incumbent = common(gains, previous)
    scales = normalize(gains, oracle)
    sa, sh = scales
    best = incumbent.utility(scales)
    if np.max(gains[1]) == 0.:
        return Search(incumbent, 0., 0., 0, "no_positive_high", scales)
    roles = ROLES[family]
    lp = Master(roles, gains, scales)
    lp.cut(oracle.evaluate(incumbent.lotteries, gains))
    if best > 0.:
        lp.touch(incumbent.all_gain/sa, incumbent.high_gain/sh)
    upper = np.inf
    reason = "limit"
    last = None
    for iteration in range(1, max_steps+1):
        p, u, v, bound = lp.next()
        upper = min(upper, bound)
        shape = oracle.evaluate(p, gains)
        trial = shape.best(p)
        if trial is not None and trial.utility(scales) > best+1.e-12:
            incumbent = trial
            best = trial.utility(scales)
        if upper < best-2.e-7*max(1., best):
            raise ArithmeticError("Upper estimate below feasible utility")
        upper = max(upper, best)
        if upper-best <= absolute+relative*best:
            reason = "tolerance"
            break
        if last is not None and (np.max(np.abs(p-last[0])) < 1.e-12 and
                                 abs(u-last[1])+abs(v-last[2]) < 1.e-12):
            reason = "stalled"
            break
        lp.touch(u, v)
        lp.cut(shape)
        last = p, u, v
    return Search(incumbent, best, upper, iteration, reason, scales)
