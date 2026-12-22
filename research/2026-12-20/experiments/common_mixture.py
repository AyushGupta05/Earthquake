"""P244. Issue a menu of quantiles using one mixture of the original laws."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.regret_repair import solve_envelope


TOL = 5.e-10


def _simplex(mat, width):
    """Feasibility of nonpositive halfspaces over the probability simplex."""
    if not len(mat):
        return np.ones(width)/width
    c = np.asarray(mat)
    # An all-positive row precludes feasibility. An all-nonpositive row is idle.
    if (c.min(axis=1) > 0.).any():
        return None
    a = c[c.max(axis=1) > 0.]
    if not len(a) or np.all(a.sum(axis=1) <= 0.):
        return np.ones(width)/width
    # The feasibility-only LP can return "unknown" even for a strictly
    # infeasible menu. Instead minimize its largest signed violation, a
    # bounded game. Check a primal or dual witness before every decision.
    for alg in ("highs-ds", "highs-ipm"):
        x = linprog(np.r_[np.zeros(width), 1.],
                    A_ub=np.column_stack((a, -np.ones(len(a)))), b_ub=np.zeros(len(a)),
                    A_eq=[np.r_[np.ones(width), 0.]], b_eq=[1.], method=alg,
                    bounds=[(0., None)]*width+[(None, None)],
                    options={"presolve": False, "primal_feasibility_tolerance": 1.e-10,
                             "dual_feasibility_tolerance": 1.e-10})
        if not x.success:
            continue
        p = x.x[:width].clip(0., 1.)
        p = p/p.sum()
        if np.max(np.einsum("il,l->i", c, p)) <= TOL:
            return p
        q = np.maximum(0., -x.ineqlin.marginals)
        if q.sum() > 0. and np.min(np.einsum("il,i->l", a, q/q.sum())) > 1.e-12:
            return None
    raise ArithmeticError("No reliable primal or dual mixture witness")


@dataclass(frozen=True)
class Choice:
    factor: float
    report: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    residual: float


@dataclass(frozen=True)
class Solution:
    mixture: np.ndarray
    independent_mix: float
    order: float
    optimal: Choice
    equal: Choice
    tests: int


class Menu:
    """Raw quantile slopes and optional law-specific regret normalization."""
    def __init__(self, labels, laws, prices, rows, tau=.5, alpha=0.):
        y, p, w, g = (np.asarray(a, float) for a in (labels, laws, prices, rows))
        if (y.ndim != 1 or len(y) < 2 or (np.diff(y) <= 0.).any() or p.ndim != 2
                or w.ndim != 2 or g.ndim != 2 or not min(len(p), len(w), len(g))
                or p.shape[1] != len(y) or w.shape[1] != len(y) or g.shape[1] != len(p)
                or (p < 0.).any() or (p.sum(1) <= 0.).any() or (w <= 0.).any()
                or (g < 0.).any() or (g.max(axis=0) <= 0.).any() or not 0. < tau < 1.
                or not all(np.isfinite(v).all() for v in (y, p, w, g, alpha))):
            raise ValueError("Invalid laws, prices, labels, norm or loss")
        if (np.diff(np.diff(np.log(w), axis=0), axis=1) < -1.e-12).any():
            raise ValueError("Relative label prices must be nondecreasing")
        self.y, self.n, self.m = y, len(p), len(w)
        steps = np.flatnonzero(np.any(w[:, 1:] != w[:, :-1], axis=0))
        self.cut = None
        if len(steps) == 1 and np.all(np.diff(w[:, -1]/w[:, 0]) > 0.):
            self.cut = int(steps[0])+1
            self.has_low = (p[:, :self.cut] > 0.).any(axis=1)
            self.has_high = (p[:, self.cut:] > 0.).any(axis=1)
        paid = w[:, None, :]*(p/p.sum(axis=1, keepdims=True))[None, :, :]
        z = paid.sum(axis=2, keepdims=True)
        slopes = np.cumsum(paid, axis=2)[:, :, :-1]-tau*z
        slopes[abs(slopes) <= 8.*np.finfo(float).eps*z] = 0.
        # Common positive scaling per constraint, never price normalization per law.
        raw = slopes.transpose(0, 2, 1)
        size = np.max(abs(raw), axis=2, keepdims=True)
        self.d = raw/np.where(size > 0., size, 1.)
        self.raw = raw
        self.total = z[:, :, 0]
        step = slopes*(z**(-alpha))*np.diff(y)
        risk = np.zeros_like(paid)
        risk[:, :, 1:] = np.cumsum(step.clip(min=0.), axis=2)
        risk[:, :, :-1] += np.cumsum((-step[:, :, ::-1]).clip(min=0.), axis=2)[:, :, ::-1]
        cost = np.einsum("gn,tnm->tgm", g, risk)
        self.free = solve_envelope(y, cost)
        v, b = cost.max(axis=1), self.free.minimum[:, None]
        self.ratios = np.maximum(1., np.divide(v, b, out=np.where(v == 0., 1., np.inf),
                                               where=b > 0.))
        self.cells = np.searchsorted(y, self.free.independent, side="right")-1

    def support(self, left, right):
        """Exclude impossible ties analytically for a strict single cutoff."""
        keep = np.ones(self.n, bool)
        if self.cut is not None and self.m > 1:
            # An earlier slope must be <=0 and a later slope >=0. If
            # their cells overlap in reverse order, every intervening
            # slope must vanish under both prices. Below the cutoff this
            # requires zero high mass, above it zero low mass.
            a, b = np.maximum.accumulate(left[:-1]), right[1:]
            overlap = a >= b
            if np.any(overlap & (b < self.cut)):
                keep &= ~self.has_high
            if np.any(overlap & (a >= self.cut)):
                keep &= ~self.has_low
        return keep

    def _limits(self, factor):
        if not 1. <= factor < np.inf:
            raise ValueError("Expected a finite factor at least one")
        accept = self.ratios <= factor
        inside = ~accept.any(axis=1)
        left = accept.argmax(axis=1)-1
        right = len(self.y)-1-accept[:, ::-1].argmax(axis=1)
        # With no acceptable knot the mixture must have zero slope in the cell.
        left[inside] = self.cells[inside]
        right[inside] = self.cells[inside]
        if np.any(inside & ((left < 0) | (left >= len(self.y)-1))):
            raise ArithmeticError("Missing containing cell")
        return left, right

    def feasible(self, factor):
        """Intersect the sets of priors allowing a good report at each price."""
        left, right = self._limits(factor)
        lo = np.flatnonzero(left >= 0)
        hi = np.flatnonzero(right < len(self.y)-1)
        keep = self.support(left, right)
        if not keep.any():
            return None
        matrix = np.vstack([self.d[lo, left[lo]], -self.d[hi, right[hi]]])
        if keep.all():
            return _simplex(matrix, self.n)
        part = matrix[:, keep]
        scale = np.max(abs(part), axis=1, keepdims=True)
        weights = _simplex(part/np.where(scale > 0., scale, 1.), int(keep.sum()))
        if weights is None:
            return None
        out = np.zeros(self.n)
        out[keep] = weights
        return out

    def _signs(self, pi, factor):
        """Respect the same strict price changes when recovering tied reports."""
        slope = np.einsum("mln,n->ml", self.d, pi)
        # An externally specified prior only needs summation tolerance. A
        # fitted prior also has the linear solver's feasibility tolerance.
        tol = 32.*np.finfo(float).eps if factor is None else TOL
        signs = np.where(abs(slope) <= tol, 0., np.sign(slope))
        if self.cut is None:
            return signs
        cells = np.flatnonzero((signs == 0.).sum(axis=0) > 1)
        for cell in cells:
            active = self.has_high if cell < self.cut else self.has_low
            if not np.any(pi[active] > 0.):
                continue
            # With positive mass across the cutoff, a given cell can tie
            # only once. Prefer the smallest residual compatible with all
            # required signs of a fitted prior.
            idx = np.flatnonzero(signs[:, cell] == 0.)
            if factor is not None:
                left, right = self._limits(factor)
                earliest = np.max(np.flatnonzero(right <= cell), initial=0)
                latest = np.min(np.flatnonzero(left >= cell), initial=self.m-1)
                idx = idx[(idx >= earliest) & (idx <= latest)]
            if not len(idx):
                raise ArithmeticError("Repeated near-zero slopes have no valid transition")
            j = idx[np.argmin(abs(slope[idx, cell]))]
            signs[:, cell] = np.sign(j-np.arange(self.m))
        return signs

    def fixed(self, weights, *, factor=None):
        """Best factor for this particular mixture including favorable ordered ties."""
        pi = np.asarray(weights, float)
        if (pi.shape != (self.n,) or not np.isfinite(pi).all() or (pi < 0.).any()
                or abs(pi.sum()-1.) > 1.e-8):
            raise ValueError("Expected one probability per scenario")
        slope = self._signs(pi, factor)
        j = np.arange(slope.shape[1])
        first = np.max(np.where(slope < 0., j+1, 0), axis=1)
        last = np.min(np.where(slope > 0., j, len(self.y)-1), axis=1)
        lower = self.y[np.maximum.accumulate(first)]
        upper = self.y[np.minimum.accumulate(last[::-1])[::-1]]
        if (lower > upper).any():
            raise ArithmeticError("Invalid ordered quantile intervals")
        q = np.clip(self.free.ordered, lower, upper)
        k = np.searchsorted(self.y, q, side="left")-1
        u = np.searchsorted(self.y, q, side="right")-1
        mass = np.einsum("mn,n->m", self.total, pi)
        raw = np.einsum("mln,n->ml", self.raw, pi)/mass[:, None]
        r = np.arange(self.m)
        a = np.where(k >= 0, raw[r, k.clip(min=0)], 0.)
        b = np.where(u < len(self.y)-1, -raw[r, u.clip(max=len(self.y)-2)], 0.)
        err = max(0., a.max(), b.max())
        if err > 1.e-6 or np.any(np.diff(q) < 0.):
            raise ArithmeticError("Nonoptimal quantile or price reversal")
        return Choice(max(1., self.free.price(q).max()), q, lower, upper, err)

    def solve(self):
        """Binary search for the best intersection, then clip the ordered solution."""
        equal = self.fixed(np.ones(self.n)/self.n)
        bound = self.free.ratio
        weights = self.feasible(1.)
        price = 1.
        tests = 1
        if weights is None:
            grid = np.unique(self.ratios[np.isfinite(self.ratios) & (self.ratios > 1.)])
            if not len(grid):
                raise ArithmeticError("No finite factors for this family")
            # Start near the uniform-mixture value. Always keep a final catch-all.
            end = min(len(grid)-1, np.searchsorted(grid, equal.factor*(1.+1.e-9)))
            weights = self.feasible(grid[end])
            tests += 1
            if weights is None:
                end = len(grid)-1
                weights = self.feasible(grid[end])
                tests += 1
            if weights is None:
                raise ArithmeticError("Even accepting all labels is infeasible")
            start = -1
            while end-start > 1:
                i = (start+end)//2
                q = self.feasible(grid[i])
                tests += 1
                if q is None:
                    start = i
                else:
                    end, weights = i, q
            price = grid[end]
        optimal = self.fixed(weights, factor=price)
        expect = max(price, bound)
        if (not np.isfinite([optimal.factor, equal.factor]).all()
                or abs(optimal.factor-expect) > 2.e-6*expect
                or optimal.factor > equal.factor*(1.+2.e-6)):
            raise ArithmeticError(f"Unverified price {optimal.factor}, {expect}, {equal.factor}")
        return Solution(weights, price, bound, optimal, equal, tests)
