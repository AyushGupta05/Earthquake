"""P121. Retain a fraction of every upward opportunity at ordinary-risk parity.

Fit a monotone 1-Lipschitz map f(d) in [0,d] on a grid of opportunities d.
An observation can occupy any opportunity in its interval. All fitting uses
absolute corrections in the units of the response. The grid includes zero.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack


def vec(x):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected a finite nonempty vector")
    return a


def grid(x):
    x = vec(x)
    if len(x) < 2 or x[0] != 0. or (np.diff(x) <= 0.).any():
        raise ValueError("Grid must start at zero and increase strictly")
    return x


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        x, y = grid(self.x), vec(self.y)
        if (len(x) != len(y) or (y < 0.).any() or (y > x).any()
                or (np.diff(y) < -1.e-11).any() or (np.diff(y-x) > 1.e-11).any()):
            raise ValueError("Invalid shape or movement")
        object.__setattr__(self, "x", x.copy())
        object.__setattr__(self, "y", y.copy())

    @property
    def floor(self):
        return float((self.y[1:]/self.x[1:]).min())

    def __call__(self, d):
        z = np.asarray(d, float)
        if not np.isfinite(z).all() or (z < 0.).any() or (z > self.x[-1]).any():
            raise ValueError("Out of range opportunity")
        return np.clip(np.interp(z, self.x, self.y), self.floor*z, z)

    def export(self):
        return dict(x=self.x.tolist(), y=self.y.tolist())


@dataclass(frozen=True)
class Fit:
    accuracy: Curve
    balanced: Curve
    gain_low: float
    gain_high: float
    fraction_low: float
    fraction_high: float
    risk: float
    rounds: int
    cuts: int
    degenerate: bool


def constraints(row, col, val, n, m):
    return coo_matrix((np.hstack(val), (np.hstack(row), np.hstack(col))),
                      shape=(n, m)).tocsr()


def project(x, y, floor):
    """Enforce both slope inequalities and the pointwise lower bound."""
    u = np.maximum.accumulate(np.clip(y, floor*x, x))
    f = x+np.minimum.accumulate(u-x)
    return Curve(x, np.clip(f, floor*x, x))


class Design:
    """Many records can share the same endpoints, independently of their targets."""
    def __init__(self, knots, left, right, residual, weights):
        self.x = x = grid(knots)
        lo, hi, t, w = map(vec, (left, right, residual, weights))
        if (any(v.shape != t.shape for v in (lo, hi, w)) or np.any(lo > hi)
                or lo.min() < 0. or hi.max() > x[-1] or (w < 0.).any()
                or not 0. < w.sum() < np.inf):
            raise ValueError("Invalid interval sample")
        use = w > 0.
        self.t = t[use]
        self.w = w[use]/w.sum()
        l = np.searchsorted(x, lo[use], side="right")-1
        r = np.searchsorted(x, hi[use], side="left")
        self.left, self.right = l, r
        self.rounding = float(np.sum(self.w*np.maximum(lo[use]-x[l], x[r]-hi[use])))
        self.n = n = len(x)
        edge, self.group = np.unique(l*n+r, return_inverse=True)
        self.a, self.b = edge//n, edge % n
        self.g = g = len(edge)
        self.volume = v = np.bincount(self.group, self.w)
        self.local = self.w/v[self.group]
        self.threshold = 2.*np.maximum(self.t, 0.)
        if not np.isfinite(self.threshold).all():
            raise ValueError("Residuals exceed supported numerical range")
        self.size = n+g+1
        self.cost = np.r_[-np.bincount(self.a, v, minlength=n), v, 0.]
        self.upper = np.r_[x, x[self.a]+x[self.b], 1.]
        # Variables are knot predictions, group excesses and the common fraction.
        i = np.arange(1, n)
        self.shape = constraints(
            [i-1, i-1, n-2+i, n-2+i, 2*n-3+i, 2*n-3+i],
            [i, i-1, i-1, i, i, np.full(len(i), self.size-1)],
            [np.ones(len(i)), -np.ones(len(i)), np.ones(len(i)), -np.ones(len(i)),
             -np.ones(len(i)), x[1:]], 3*(n-1), self.size)
        self.rhs = np.r_[np.diff(x), np.zeros(2*(n-1))]
        self.cuts, self.origins = [], []
        self.add_support(np.zeros(n))
        self.add_support(x)

    def risk(self, y):
        """Worst excess absolute loss after rounding outwards."""
        increase = np.maximum(self.t-y[self.left], y[self.right]-self.t)-abs(self.t)
        return float(np.sum(self.w*increase))

    def add_support(self, y):
        contact = (y[self.a]+y[self.b])[self.group]
        active = self.threshold <= contact
        dw = self.local*active
        slope = np.bincount(self.group, dw, minlength=self.g)
        base = np.bincount(self.group, dw*self.threshold, minlength=self.g)
        i = np.arange(self.g)
        self.cuts.append(constraints([i, i, i], [self.a, self.b, i+self.n],
                                    [slope, slope, -np.ones(self.g)], self.g, self.size))
        self.origins.append(base)

    def master(self, gain=None, floor=0.):
        if not 0. <= floor <= 1. or (gain is not None and (not 0. <= gain < np.inf or floor)):
            raise ValueError("Invalid budget")
        matrices = [self.shape, *self.cuts]
        ends = [self.rhs, *self.origins]
        lo, hi = np.zeros(self.size), self.upper.copy()
        if gain is None:
            c = self.cost
            lo[-1] = hi[-1] = floor
        else:
            c = np.zeros(self.size)
            c[-1] = -1.
            budget = self.cost.copy()
            budget[-1] = gain
            matrices.append(csr_matrix(budget[None, :]))
            ends.append(np.zeros(1))
        mat, rhs = vstack(matrices, format="csr"), np.concatenate(ends)
        res = linprog(c, mat, rhs, bounds=np.stack([lo, hi], axis=1), method="highs-ds",
                      options=dict(primal_feasibility_tolerance=1.e-9,
                                   dual_feasibility_tolerance=1.e-9))
        if not res.success:
            raise ArithmeticError(res.message)
        # Any nonnegative multipliers give a lower bound for this relaxation.
        price = np.maximum(0., -res.ineqlin.marginals)
        slope = c+mat.T@price
        bound = float(np.minimum(lo*slope, hi*slope).sum()-np.sum(price*rhs))
        trial = project(self.x, res.x[:self.n], floor)
        if not np.isfinite(bound) or bound > res.fun+1.e-7:
            raise ArithmeticError("Invalid lower witness")
        return bound, trial

    def minimum(self, floor=0., tol=1.e-9, limit=32):
        if not 0. <= floor <= 1. or not 0. < tol < np.inf or type(limit) is not int or limit < 1:
            raise ValueError("Use a valid floor and positive iteration limits")
        solution = Curve(self.x, floor*self.x)
        upper, lower = self.risk(solution.y), -np.inf
        for step in range(1, limit+1):
            z, trial = self.master(floor=floor)
            lower = max(lower, z)
            cost = self.risk(trial.y)
            if cost < upper:
                solution, upper = trial, cost
            if lower > upper+2.e-9:
                raise ArithmeticError("Risk lower witness exceeds attainable loss")
            if upper-lower <= tol:
                break
            self.add_support(trial.y)
        return min(lower, upper), upper, solution, step

    def fit(self, limit=32, tol=2.e-5):
        if not 0. < tol < 1.:
            raise ValueError("Invalid relative tolerance")
        low, high, accuracy, steps = self.minimum(limit=limit)
        gmin, gmax = max(0., -high), max(0., -low)
        if gmin <= 1.e-10:
            zero = Curve(self.x, np.zeros(self.n))
            # In a numerically unresolved zero-gain case report the entire interval.
            return Fit(accuracy, zero, gmin, gmax, 0., 1., 0., steps, self.g*len(self.cuts), True)
        chosen, lower, upper = accuracy, min(accuracy.floor, gmin/gmax), 1.
        for step in range(1, limit+1):
            z, trial = self.master(gain=gmin)
            upper = min(upper, -z)
            achieved = min(trial.floor, -self.risk(trial.y)/gmax)
            if achieved > lower:
                lower, chosen = achieved, trial
            if lower > upper+2.e-7:
                raise ArithmeticError("Invalid relative improvement bracket")
            if upper-lower <= tol:
                break
            self.add_support(trial.y)
        return Fit(accuracy, chosen, gmin, gmax, lower, max(lower, upper), self.risk(chosen.y),
                   steps+step, self.g*len(self.cuts), False)

    def flat(self):
        """Best gain and balanced solution in the constant-fraction subfamily."""
        x = self.x
        l, r = x[self.left], x[self.right]
        keep = l+r > 0.
        if not np.any(keep):
            return 0., 0., 0.
        score = self.threshold[keep]/(l+r)[keep]
        order = np.argsort(score)
        steps = np.cumsum((self.w*(l+r))[keep][order])
        j = min(len(order)-1, int(np.searchsorted(steps, np.sum(self.w*l))))
        best = min(1., float(score[order[j]]))
        value = -self.risk(x*best)
        if value <= 1.e-10:
            return 0., 0., 0.
        lo, hi = best, 1.
        for _ in range(48):
            mid = .5*(lo+hi)
            if self.risk(x*mid)+value*mid <= 0.:
                lo = mid
            else:
                hi = mid
        return best, lo, value
