"""P225-226. Design the weighting of users and aggregate their decision policies."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


def check_prices(prices):
    t = np.asarray(prices, dtype=float)
    if (t.ndim != 1 or not t.size or not np.isfinite(t).all() or not (0. <= t[0] <= t[-1] <= 1.)
            or not (np.diff(t) > 0.).all()):
        raise ValueError("Expected an increasing price menu in [0,1]")
    return t


def cost_rows(prices):
    """Each row (q, r) requires q @ unnormalized_masses >= r."""
    t = check_prices(prices)
    yes = np.triu(np.ones((len(t), len(t))))
    no = yes.T
    gaps = np.vstack([1.-t, t, t-1., -t, t[:, None]-t[None, :]])
    rows, targets = [], []
    for sign, subset in [(1., yes), (-1., no)]:
        d = np.maximum(sign*gaps, 0.)
        q = d[:, None, :]*subset
        active = d > 0.
        rows.append(q[active])
        targets.append(d[active]**2)
    return np.vstack(rows), np.concatenate(targets)


@dataclass(frozen=True)
class Design:
    masses: np.ndarray
    lower: float
    dual: np.ndarray

    @property
    def cost(self):
        return float(self.masses.sum())

    @property
    def probabilities(self):
        return self.masses/self.cost


def design(prices):
    """Small menus. Return primal and dual witnesses, including roundoff allowances."""
    q, b = cost_rows(prices)
    # Divide by the largest entry of each row for stability at nearby prices.
    scale = q.max(axis=1)
    a = q/scale[:, None]
    r = b/scale
    result = linprog(np.ones(q.shape[1]), A_ub=-a, b_ub=-r, method="highs",
                     options={"dual_feasibility_tolerance": 1.e-9,
                              "primal_feasibility_tolerance": 1.e-9})
    if not result.success:
        raise ArithmeticError(result.message)
    mass = np.maximum(result.x, 0.)
    shortfall = float(np.max(r-np.einsum("ij,j->i", a, mass)))
    # At least one coefficient per row is one.
    mass += max(0., shortfall)+2.e-14
    y = np.maximum(-result.ineqlin.marginals, 0.)/scale
    y /= max(1., np.einsum("ij,i->j", q, y).max())+2.e-14
    lower = float(np.sum(b*y))
    if not np.isfinite(mass.sum()+lower) or not -1.e-11 <= mass.sum()-lower < 2.e-6:
        raise ArithmeticError("Failed to bracket the menu cost")
    return Design(mass, lower, y)


def interval(a, b):
    """Return the optimal mass at a, the continuous density, and the mass at b."""
    check_prices([a, b])
    z = np.array([max(a, 1.-a), 2., max(b, 1.-b)])
    cost = z[0]+(b-a)*z[1]+z[2]
    return cost, z/cost


def equally_spaced(steps):
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Expected at least one interval")
    x = np.full(steps+1, 2.*(steps-1)/steps**2)
    x[[0, -1]] = 1.
    return x


class Coordinates:
    """Rows are classes in label order. Columns are ordered price atoms.

    Within each atom use a uniform tie variable with that atom's fixed ratios.
    A schedule of forecasts is represented by the CDF of its physical action
    at each of m ordered cuts. Values of z use atom indices plus a fraction.
    """
    def __init__(self, weights):
        w = np.array(weights, dtype=float, copy=True)
        if (w.ndim != 2 or not w.size or not np.isfinite(w).all() or (w < 0.).any()
                or not w.any(axis=0).all() or not w.any(axis=1).all()):
            raise ValueError("Nonnegative costs with positive row and column totals required")
        w /= w.max(axis=1, keepdims=True)
        w /= w.sum(axis=1, keepdims=True)
        for h in range(len(w)):
            for j in range(h+1, len(w)):
                p = w[h, :, None]*w[j, None, :]
                if (np.triu(p-p.T) < -2.e-15).any():
                    raise ValueError("Prices violate likelihood ratio order")
        cdf = np.c_[np.zeros(len(w)), w.cumsum(axis=1)]
        limits = []
        for h, row in enumerate(w):
            active = np.flatnonzero(row)
            lo, hi = active[0], active[-1]+1
            cdf[h, hi:] = 1.
            if (np.diff(cdf[h, lo:hi+1]) <= 0.).any():
                raise ValueError("Zero or numerically indistinguishable interior mass")
            limits.append((lo, hi))
        self.cdf = cdf
        self.weights = w
        self.limits = limits

    def _classes(self, classes):
        c = np.asarray(classes)
        if (c.ndim != 1 or not c.size or not np.issubdtype(c.dtype, np.integer)
                or c[0] < 0 or c[-1] >= len(self.weights) or (c[:-1] > c[1:]).any()):
            raise ValueError("Expected ordered classes")
        return c.astype(int)

    def encode(self, probabilities, classes):
        """Conditional CDF per atom, final axis indexes the physical cuts."""
        p = np.asarray(probabilities, float)
        c = self._classes(classes)
        if (p.ndim < 2 or p.shape[-2:] != (self.weights.shape[1], len(c))
                or not np.isfinite(p).all() or np.any((p < 0.) | (p > 1.))
                or (np.diff(p, axis=-1) < -2.e-13).any()):
            raise ValueError("Expected one CDF per price")
        return np.einsum("...ij,ji->...j", p, self.weights[c])

    def lengths(self, coordinates, classes, ordered=True):
        u = np.asarray(coordinates, float)
        c = self._classes(classes)
        if (not u.ndim or u.shape[-1] != len(c) or not np.isfinite(u).all()
                or (u < -1.e-13).any() or (u > 1.+1.e-13).any()):
            raise ValueError("Expected a probability for each cut")
        z = np.empty_like(u)
        for h in np.unique(c):
            lo, hi = self.limits[h]
            z[..., c == h] = np.interp(u[..., c == h], self.cdf[h, lo:hi+1],
                                        np.arange(lo, hi+1, dtype=float))
        if ordered:
            if (np.diff(z, axis=-1) < -1.e-9).any():
                raise ValueError("Infeasible transition")
            z = np.maximum.accumulate(z, axis=-1)
        return z

    def decode(self, coordinates, classes, ordered=True):
        """Return conditional CDFs, or separate per-cut answers if ordered=False."""
        z = self.lengths(coordinates, classes, ordered)
        return np.clip(z[..., None, :]-np.arange(self.weights.shape[1])[:, None], 0., 1.)

    def actions(self, coordinates, classes, grid):
        """Expected action at an atom. Also works for incoherent cut probabilities."""
        x = np.asarray(grid, float)
        if (x.shape != (len(classes)+1,) or not np.isfinite(x).all()
                or np.any(np.diff(x) <= 0.)):
            raise ValueError("Need one ordered physical grid point per action")
        p = self.decode(coordinates, classes, ordered=False)
        return x[0]+np.einsum("...ij,j->...i", 1.-p, np.diff(x))
