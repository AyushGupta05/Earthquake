"""P107. Ordered transfers between groups of forecast intervals."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import isotonic_regression


def ideals(n, edges):
    """First in a pair has priority. Exponential reference for small orders."""
    if not isinstance(n, int) or n < 1 or n > 12:
        raise ValueError("Enumeration is only for at most twelve groups")
    relation = np.eye(n, dtype=bool)
    for i, j in edges:
        if (not isinstance(i, (int, np.integer)) or not isinstance(j, (int, np.integer)) or
                min(i, j) < 0 or max(i, j) >= n or i == j):
            raise ValueError("Invalid order")
        relation[i, j] = True
    for k in range(n):
        relation |= relation[:, k:k+1] & relation[k:k+1, :]
    if (relation & relation.T).sum() != n:
        raise ValueError("Cyclic order")
    mask = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)
    i, j = np.where(relation)
    return mask[(~mask[:, j] | mask[:, i]).all(1)]


def validate_levels(levels):
    a = np.asarray(levels, float)
    if (a.ndim != 1 or not a.size or not np.isfinite(a).all()
            or a.min() < 0. or a.max() > 1. or np.any(np.diff(a) < 0.)):
        raise ValueError("Use increasing levels between zero and one")
    return a


@dataclass(frozen=True)
class Solution:
    fraction: np.ndarray
    loss: np.ndarray
    flat: np.ndarray
    margin: np.ndarray
    error: np.ndarray


class Curve:
    """Slopes are per unit movement. Each item is one constant-slope piece."""

    def __init__(self, group, lengths, costs, edges=None):
        g = np.asarray(group)
        m, c = map(lambda x: np.asarray(x, float), (lengths, costs))
        if (g.ndim != 1 or not len(g) or g.dtype.kind not in "iu" or
                m.shape != g.shape or c.shape != g.shape or g.min() != 0 or
                g.max() >= len(g) or len(np.unique(g)) != int(g.max())+1
                or not np.isfinite([m, c]).all() or m.min() <= 0. or not np.isfinite(m.sum())):
            raise ValueError("Contiguous groups, positive lengths and finite costs required")
        g = g.astype(int)
        self.n = int(g.max())+1
        self.mass = np.bincount(g, weights=m)
        self.total = float(self.mass.sum())
        self.mask = None if edges is None else ideals(self.n, edges)
        ix = np.lexsort((g, c))
        self.g, self.length, self.cost = g[ix], m[ix], c[ix]
        self.before = np.zeros_like(m)
        for j in range(self.n):
            pos = np.flatnonzero(self.g == j)
            self.before[pos[1:]] = np.cumsum(self.length[pos[:-1]])

    def _cuts(self, x):
        if self.mask is not None:
            return np.einsum('ij,kj->ik', x, self.mask)
        out = np.zeros((len(x), self.n+1))
        np.cumsum(x, axis=1, out=out[:, 1:])
        return out

    def _ordered(self, levels):
        """Greedily fill the common order of segments, maintaining all ideal cuts."""
        chosen = np.zeros((len(levels), self.n))
        expense = np.zeros(len(levels))
        support = np.zeros(len(levels))
        weight = self._cuts(self.mass[None])[0]
        step = max(1, 500000 // max(len(weight), self.n))
        previous = np.zeros(self.n)
        for start in range(0, len(self.g), step):
            end = min(start+step, len(self.g))
            group = self.g[start:end]
            raw = np.zeros((len(group), self.n))
            raw[0] = previous
            raw[np.arange(len(group)), group] += self.length[start:end]
            np.cumsum(raw, axis=0, out=raw)
            previous = raw[-1].copy()
            cuts = self._cuts(raw)
            for j, level in enumerate(levels):
                limit = level*self.total+np.min(cuts-level*weight, axis=1)
                additions = np.diff(limit, prepend=support[j])
                if (min(np.min(additions), np.min(self.length[start:end]-additions)) <
                        -1.e-10*self.total):
                    raise ArithmeticError("A greedy step violates a capacity")
                chosen[j] += np.bincount(group, weights=additions, minlength=self.n)
                expense[j] += np.sum(additions*self.cost[start:end])
                support[j] = limit[-1]
        return chosen, expense

    def charges(self, mass):
        """Independent per-group integral of the increasing marginal costs."""
        x = np.asarray(mass, float)
        if x.ndim != 2 or x.shape[1] != self.n or not np.isfinite(x).all():
            raise ValueError("Expected a matrix of group totals")
        return np.array([np.sum(np.clip(row[self.g]-self.before, 0., self.length)*self.cost)
                         for row in x])

    def solve(self, levels):
        a = validate_levels(levels)
        chosen, expense = self._ordered(a)
        # Repair only roundoff in theoretically nested mass coordinates.
        x = np.maximum.accumulate(np.clip(chosen/self.mass, 0., 1.), axis=0)
        x[a == 0.] = 0.
        x[a == 1.] = 1.
        mass = x*self.mass
        base = a[:, None]*self.mass
        gap = mass-base
        margin = self._cuts(gap).min(axis=1)
        err = np.maximum(abs(gap.sum(1)), abs(mass-chosen).sum(1))
        paid = self.charges(mass)
        orig = self.charges(base)
        delta = 1.e-9*self.total
        tol = delta*max(1., float(np.max(abs(self.cost))))
        if (np.any(margin < -delta) or np.any(err > delta) or np.any(paid-orig > tol)
                or np.any(abs(expense-paid) > tol)
                or not np.isfinite([paid, orig, expense, margin, err]).all()):
            raise ArithmeticError("Order, total, prefix, or objective verification failed")
        return Solution(x, paid, orig, margin, err)

    def projection(self):
        """For a chain, integrate the squared residual of the projected marginal CDFs."""
        if self.mask is not None:
            raise ValueError("The fast projection integral assumes a chain")
        z, ids = np.unique(self.cost, return_inverse=True)
        cdf = np.zeros((len(z), self.n))
        np.add.at(cdf, (ids, self.g), self.length)
        np.cumsum(cdf, axis=0, out=cdf)
        cdf /= self.mass
        fitted = np.stack([isotonic_regression(f, weights=self.mass).x for f in cdf])
        if (np.any(np.diff(fitted, axis=0) < -1.e-10)
                or np.max(abs(np.sum((cdf-fitted)*self.mass, axis=1))) > 1.e-10*self.total):
            raise ArithmeticError("Invalid fitted CDF")
        area = .5*np.sum(np.diff(z)*np.sum(np.square(cdf-fitted)[:-1]*self.mass, axis=1))
        return z, cdf, fitted, float(area)


def empirical(group, weight, target, edges=None):
    """Weighted absolute loss |fraction - target| on the interval [0,1]."""
    g, w, y = np.asarray(group), np.asarray(weight, float), np.asarray(target, float)
    if (w.ndim != 1 or not w.size or g.shape != w.shape or y.shape != w.shape
            or not np.isfinite([w, y]).all() or w.min() <= 0. or not np.isfinite(w.sum())
            or g.dtype.kind not in "iu" or g.min() != 0 or g.max() >= len(w)
            or int(g.max())+1 != len(np.unique(g))):
        raise ValueError("Positive weights and contiguous groups required")
    groups, lengths, costs = [], [], []
    for i in range(int(g.max())+1):
        sel = g == i
        x, idx = np.unique(np.r_[0., np.clip(y[sel], 0., 1.), 1.], return_inverse=True)
        mass = np.bincount(idx[1:-1], weights=w[sel], minlength=len(x))
        total = mass.sum()
        rate = np.cumsum(mass)[:-1]/total
        groups.extend([i]*(len(x)-1))
        lengths.extend(total*np.diff(x))
        costs.extend(np.clip(2.*rate-1., -1., 1.))
    return Curve(groups, lengths, costs, edges)


def fit(r, u, y, weights, group, edges=None):
    """The caller chooses groups with positive movement and handles immobile rows."""
    r, u, y, w = (np.asarray(z, float) for z in (r, u, y, weights))
    if (r.ndim != 1 or any(z.shape != r.shape for z in (u, y, w))
            or not np.isfinite([r, u, y, w]).all() or np.any(u <= r)):
        raise ValueError("Use a nonempty upward interval on every active row")
    d = u-r
    return empirical(group, w*d, (np.clip(y, r, u)-r)/d, edges)
