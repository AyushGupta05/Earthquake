"""P234. Quantile decisions under a power norm of distribution regrets."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


def _grid(points, tau):
    y = np.asarray(points, float)
    if (y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all() or
            np.any(np.diff(y) <= 0.) or not 0. < tau < 1.):
        raise ValueError("Need strictly increasing labels and an interior quantile")
    return y


def _positive(values, size):
    x = np.asarray(values, float)
    if x.shape != (size,) or not np.isfinite(x).all() or np.any(x <= 0.):
        raise ValueError("Expected finite positive vector")
    return x


@dataclass
class Curve:
    x: np.ndarray
    slope: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def build(cls, points, probability, price, tau=.5, alpha=0., scale=None):
        """One law per row. Scaling can implement unequal scenario weights."""
        y = _grid(points, tau)
        p = np.asarray(probability, float)
        if (p.ndim != 2 or p.shape[1] != len(y) or not len(p) or
                not np.isfinite(p).all() or np.any(p < 0.) or np.any(p.sum(axis=1) <= 0.)
                or not np.isfinite(alpha)):
            raise ValueError("Missing scenario law or normalization")
        c = np.ones(len(p)) if scale is None else _positive(scale, len(p))
        q = p/p.sum(axis=1, keepdims=True)*_positive(price, len(y))
        z = q.sum(axis=1, keepdims=True)
        d = np.cumsum(q, axis=1)[:, :-1]-tau*z
        # Avoid spurious changes of side at a flat interval.
        d[abs(d) <= 8.*np.finfo(float).eps*z] = 0.
        slope = d*z**(-alpha)*c[:, None]
        if not np.isfinite(slope).all():
            raise ArithmeticError("Unrepresentable weighted slope")
        step = slope*np.diff(y)
        left = np.column_stack((np.zeros(len(p)), np.cumsum(step.clip(min=0.), axis=1)))
        right = np.column_stack((np.cumsum((-step[:, ::-1]).clip(min=0.), axis=1)[:, ::-1],
                                 np.zeros(len(p))))
        return cls(y, slope, left, right)

    @property
    def regret(self):
        return self.left+self.right

    def costs(self, point):
        if not self.x[0] <= point <= self.x[-1]:
            raise ValueError("Decision outside outcome interval")
        j = np.searchsorted(self.x, point, side="right").clip(1, len(self.x)-1)-1
        r = (point-self.x[j])/(self.x[j+1]-self.x[j])
        a = self.regret
        return (1.-r)*a[:, j]+r*a[:, j+1]

    def worst(self):
        """Return both endpoints of the minimax regret solution interval."""
        a = self.left.max(axis=0)-self.right.max(axis=0)
        l = int(np.flatnonzero(a >= 0.)[0])
        u = int(np.flatnonzero(a <= 0.)[-1])
        if l <= u:
            return self.x[l], self.x[u]
        def gap(s):
            return (np.max((1.-s)*self.left[:, u]+s*self.left[:, l])
                    - np.max((1.-s)*self.right[:, u]+s*self.right[:, l]))
        t = brentq(gap, 0., 1., xtol=1.e-15)
        y = (1.-t)*self.x[u]+t*self.x[l]
        return y, y

    def optimal(self, power):
        """Find roots of the two one-sided derivative functions."""
        if power == np.inf:
            return self.worst()
        if not np.isfinite(power) or power < 1.:
            raise ValueError("Need a power at least one")
        z = self.regret
        def derivative(r, d):
            # Common positive scaling avoids taking high powers of large values.
            m = np.max(r, axis=0)
            return np.sum(d*(r/np.where(m > 0., m, 1.))**(power-1.), axis=0)
        lo = derivative(z[:, :-1], self.slope)
        hi = derivative(z[:, 1:], self.slope)
        def root(j):
            def part(s):
                r = (1.-s)*z[:, j]+s*z[:, j+1]
                return derivative(r, self.slope[:, j])
            # The derivative without normalization is continuous. In a cell
            # with a strict interior root the maximum regret is positive.
            t = brentq(part, 0., 1., xtol=1.e-15)
            return (1.-t)*self.x[j]+t*self.x[j+1]
        c = np.flatnonzero(hi >= 0.)
        d = np.flatnonzero(lo <= 0.)
        if not len(c):
            return self.x[-1], self.x[-1]
        if not len(d):
            return self.x[0], self.x[0]
        i, j = int(c[0]), int(d[-1])
        if lo[i] < 0. < hi[i]:
            y = root(i)
            return y, y
        return self.x[i+(lo[i] < 0.)], self.x[j+(hi[j] <= 0.)]


def proxy(actions, weights, tau=.5):
    """Mass at distinct reports, implementing all actions as weighted quantiles.

    weights[i, j] evaluates the i-th price at the j-th distinct report.
    Uses adjacent geometric means, then solves the normalized cut equations.
    """
    x, w = np.asarray(actions, float), np.asarray(weights, float)
    y = np.unique(x)
    if (x.ndim != 1 or not len(x) or not np.isfinite(x).all() or
            np.any(np.diff(x) < 0.) or not 0. < tau < 1. or w.shape != (len(x), len(y))
            or (w <= 0.).any() or not np.isfinite(w).all()):
        raise ValueError("Expected ordered reports and aligned positive costs")
    logw = np.log(w)
    if (np.diff(np.diff(logw, axis=0), axis=1) < -1.e-12).any():
        raise ValueError("Cost ratios must be nondecreasing in the label")
    if len(y) == 1:
        return np.ones(1)
    edge = np.flatnonzero(np.diff(x) > 0.)
    cuts = .5*(logw[edge]+logw[edge+1])
    b = np.exp(cuts-cuts.max(axis=1, keepdims=True))
    signs = (np.arange(len(y))[None, :] <= np.arange(len(y)-1)[:, None])-tau
    system = np.vstack((b*signs, np.ones(len(y))))
    target = np.r_[np.zeros(len(y)-1), 1.]
    m = np.linalg.solve(system, target)
    if not np.isfinite(m).all() or np.min(m) < -1.e-10:
        raise ArithmeticError("Negative or nonfinite proxy masses")
    m = m.clip(min=0.)
    m /= m.sum()
    prior = w*m
    c = prior.sum(axis=1)
    a = np.sum(prior*(y < x[:, None]), axis=1)
    d = np.sum(prior*(y <= x[:, None]), axis=1)
    if (not np.isfinite(c).all() or np.any(c <= 0.) or
            np.max(np.maximum(a/c-tau, tau-d/c)) > 1.e-10):
        raise ArithmeticError("Weighted quantile equations failed")
    return m
