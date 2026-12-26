"""P126. Robust fractional decisions with an uncertain assignment inside each group.

Enumerate upper sets on a small partial order. For larger orders the equivalent
cut representation is given in the accompanying note. All weights below are
measured in units of available upward movement.
"""
from dataclasses import dataclass

import numpy as np


class Order:
    def __init__(self, n, edges=(), limit=8192):
        if not 1 <= n <= 62:
            raise ValueError("Expected a small nonempty order")
        reach = np.eye(n, dtype=bool)
        for i, j in edges:
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError("Bad order edge")
            reach[i, j] = True
        for k in range(n):
            reach |= reach[:, k, None] & reach[None, k, :]
        self.n = n
        self.bits = np.int64(1) << np.arange(n)
        self.reach = reach
        # Every upper set is a union of principal upper sets.
        codes = {0}
        for mask in reach @ self.bits:
            codes |= {k | int(mask) for k in codes}
            if len(codes) > limit:
                raise ValueError("Order too large for enumeration")
        self.codes = np.array(sorted(codes), np.int64)
        self.top = (self.codes[:, None] & self.bits) != 0

    def index(self, codes):
        ids = np.searchsorted(self.codes, codes)
        if np.any(ids == len(self.codes)) or not np.array_equal(self.codes[ids], codes):
            raise ValueError("Not a valid upper set")
        return ids

    def check(self, g):
        g = np.asarray(g, float)
        if (g.shape != (self.n,) or not np.isfinite(g).all() or np.any((g < 0.) | (g > 1.))
                or np.any((g[:, None] > g[None, :]) & self.reach)):
            raise ValueError("Invalid monotone fraction")
        return g


def vectors(cell, group, mass, b, high, order):
    cell, group = map(np.asarray, (cell, group))
    mass, b = [np.asarray(z, float) for z in (mass, b)]
    high = np.asarray(high)
    if (mass.ndim != 1 or not mass.size or
            any(z.shape != mass.shape for z in (cell, group, b, high))
            or cell.dtype.kind not in "iu" or group.dtype.kind not in "iu" or high.dtype != bool
            or not np.isfinite([mass, b]).all() or (mass <= 0.).any() or not np.isfinite(mass.sum())
            or np.any((b < 0.) | (b > 1.) | (high & (b != 1.)))
            or (cell < 0).any() or (cell >= order.n).any()):
        raise ValueError("Inconsistent moving sample")
    return cell, np.unique(group, return_inverse=True)[1], mass/mass.sum(), b, high


def sample(r, u, y, t, weight):
    """Return the movement mask and the unnormalized measure on clipped residuals."""
    r, u, y, weight = [np.asarray(z, float) for z in (r, u, y, weight)]
    if (r.ndim != 1 or not r.size or any(z.shape != r.shape for z in (u, y, weight))
            or not np.isfinite([r, u, y, weight]).all() or np.any(weight <= 0.)
            or not np.isfinite(t) or np.any((r > u) | (u > np.maximum(t, r)))):
        raise ValueError("Invalid training opportunities")
    active = u > r
    d = (u-r)[active]
    b = (np.clip(y[active], r[active], u[active])-r[active])/d
    return active, weight[active]*d, b, y[active] >= t


@dataclass(frozen=True)
class Point:
    g: np.ndarray
    ordinary: float
    high: float


@dataclass(frozen=True)
class Solution:
    point: Point
    accuracy: Point
    lower: float
    upper: float
    iterations: int
    status: str


class Frontier:
    """Evaluate every threshold at the observed knots of the response b."""
    def __init__(self, order, cell, group, mass, b, high, uncertainty):
        if not 0. <= uncertainty <= 1.:
            raise ValueError("Require a fraction in [0,1]")
        self.order = order
        z, k, m, b, h = vectors(cell, group, mass, b, high, order)
        top = order.top.astype(float).T
        self.level = np.unique(np.r_[0., b, 1.])
        self.width = np.diff(self.level)
        row = np.searchsorted(self.level, b)
        size = len(self.level)

        def totals(a, n):
            s = np.bincount(row*n+a, m, minlength=size*n).reshape(size, n)
            return s.sum(axis=0), np.cumsum(s, axis=0)[:-1]

        weights, paired_low = totals(z, order.n)
        movable = np.dot(weights, top)
        firm_high = np.dot(np.bincount(z[h], m[h], minlength=order.n), top)
        firm = movable[None, :]-2.*np.dot(paired_low, top)
        bags = int(k.max())+1
        _, low = totals(k, bags)
        threshold = np.bincount(k[~h], m[~h], minlength=bags)
        allocation = np.bincount(k*order.n+z, m, minlength=bags*order.n).reshape(bags, order.n)
        capacity = np.dot(allocation, top)
        success = np.zeros_like(firm)
        for j in range(bags):
            success += np.maximum(0., capacity[j, None, :]-low[:, j, None])
        loose = 2.*success-movable
        loose_high = np.maximum(0., capacity-threshold[:, None]).sum(axis=0)
        self.maximum = float(m[h].sum())
        self.ordinary = (1.-uncertainty)*firm+uncertainty*loose
        self.high = np.clip((1.-uncertainty)*firm_high+uncertainty*loose_high, 0., self.maximum)
        self.ordinary[:, 0], self.high[0], self.high[-1] = 0., 0., self.maximum
        self.integral = np.vstack((np.zeros(len(movable)),
                                   np.cumsum(self.width[:, None]*self.ordinary, axis=0)))

    def value(self, g):
        g = self.order.check(g)
        cuts = np.unique(np.r_[0., g, 1.])
        mask = g[None, :] >= cuts[1:, None]
        index = self.order.index(mask @ self.order.bits)

        def at(t):
            row = np.searchsorted(self.level, t, side="right")-1
            row = np.minimum(row, len(self.width)-1)
            return self.integral[row, index]+(t-self.level[row])*self.ordinary[row, index]

        return Point(g.copy(), float(np.sum(at(cuts[1:])-at(cuts[:-1]))),
                     float(np.dot(np.diff(cuts), self.high[index])))

    def support(self, a, b, largest=True):
        """Maximize a*ordinary+b*high, using the nested threshold sets."""
        if a < 0. or b < 0. or not 0. < a+b < np.inf:
            raise ValueError("Require nonnegative weights with positive total")
        x, y = a/(a+b), b/(a+b)
        score = x*self.ordinary+y*self.high
        bound = score.max(axis=1)
        # Ties form a lattice. Union/intersection handles roundoff in the set scores.
        tied = score >= bound[:, None]-4.e-14
        codes = self.order.codes
        if largest:
            pick = np.bitwise_or.reduce(tied*codes, axis=1)
            pick = np.bitwise_or.accumulate(pick[::-1])[::-1]
        else:
            pick = np.bitwise_and.reduce(np.where(tied, codes, codes[-1]), axis=1)
            pick = np.bitwise_and.accumulate(pick)
        idx = self.order.index(pick)
        # The last active interval determines each cutoff exactly, even for ties.
        g = self.level[self.order.top[idx].sum(axis=0)]
        ans = self.value(g)
        ub = float(np.dot(self.width, bound))
        if abs(ub-x*ans.ordinary-y*ans.high) > 1.e-10:
            raise ArithmeticError("Threshold witness did not meet its bound")
        return ans, (a+b)*ub

    def fit(self, tol=1.e-8, limit=64):
        """Maximize the smaller of two fractions of robust attainable improvement."""
        if not 0. < tol < 1. or not isinstance(limit, int) or limit < 1:
            raise ValueError("Invalid stopping rule")
        first, optimum = self.support(1., 0.)
        zero = self.value(np.zeros(self.order.n))
        if optimum <= 1.e-10:
            return Solution(zero, first, 0., 1., 0, "no_ordinary")
        if self.maximum <= 1.e-10:
            return Solution(first, first, 0., 1., 0, "no_high")
        # Both denominators are the threshold optima, up to floating arithmetic.
        def normalized(p):
            return p.ordinary/optimum, p.high/self.maximum

        left, right = first, self.value(np.ones(self.order.n))
        chosen = left
        lo, hi = max(0., min(normalized(left))), 1.
        if lo == 0.:
            chosen = zero
        steps = 0
        for steps in range(1, limit+1):
            a, b = normalized(left)
            c, d = normalized(right)
            if a-b <= 0. or d-c <= 0. or d-b <= 0. or a-c <= 0.:
                break
            mix = (d-c)/((a-b)+(d-c))
            g = np.clip(mix*left.g+(1.-mix)*right.g, 0., 1.)
            middle = self.value(g)
            gain = min(normalized(middle))
            if gain > lo:
                chosen, lo = middle, gain
            w = (d-b)/((d-b)+(a-c))
            winner, ceiling = self.support(w/optimum, (1.-w)/self.maximum)
            hi = min(hi, ceiling)
            u, v = normalized(winner)
            if min(u, v) > lo:
                chosen, lo = winner, min(u, v)
            if hi-lo <= tol:
                break
            if u > v:
                left = winner
            else:
                right = winner
        if hi < lo-2.e-8:
            raise ArithmeticError("Invalid improvement bracket")
        return Solution(chosen, first, lo, max(lo, hi), steps, "fit")
