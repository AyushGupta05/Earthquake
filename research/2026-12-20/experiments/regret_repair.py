"""P237. Minimize the worst relative cost of ordering an entire report menu."""
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from experiments.regret_order import Curve


def top(n, k):
    """Rows of the polyhedral norm for a small sum of largest regrets."""
    if (not all(isinstance(v, (int, np.integer)) for v in (n, k))
            or not 1 <= k <= n or math.comb(n, k)*n > 2_000_000):
        raise ValueError("Expected a small top-k problem")
    z = np.zeros((math.comb(n, k), n))
    for j, group in enumerate(combinations(range(n), k)):
        z[j, list(group)] = 1.
    return z


def factor(n, k):
    if not 1 <= k <= n:
        raise ValueError("Need 1 <= k <= n")
    d = min(n-k, k-1)
    return 1.+d/(k+1.+2.*math.sqrt(k*(d+1)))


def _value(y, cost, row, x):
    j = np.searchsorted(y, x, side="right").clip(1, len(y)-1)-1
    t = ((x-y[j])/(y[j+1]-y[j]))[:, None]
    return np.max((1.-t)*cost[row, :, j]+t*cost[row, :, j+1], axis=1)


def _segment_offset(left, right):
    # On a single segment the maximum of the increasing lines first
    # overtakes all decreasing lines at min_i max_j of crossing times.
    slope = right-left
    x = np.ones(len(left))
    for i in range(left.shape[1]):
        keep = slope[:, i] >= 0.
        if not keep.any():
            continue
        s = slope[keep]
        v = left[keep]
        delta = np.zeros_like(v)
        np.divide(v-v[:, i:i+1], s[:, i:i+1]-s, out=delta, where=s < 0.)
        x[keep] = np.minimum(x[keep], np.maximum(0., delta.max(axis=1)))
    return x


def separate(y, cost):
    """Leftmost independent solutions. Only segments by a best knot can improve it."""
    idx = cost.max(axis=1).argmin(axis=1)
    row = np.arange(len(cost))
    best = cost[row, :, idx].max(axis=1)
    answer = y[idx].copy()
    for j in (np.maximum(0, idx-1), np.minimum(len(y)-2, idx)):
        r = _segment_offset(cost[row, :, j], cost[row, :, j+1])
        candidate = np.where(r == 1., y[j+1], y[j]+r*(y[j+1]-y[j]))
        alt = _value(y, cost, row, candidate)
        use = (alt < best) | ((alt == best) & (candidate < answer))
        answer[use], best[use] = candidate[use], alt[use]
    return answer, best


@dataclass
class Solution:
    points: np.ndarray
    cost: np.ndarray
    independent: np.ndarray
    minimum: np.ndarray
    ordered: np.ndarray

    def price(self, action):
        x = np.asarray(action, float)
        y = self.points
        if (x.shape != self.ordered.shape or not np.isfinite(x).all()
                or np.any((x < y[0]) | (x > y[-1]))):
            raise ValueError("Expected one valid report per price")
        v = _value(y, self.cost, np.arange(len(x)), x)
        return np.divide(v, self.minimum, out=np.where(v == 0., 1., np.inf),
                         where=self.minimum > 0.)

    @property
    def ratio(self):
        return max(1., self.price(self.ordered).max())


def solve_envelope(labels, envelope):
    """Each price has a maximum of convex nonnegative piecewise-linear costs.

    envelope[price, group, knot] has linear interpolation within each group.
    """
    y = np.asarray(labels, float)
    c = np.asarray(envelope, float)
    if (y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all()
            or (np.diff(y) <= 0.).any() or c.ndim != 3 or min(c.shape) < 1
            or c.shape[2] != len(y) or not np.isfinite(c).all() or (c < 0.).any()):
        raise ValueError("Invalid price by group by knot array")
    slopes = np.diff(c, axis=2)/np.diff(y)
    tol = 1.e-9*np.maximum(1., abs(slopes).max(axis=2, keepdims=True))
    if np.any(np.diff(slopes, axis=2) < -tol):
        raise ValueError("Expected convex costs in each group")
    opt, base = separate(y, c)
    lower = opt.copy()
    i, j = np.nonzero(np.triu(opt[:, None] > opt[None, :], k=1))
    if len(i):
        left, right = opt[j].copy(), opt[i].copy()
        zero_i, zero_j = base[i] == 0., base[j] == 0.
        # Exact-zero requirements use the nearest point in the zero interval.
        if zero_j.any():
            last = len(y)-1-(c.max(axis=1)[:, ::-1] == 0.).argmax(axis=1)
            right[zero_j] = np.minimum(right[zero_j], y[last[j[zero_j]]])
            if np.any(right[zero_i] < opt[i[zero_i]]):
                raise ValueError("Conflicting zero minima admit no finite factor")
        positive = ~(zero_i | zero_j)
        if positive.any():
            a, b = i[positive], j[positive]
            lo, hi = left[positive], right[positive]
            for _ in range(56):
                x = .5*lo+.5*hi
                above = (_value(y, c, a, x)/base[a] > _value(y, c, b, x)/base[b])
                lo[above] = x[above]
                hi[~above] = x[~above]
            right[positive] = .5*lo+.5*hi
        # Each i can attain all its pair factors at the respective common
        # reports. Take its smallest one, then close upwards in price.
        np.minimum.at(lower, i, right)
    ordered = np.maximum.accumulate(lower)
    out = Solution(y, c, opt, base, ordered)
    if not np.isfinite(out.ratio):
        raise ArithmeticError("Cannot resolve a finite relative price")
    return out


def solve(labels, laws, weights, rows, tau=.5, alpha=0., scale=None):
    """Aggregate regrets by max_g sum_i rows[g,i] * regret[i]."""
    w = np.asarray(weights, float)
    groups = np.asarray(rows, float)
    p = np.asarray(laws, float)
    if (w.ndim != 2 or not len(w) or p.ndim != 2 or groups.ndim != 2
            or not len(groups) or groups.shape[1] != len(p) or (groups < 0.).any()
            or not np.isfinite(groups).all() or np.any(groups.max(axis=0) <= 0.)):
        raise ValueError("Expected a price menu and nonnegative norm rows")
    cost = [np.einsum("gn,nm->gm", groups,
                      Curve.build(labels, p, u, tau, alpha, scale).regret) for u in w]
    return solve_envelope(labels, cost)
