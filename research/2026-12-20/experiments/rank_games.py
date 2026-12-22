"""P209. Common uncertain ranks, different signal-specific quantile maps."""
from collections import deque
from dataclasses import dataclass

import numpy as np


def vector(x, n):
    a = np.asarray(x, float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Expected one finite entry per signal or gap")
    return a


def probabilities(x, n):
    a = vector(np.broadcast_to(np.asarray(x, float), (n,)), n)
    if np.any((a < 0.) | (a > 1.)):
        raise ValueError("Expected probabilities in [0,1]")
    return a


def grid(knots):
    q = np.asarray(knots, float)
    if (q.ndim != 2 or not q.size or q.shape[1] < 2
            or not np.isfinite(q).all() or (q[:, 1:] < q[:, :-1]).any()):
        raise ValueError("Expected sorted rank values per row")
    return q


@dataclass
class Band:
    """Bounds on the CDF at each rank except the last."""
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        n = np.size(self.lower)
        if not n:
            raise ValueError("Expected CDF bounds")
        self.lower = probabilities(vector(self.lower, n), n)
        self.upper = probabilities(vector(self.upper, n), n)
        if (np.any(self.lower > self.upper) or (np.diff(self.lower) < 0.).any()
                or (np.diff(self.upper) < 0.).any()):
            raise ValueError("Inconsistent CDF bounds")

    @classmethod
    def unrestricted(cls, gaps):
        return cls(np.zeros(gaps), np.ones(gaps))

    @property
    def signs(self):
        return 1.-2.*self.upper, 1.-2.*self.lower

    def intervals(self):
        """Decompose every admissible CDF into choices of rank on intervals.

        The output contains at most twice the number of ranks. A quantile
        between consecutive knots can be any index between start and stop.
        """
        l = np.r_[self.lower, 1.]
        u = np.r_[self.upper, 1.]
        mass, start, stop = [], [], []
        begin = end = 0
        left = 0.
        while left < 1.:
            while u[begin] <= left:
                begin += 1
            while l[end] <= left:
                end += 1
            right = min(u[begin], l[end])
            mass.append(right-left)
            start.append(begin)
            stop.append(end)
            left = right
        return np.asarray(mass), np.asarray(start), np.asarray(stop)


def events(c, e):
    """Switch points for decreasing and increasing a benchmark.

    +/-2 lies outside every feasible sign. When |c| >= 1 we always choose
    the corresponding physical endpoint, including at equality.
    """
    s = np.divide(c-e, 1.-e, out=np.full(c.shape, -2.), where=e < 1.)
    r = np.divide(c+e, 1.-e, out=np.full(c.shape, 2.), where=e < 1.)
    return (np.where(c >= 1., 2., np.maximum(s, -2.)),
            np.where(c <= -1., -2., np.minimum(r, 2.)))


def parts(q, a):
    total = np.diff(q, axis=1)
    donor = np.minimum(np.maximum(a[:, None]-q[:, :-1], 0.), total)
    return donor, total-donor


def estimate(q, a, s, r, v, mix):
    d, h = parts(q, a)
    below = (s[:, None] > v)+(s[:, None] == v)*(1.-mix)
    above = (r[:, None] < v)+(r[:, None] == v)*mix
    x = a+np.sum(above*h-below*d, axis=1)
    x = np.where(s == 2., q[:, 0], np.where(r == -2., q[:, -1], x))
    return x.clip(q[:, 0], q[:, -1])


@dataclass
class Rule:
    sign: np.ndarray
    mix: np.ndarray

    def __post_init__(self):
        k = np.size(self.sign)
        self.sign = vector(self.sign, k)
        self.mix = probabilities(self.mix, k)
        if (not k or np.any(np.abs(self.sign) > 1.) or np.any(np.diff(self.sign) > 0.)):
            raise ValueError("Invalid rank signs")

    @property
    def law(self):
        return -.5*np.diff(np.r_[1., self.sign, -1.])

    def predict(self, knots, anchor, score, private=0.):
        q = grid(knots)
        n = len(q)
        if q.shape[1] != 1+len(self.sign):
            raise ValueError("Changed number of ranks")
        a = vector(anchor, n).clip(q[:, 0], q[:, -1])
        s, r = events(vector(score, n), probabilities(private, n))
        return estimate(q, a, s, r, self.sign, self.mix)


@dataclass
class Problem:
    knots: np.ndarray
    anchor: np.ndarray
    mass: np.ndarray
    score: np.ndarray
    private: np.ndarray
    band: Band

    def __post_init__(self):
        q = self.knots = grid(self.knots)
        n = len(q)
        self.anchor = vector(self.anchor, n)
        self.mass = vector(self.mass, n)
        self.score = vector(self.score, n)
        self.private = probabilities(self.private, n)
        if (q.shape[1] != 1+len(self.band.lower) or np.any(self.mass <= 0.)
                or not np.isfinite(self.mass.sum()) or np.any(self.anchor < q[:, 0])
                or np.any(self.anchor > q[:, -1])):
            raise ValueError("Invalid anchors, weights or CDF band")

    def gains(self, point):
        """Value at each pure rank, including private and linear contributions."""
        x = vector(point, len(self.anchor))
        q, a, b = self.knots, self.anchor, self.mass
        if np.any((x < q[:, 0]) | (x > q[:, -1])):
            raise ValueError("Action outside a grid")
        constant = np.sum(b*(self.score*(a-x)-self.private*abs(a-x)))
        rows = abs(a[:, None]-q)-abs(x[:, None]-q)
        return constant+np.einsum("i,ij->j", b*(1.-self.private), rows)

    def worst(self, point):
        gain = self.gains(point)
        weight, start, stop = self.band.intervals()
        # Endpoints of these windows are nondecreasing, so a sliding
        # minimum needs at most one insertion and one removal per rank.
        active = deque()
        value, j = 0., 0
        for w, l, r in zip(weight, start, stop):
            while j <= r:
                while active and gain[active[-1]] >= gain[j]:
                    active.pop()
                active.append(j)
                j += 1
            while active[0] < l:
                active.popleft()
            value += w*gain[active[0]]
        return value


def isotonic(q, a, weight, s, r, lo, hi):
    """Leftmost minimizer of each block. Sort the 2n breakpoints only once.

    Collapsed contributions telescope over *physical distance*, including
    the split of a single gap by an interior anchor.
    """
    keys = np.r_[s, r]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    qt = np.ascontiguousarray(q.T)
    k = len(lo)
    blocks = []
    independent = np.zeros(k)

    def best(left, right):
        low, high = lo[left], hi[right-1]
        if low > high:
            raise ArithmeticError("Nonintersecting isotonic block")
        if low == high:
            return low
        base, end = qt[left], qt[right]
        middle = a.clip(base, end)
        lower, upper = weight*(middle-base), weight*(end-middle)
        mass = lower.sum()
        if mass == 0.:
            return low
        if upper.sum() == 0.:
            # With only downward moves, the first optimum is at the last
            # active donor breakpoint (or the closest permitted value).
            return np.clip(s[lower > 0.].max(), low, high)
        jump = np.r_[lower, upper][order]
        index = np.searchsorted(np.cumsum(jump), mass)
        return np.clip(keys[min(index, len(keys)-1)], low, high)

    for i in range(k):
        left = i
        value = independent[i] = best(i, i+1)
        while blocks and blocks[-1][2] < value:
            left, _, _ = blocks.pop()
            value = best(left, i+1)
        blocks.append((left, i+1, value))
    sign = np.zeros(k)
    for left, right, value in blocks:
        sign[left:right] = value
    return sign, independent


def balances(sign, lower, upper, left, right, tolerance):
    """Recover the tied choices from the KKT conditions.

    On every constant block, adjusted subgradients must have nonnegative
    prefix sums and total zero. Track the exact interval of attainable sums,
    then choose one path backwards. A normal to a box can absorb excess.
    """
    mix = np.zeros(len(sign))
    start = 0
    for stop in np.r_[np.flatnonzero(np.diff(sign))+1, len(sign)]:
        feasible = [(0., 0.)]
        options = []
        for j in range(start, stop):
            l = -np.inf if sign[j] == lower[j] else left[j]
            r = np.inf if sign[j] == upper[j] else right[j]
            lo = max(0., feasible[-1][0]+l)
            hi = feasible[-1][1]+r
            if hi < lo-tolerance:
                raise ArithmeticError("Infeasible prefix at a rank tie")
            feasible.append((lo, max(lo, hi)))
            options.append((l, r))
        if feasible[-1][0] > tolerance:
            raise ArithmeticError("Cannot balance rank ties")
        target = 0.
        for j in range(stop-1, start-1, -1):
            l, r = options[j-start]
            a, b = feasible[j-start]
            before = max(a, target-r)
            if before > min(b, target-l)+tolerance:
                raise ArithmeticError("Cannot recover a balanced choice")
            width = right[j]-left[j]
            if width > 0.:
                mix[j] = np.clip((target-before-left[j])/width, 0., 1.)
            target = min(before, b)
        start = stop
    return mix


@dataclass
class Solution:
    rule: Rule
    point: np.ndarray
    value: float
    independent: float
    discrepancy: float


def solve(problem):
    p = problem
    lo, hi = p.band.signs
    q, a, b, c, e = p.knots, p.anchor, p.mass, p.score, p.private
    w = b*(1.-e)
    s, r = events(c, e)
    v, independent = isotonic(q, a, w, s, r, lo, hi)
    d, h = parts(q, a)
    down, up = w[:, None]*d, w[:, None]*h
    left = np.sum(up*(r[:, None] < v)-down*(s[:, None] >= v), axis=0)
    right = np.sum(up*(r[:, None] <= v)-down*(s[:, None] > v), axis=0)
    scale = float(np.sum(b*(q[:, -1]-q[:, 0])))
    tol = max(1.e-14, 2.e-9*scale)
    mix = balances(v, lo, hi, left, right, tol)
    rule = Rule(v, mix)
    point = estimate(q, a, s, r, v, mix)

    def value(sign):
        gap = (b*c)[:, None]-w[:, None]*sign
        cost = (b*e)[:, None]
        return np.sum(d*(gap-cost).clip(min=0.)+h*(-gap-cost).clip(min=0.))

    actual = value(v)
    free = value(independent)
    gains = p.gains(point)
    witness = np.sum(rule.law*gains)
    attained = p.worst(point)
    discrepancy = np.ptp([actual, witness, attained])
    if not np.isfinite([actual, free, discrepancy, tol]).all():
        raise ArithmeticError("Nonfinite rank support")
    if discrepancy > 5.*tol or free > actual+5.*tol:
        raise ArithmeticError("Failed rank saddle verification")
    return Solution(rule, point, float(actual), float(free), float(discrepancy))
