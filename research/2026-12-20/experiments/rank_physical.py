"""P212. An inductive optimizer with common physical labels in a class."""
from dataclasses import dataclass

import numpy as np

from experiments.interval_transfer import scan
from experiments.rank_games import events, probabilities, vector


def ranges(begin, end, weight, size):
    """Sum contributions of intervals [begin, end) on an ordered grid."""
    use = begin < end
    start = np.bincount(begin[use], weights=weight[use], minlength=size+1)
    stop = np.bincount(end[use], weights=weight[use], minlength=size+1)
    return np.cumsum(start[:-1]-stop[:-1])


@dataclass
class Physical:
    knots: np.ndarray
    negative: np.ndarray
    areas: np.ndarray

    def predict(self, anchor, score, private=0.):
        """Threshold integration with an O(log n) lookup per signal."""
        a = vector(anchor, np.size(anchor)).clip(self.knots[0], self.knots[-1])
        c = vector(score, len(a))
        e = probabilities(private, len(a))
        s, r = events(c, e)
        prefix = np.interp(a, self.knots, self.areas)
        # Below the reference move down on (v < s), by 1-alpha at v == s.
        left = np.searchsorted(self.negative, -s)
        right = np.searchsorted(self.negative, -s, side="right")
        partial = np.minimum(prefix, self.areas[right])-np.minimum(prefix, self.areas[left])
        down = (a-self.knots[left]).clip(min=0.)-partial
        # Above the reference move up on (v > r), by alpha at v == r.
        left = np.searchsorted(self.negative, -r)
        right = np.searchsorted(self.negative, -r, side="right")
        partial = np.maximum(prefix, self.areas[right])-np.maximum(prefix, self.areas[left])
        up = (self.knots[left]-a).clip(min=0.)+partial
        return np.where(c >= 1., self.knots[0], np.where(c <= -1., self.knots[-1],
                        (a+up-down).clip(self.knots[0], self.knots[-1])))


def recover(curve, anchor, mass, score, private):
    """Convert a P205 sweep into an exact fitted rule on continuous labels."""
    n = np.size(anchor)
    a = vector(anchor, n).clip(curve.lo, curve.hi)
    b = vector(mass, n)
    c = vector(score, n)
    e = probabilities(private, n)
    if not n or (b <= 0.).any() or not np.isfinite(b.sum()):
        raise ValueError("Invalid signal weights")
    # The binary game is constant between anchors. Query it at midpoints
    # to avoid extra gaps from roundoff during native rescaling of the cuts.
    knots = np.unique(np.r_[curve.lo, a, curve.hi])
    center = knots[:-1]+.5*np.diff(knots)
    index = np.searchsorted(-curve.cuts, -center)
    v = np.r_[-1., curve.levels, 1.][index]
    if np.any(np.diff(v) > 0.):
        raise ArithmeticError("Unordered conditional signs")
    h = len(v)
    w = b*(1.-e)
    s, r = events(c, e)
    edge = np.searchsorted(knots, a)

    def derivative(side):
        give = np.searchsorted(-v, -s, side=side)
        take = np.searchsorted(-v, -r, side=side)
        return ranges(edge, take, w, h)-ranges(give, edge, w, h)

    lower, upper = derivative("left"), derivative("right")
    diff = upper-lower
    alpha = np.divide(-lower, diff, out=np.full(h, .5), where=diff > 0.).clip(0., 1.)
    slope = lower+alpha*diff
    violation = np.maximum(np.where(v > -1., slope, 0.), np.where(v < 1., -slope, 0.))
    # Consecutive floating-point anchors need not admit a representable
    # interior point. Bound their contribution using the actual gap width.
    if np.sum(violation*np.diff(knots)) > 1.e-8*b.sum()*(curve.hi-curve.lo):
        raise ArithmeticError("Inconsistent binary derivative")
    return Physical(knots, -v, np.r_[0., np.cumsum(alpha*np.diff(knots))])


def gain(point, anchor, mass, score, private):
    """Worst relative improvement under a common law plus private mass."""
    n = np.size(anchor)
    a, b, c, x = (vector(z, n) for z in (anchor, mass, score, point))
    e = probabilities(private, n)
    if not n or np.any(b <= 0.) or not np.isfinite(b.sum()):
        raise ValueError("Invalid gain weights")
    fixed = np.sum(b*(c*(a-x)-e*abs(a-x)))
    w = b*(1.-e)
    value = np.sum(w*(a-x))
    atoms = np.r_[a, x]
    order = np.argsort(atoms, kind="stable")
    slope = np.cumsum(np.r_[2.*w, -2.*w][order])
    area = np.cumsum(np.diff(atoms[order])*slope[:-1])
    return float(fixed+value+min(0., area.min()))


@dataclass
class Result:
    rule: Physical
    point: np.ndarray
    value: float
    error: float


def solve(anchor, mass, score, private, lo, hi):
    """Compute the P205 support and check the rule against the original loss."""
    a = np.asarray(anchor, float).clip(lo, hi)
    z = scan(a, mass, score, private, lo, hi, recover=False)
    rule = recover(z.curve, a, mass, score, private)
    x = rule.predict(a, score, private)
    actual = gain(x, a, mass, score, private)
    error = abs(actual-z.value)
    if not np.isfinite(error) or error > 2.e-8*max(1., abs(z.value), (hi-lo)*np.sum(mass)):
        raise ArithmeticError("Failed fitted support comparison")
    return Result(rule, x, z.value, error)
