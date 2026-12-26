"""P191. One real prediction against three distributions over a common menu.

There is no label argument to the oracle. Gain vectors are in the order
all, high and use the same total mass in both denominators. The first action
is the reference. A row may be used independently at prediction time.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


ROLES = {"three": (0, 1, 2), "ordinary": (0, 0, 1),
         "high": (0, 1, 1), "common": (0, 0, 0)}


def design(q, t):
    q = np.asarray(q, float)
    if q.ndim != 2 or not min(q.shape) or not np.isfinite(q).all() or not math.isfinite(t):
        raise ValueError("Expected finite forecasts and a finite cutoff")
    # Translate by the reference so that distances are unaffected by location.
    d = q-q[:, [0]]
    l = d-2.*np.maximum(q-t, 0.)
    u = d+2.*np.maximum(t-q, 0.)
    return d, l, u


def validate(p, m):
    p = np.asarray(p, float)
    if (p.shape != (3, m) or not np.isfinite(p).all() or (p < 0.).any()
            or np.max(np.abs(p.sum(1)-1.)) > 1.e-10):
        raise ValueError("Expected three distributions over the same menu")
    return p


def times(x, p):
    nz = np.flatnonzero(p)
    # Evaluate each combination in a fixed order, including on a single row.
    if 6*len(nz) < x.shape[1]:
        z = p[nz[0]]*x[:, nz[0]]
        for j in nz[1:]:
            z += p[j]*x[:, j]
        return z
    return np.einsum("ij,j->i", x, p)


def coordinates(table, p):
    q, lo, hi = table
    a, b, h = p
    l1 = times(lo, a)
    m1 = times(q, a)
    m2 = times(q, b)
    u2 = times(hi, b)
    lower, upper = times(q, h), times(hi, h)
    left, right = np.maximum(l1, m2), np.minimum(m1, u2)
    center = .5*(left+right)
    projected = np.maximum(lower, np.minimum(upper, center))
    return (center, projected, .5*(left-right), l1 > m2, m1 <= u2, lower, upper)


def issue(q, t, p, share):
    """Return the deployed value and three diagnostic readouts for each row."""
    q = np.asarray(q, float)
    table = design(q, t)
    p = validate(p, q.shape[1])
    if not 0. <= share <= 1.:
        raise ValueError("Invalid interpolation fraction")
    c, h, *_ = coordinates(table, p)
    r = q[:, 0]
    return np.column_stack((r+c+share*(h-c), r+c, r+h, r+times(table[0], p.mean(0))))


@dataclass(frozen=True)
class Result:
    lotteries: np.ndarray
    share: float
    all_gain: float
    high_gain: float
    charge: float
    distance: float
    incumbent: bool = False

    def utility(self, scales):
        u, v = self.all_gain/scales[0], self.high_gain/scales[1]
        return 0. if min(u, v) <= 0. else (u*u*v)**(1./3.)


def frontier(p, a, h, c, d, incumbent=False):
    """Best nonnegative product on the certified line, or None if infeasible."""
    if min(a, h) < 0. or a+h < d:
        return None
    if d <= 1.e-12*max(a, h):
        # Extend the active side as d tends to zero. A numerical tie in
        # a-2h gives the interior limit at a=2h. When all gains vanish,
        # preserve the center.
        side = a-2.*h
        s = 0. if a == h == 0. else (2./3. if abs(side) <= 1.e-12*max(a,h)
                                      else float(side > 0.))
    else:
        lo, hi = max(0., 1.-h/d), min(1., a/d)
        s = min(hi, max(lo, (a-2.*h+2.*d)/(3.*d)))
    return Result(p, s, max(0., a-s*d), max(0., h-(1.-s)*d), c, d, incumbent)


def collapse(coef, roles):
    """Combine coefficients for simplices constrained to be identical."""
    return np.stack([coef[np.array(roles) == i].sum(0) for i in range(max(roles)+1)])


def expand(x, roles):
    return np.stack([x[i] for i in roles])


def weighted_cols(x, selector):
    return np.einsum("i,ij->j", selector, x)


@dataclass(frozen=True)
class Evaluation:
    ordinary: float
    high: float
    charge: float
    distance: float
    ordinary_plane: np.ndarray
    sum_plane: np.ndarray

    def best(self, p):
        return frontier(p, self.ordinary, self.high, self.charge, self.distance)


class Oracle:
    def __init__(self, q, t, weights):
        self.table = design(q, t)
        self.n, self.m = self.table[0].shape
        w = np.asarray(weights, float)
        if (w.shape != (self.n,) or not np.isfinite(w).all() or (w < 0.).any()
                or not 0. < w.sum() < np.inf):
            raise ValueError("Expected nonnegative weights with finite positive sum")
        self.w = w/w.sum()

    def scores(self, gains):
        g = np.asarray(gains, float)
        if g.shape != (2, self.m) or not np.isfinite(g).all() or g[:, 0].any():
            raise ValueError("Need ordinary and high gains relative to action zero")
        return g

    def evaluate(self, p, gains):
        """The planes majorize the two concave gain ceilings in (1)."""
        p = validate(p, self.m)
        ordinary, high = self.scores(gains)
        q, lo, hi = self.table
        c, projected, cost, left, right, low, up = coordinates(self.table, p)
        w = self.w
        charge = np.einsum("i,i->", w, cost)
        distance = np.einsum("i,i->", w, np.abs(projected-c))
        low_gain = ordinary-high
        base = np.einsum("i,i->", low_gain, p[0])+np.einsum("i,i->", high, p[1])-charge
        tail = np.einsum("i,i->", high, p[2])

        def plane(first, second):
            # The selected first coefficients multiply max(l1,m2), the
            # second multiply min(m1,u2), all on the gain scale.
            a = low_gain+weighted_cols(lo, first*left)+weighted_cols(q, second*right)
            b = high+weighted_cols(q, first*(~left))+weighted_cols(hi, second*(~right))
            return a, b

        # Gradient of -C = (b-a)/2 on the selected face.
        f, g = plane(-.5*w, .5*w)
        one = np.array([f, g, np.zeros_like(g)])
        raise_to = c < low
        lower_to = c > up
        if (raise_to | lower_to).any():
            # If c < low, -(C+D)=b-low. If c > up, -(C+D)=up-a.
            first = -.5*w*((~raise_to).astype(float)+lower_to)
            second = .5*w*((~lower_to).astype(float)+raise_to)
            f, g = plane(first, second)
            h = high-weighted_cols(q, w*raise_to)+weighted_cols(hi, w*lower_to)
        else:
            h = high
        both = np.array([f, g, h])
        return Evaluation(float(base), float(tail), float(charge), float(distance), one, both)

    def measure(self, result, gains):
        """Value of a specified deployed policy, including away from its fit design."""
        p = validate(result.lotteries, self.m)
        c, z, cost, *_ = coordinates(self.table, p)
        charge = np.einsum("i,i->", self.w, cost)
        distance = np.einsum("i,i->", self.w, np.abs(z-c))
        ordinary, high = self.scores(gains)
        a = np.einsum("i,i->", ordinary-high, p[0])+np.einsum("i,i->", high, p[1])-charge
        h = np.einsum("i,i->", high, p[2])
        return a-result.share*distance, h-(1.-result.share)*distance
