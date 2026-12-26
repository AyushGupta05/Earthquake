"""P258. Optimize one uncertain atom in a difference of spectral risks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Directions:
    """Ordered additive distance, with separate increasing coordinates on each side."""
    up: float = 1.
    down: float = 1.
    warp: bool = False

    def __post_init__(self):
        if not 0. < self.up < np.inf or not 0. < self.down < np.inf:
            raise ValueError("Positive directional scales needed")

    def forward(self, x):
        return self.up*(np.sinh(x) if self.warp else np.asarray(x))

    def backward(self, x):
        return self.down*(np.sinh(2.*x)/2. if self.warp else np.asarray(x))

    def cost(self, x, y):
        return np.where(y >= x, self.forward(y)-self.forward(x),
                        self.backward(x)-self.backward(y))

    def ends(self, x, r):
        a = (self.backward(x)-r)/self.down
        b = (self.forward(x)+r)/self.up
        return (np.arcsinh(2.*a)/2., np.arcsinh(b)) if self.warp else (a, b)


class TailMixture:
    """Exact integral H of a finite mixture of upper-tail weights."""
    def __init__(self, levels, shares):
        p, a = np.asarray(levels, float), np.asarray(shares, float)
        if (p.ndim != 1 or not len(p) or p.shape != a.shape or np.any(p <= 0.)
                or np.any(p > 1.) or not np.isfinite([p, a]).all() or np.any(a <= 0.)):
            raise ValueError("Invalid upper-tail probabilities or mixture")
        self.knots = p.copy()
        a = a/a.max()
        self.shares = a/a.sum()

    def __call__(self, p):
        t = np.minimum(1., np.asarray(p)[..., None]/self.knots)
        return np.sum(self.shares*t, axis=-1)


def ranked(loss, mass, H):
    """Direct integration on sorted atoms. No interpolation of the quantile."""
    x, q = np.asarray(loss, float), np.asarray(mass, float)
    if (x.ndim != 1 or not len(x) or q.shape != x.shape or not np.isfinite([x, q]).all()
            or np.any(x < 0.) or np.any(q < 0.) or abs(q.sum()-1.) > 1.e-10):
        raise ValueError("Need a probability table of nonnegative losses")
    idx = np.argsort(-x, kind="stable")
    p = np.r_[0., np.cumsum(q[idx]/q.sum())]
    p[-1] = 1.
    return np.sum(x[idx]*np.diff(H(p.clip(0., 1.))))


def insertion(x, q, values, m, H):
    """Evaluate each choice of where to insert mass m, using the layer integral."""
    order = np.argsort(x, kind="stable")
    z = np.r_[0., x[order]]
    # q is the common mass of the *other* outcomes on this side.
    r = np.r_[np.cumsum(q[order][::-1])[::-1], 0.]
    base = H(r)
    increment = H(np.minimum(1., r+m))-base
    prefix = np.r_[0., np.cumsum(increment[:-1]*np.diff(z))]
    k = np.searchsorted(z, values, side="right")-1
    return (np.sum(base[:-1]*np.diff(z))+prefix[k]+
            (values-z[k])*increment[k])


def offsets(s, H, h):
    return H(np.minimum(1., s+h))-H(s)


@dataclass(frozen=True)
class Program:
    value: float
    deterministic: float
    positive_variation: float
    start: float
    labels: np.ndarray
    masses: np.ndarray
    gain: np.ndarray
    grid: np.ndarray
    path: np.ndarray
    fractions: np.ndarray
    replay_error: float


class Row:
    """One interval, one pair of reports, all other losses fixed."""
    def __init__(self, a, b, lower, upper, mass, other_a, other_b, weights,
                 loss=Directions()):
        x, y, q = (np.asarray(v, float) for v in (other_a, other_b, weights))
        if (not 0. < mass <= 1. or lower > upper or not np.isfinite([a, b, lower, upper]).all()
                or x.ndim != 1 or x.shape != y.shape or q.shape != y.shape
                or not np.isfinite([x, y, q]).all() or np.any(np.minimum(x, y) < 0.)
                or np.any(q < 0.) or abs(q.sum()+mass-1.) > 1.e-10):
            raise ValueError("Invalid fixed atoms or reports")
        self.a, self.b, self.l, self.u, self.m = a, b, lower, upper, mass
        self.x, self.y, self.q, self.loss = x, y, q, loss

    def direct(self, z, weights, H):
        v, mass = np.asarray(z, float), np.asarray(weights, float)
        if (v.ndim != 1 or v.shape != mass.shape or not len(v) or not np.isfinite(v).all()
                or np.any(v < self.l) or np.any(v > self.u)
                or np.any(mass < 0.) or abs(mass.sum()-self.m) > 1.e-10):
            raise ValueError("Invalid labels or conditional masses")
        q = np.r_[self.q, mass]
        return (ranked(np.r_[self.x, self.loss.cost(self.a, v)], q, H)
                - ranked(np.r_[self.y, self.loss.cost(self.b, v)], q, H))

    def scores(self, z, H):
        a, b = self.loss.cost(self.a, z), self.loss.cost(self.b, z)
        return insertion(self.x, self.q, a, self.m, H)-insertion(self.y, self.q, b, self.m, H)

    def deterministic(self, H):
        # The sign of the derivative is constant between consecutive knots.
        knots = np.concatenate(([self.l, self.u, self.a, self.b],
                                *self.loss.ends(self.a, self.x),
                                *self.loss.ends(self.b, self.y)))
        z = np.unique(np.clip(knots, self.l, self.u))
        values = self.scores(z, H)
        k = int(values.argmax())
        return float(values[k]), float(z[k])

    def path(self):
        """Path nodes [reference budget, candidate loss, realizing label]."""
        C = self.loss.cost
        c = np.clip(self.b, self.l, self.u)
        near, far = sorted(C(self.b, np.array([self.l, self.u])))
        d = float(C(self.b, c))
        start = float(C(self.a, c))
        end = float(np.max(C(self.a, np.array([self.l, self.u]))))
        middle = min(end, start+(near-d))
        onset = float(np.clip(far-(end-middle), near, far))
        # Insert every B rank and every A rank encountered in a rising segment.
        t = np.unique(np.r_[d, near, onset, far, np.clip(self.y, d, far),
                            np.clip(self.x-start+d, d, near),
                            np.clip(self.x-end+far, onset, far)])
        left, right = self.loss.ends(self.b, t)
        left = np.clip(left, self.l, c)
        right = np.clip(right, c, self.u)
        v = np.where(C(self.a, left) >= C(self.a, right), left, right)
        f = C(self.a, v)
        if (not np.isfinite([t, f, v]).all() or (np.diff(f) < -1.e-10).any()
                or (C(self.b, v) > t+1.e-10).any()):
            raise ArithmeticError("Invalid label path")
        return np.column_stack((t, f, v))

    def program(self, H):
        if not isinstance(H, TailMixture):
            raise TypeError("The finite program requires a finite tail mixture")
        path = self.path()
        s, f, v = path.T
        df, ds = np.diff(f), np.diff(s)
        # Tiny gaps can occur on a mathematical plateau after inverting a warp.
        if np.any(np.minimum(abs(df), abs(df-ds)) > 1.e-10):
            raise ArithmeticError("A rank piece must be flat or rising at unit speed")
        moving = df > ds*.5
        def ranks(t, x):
            mid = t[:-1]+np.diff(t)*.5
            return np.array([self.q[x > a].sum() for a in mid])
        i, j = ranks(f, self.x), ranks(s, self.y)
        shifts = H.knots[None, :]-np.r_[i[moving], j][:, None]
        grid = np.unique(np.r_[0., self.m, shifts.ravel().clip(0., self.m)])
        step = ds[:, None]*(moving[:, None]*offsets(i[:, None], H, grid)
                            - offsets(j[:, None], H, grid))
        # h is nonincreasing. For each next h, any previous z >= h is feasible.
        prev = np.zeros(len(grid))
        back = np.empty(step.shape, int)
        coords = np.arange(len(grid))
        for k, scores in enumerate(step):
            suffix = np.maximum.accumulate(prev[::-1])[::-1]
            back[k] = np.minimum.accumulate(np.where(prev == suffix, coords, len(grid))[::-1])[::-1]
            prev = suffix+scores
        h = np.empty(len(step))
        loc = int(np.argmax(prev))
        for k in reversed(range(len(step))):
            h[k] = grid[loc]
            loc = back[k, loc]
        atom = -np.diff(np.r_[self.m, h, 0.])
        keep = atom > 0.
        base = self.direct([v[0]], [self.m], H)
        randomized = base+float(prev.max())
        pure = base+float(np.max(np.r_[0., np.cumsum(step[:, -1])]))
        positive = float(np.maximum(0., step[:, -1]).sum())
        realized = self.direct(v[keep], atom[keep], H)
        fixed, _ = self.deterministic(H)
        error = max(abs(realized-randomized), abs(pure-fixed), 0., pure-randomized)
        if not error <= 1.e-8*max(1., max(s), max(f)):
            raise ArithmeticError(f"Label allocation discrepancy {error}")
        return Program(randomized, pure, positive, base, v[keep], atom[keep],
                       step, grid, path, h, error)


def coupling(m, top, low, y, z):
    """Attain two decreasing pairs of offset ranks by coupling their atoms."""
    # Reports on fixed rows can realize these nonnegative losses independently.
    a, b = top
    c, d = low
    if not (0. < m < 1. and 0. <= a <= c <= 1.-m and 0. <= b <= d <= 1.-m):
        raise ValueError("Invalid rank offsets")
    cuts = np.unique([0., a, b, c, d, 1.-m])
    t = cuts[:-1]+.5*np.diff(cuts)
    x = np.where(t < a, z, np.where(t < c, y, 0.))
    w = np.where(t < b, z, np.where(t < d, y, 0.))
    return x, w, np.diff(cuts)
