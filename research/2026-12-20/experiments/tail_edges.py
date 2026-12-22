"""P253. Select scenarios using only the candidate's finite losses."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from experiments.paired_shortfall import Tail, _band


def curve(x, a, b, c, mass):
    """Concave polygon on [0, 1] with given endpoint values and slope drops."""
    t = np.asarray(x, float)
    order = np.argsort(c)
    loc = np.asarray(c, float)[order]
    weight = np.asarray(mass, float)[order]
    head = np.r_[0., np.cumsum(weight*loc)]
    tail = np.r_[np.cumsum((weight*(1.-loc))[::-1])[::-1], 0.]
    cut = np.searchsorted(loc, t)
    return (1.-t)*(a+head[cut])+t*(b+tail[cut])


def pair_data(a: Tail, b: Tail, p):
    """Interior kinks and drops on the line (1-s)*a+s*b, before any rounding."""
    _band(p, p)
    levels = np.unique(np.r_[0., a.x, b.x])
    u, v = (z.p[np.searchsorted(-z.x, -levels[:-1], side="left")] for z in (a, b))
    active = (np.minimum(u, v) < p) & (p < np.maximum(u, v))
    c = (p-u[active])/(v[active]-u[active])
    mass = np.diff(levels)[active]*(np.abs(v[active]-u[active])/p)
    return c, mass


def chord_gap(x, y, i, j):
    if j <= i+1:
        return 0.
    share = (x[i+1:j]-x[i])/(x[j]-x[i])
    return max(0., float(np.max(y[i+1:j]-((1.-share)*y[i]+share*y[j]))))


def compress(x, y, tol):
    """Fewest sampled candidate knots at tolerance. Keep all at zero tolerance."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 1 or not x.size or x.shape != y.shape or not np.isfinite([x, y]).all()
            or np.any(np.diff(x) <= 0.) or not np.isfinite(tol) or tol < 0.):
        raise ValueError("Bad polygon or tolerance")
    if not tol:
        return np.arange(len(x)), 0.
    keep = [0]
    last, bound = len(x)-1, 0.
    while keep[-1] < last:
        i = keep[-1]
        a, b = i+1, i+2
        while b <= last and chord_gap(x, y, i, b) <= tol:
            a, b = b, i+2*(b-i)
        b = min(b, last+1)
        while b > a+1:
            m = (a+b)//2
            if chord_gap(x, y, i, m) <= tol:
                a = m
            else:
                b = m
        bound = max(bound, chord_gap(x, y, i, a))
        keep.append(a)
    return np.asarray(keep), bound


@dataclass(frozen=True)
class Edge:
    first: int
    second: int
    p: float | None
    x: np.ndarray
    f: np.ndarray

    def scenarios(self, m, idx):
        t = self.x[idx]
        values = np.zeros((len(t), m))
        if self.p is None:
            values[:, self.first] = t
        else:
            values[:, self.first] = (1.-t)/self.p
            values[:, self.second] = t/self.p
        return values


def edges(tails, lo=.01, hi=.05):
    """One segment per population, plus pair segments at the boundary masses."""
    _band(lo, hi)
    if not len(tails):
        raise ValueError("Need at least one population")
    for i, a in enumerate(tails):
        # A repeated loss does not introduce a change in slope.
        knots = a.p[1:-1][np.diff(a.x) < 0.]
        p = np.unique(np.r_[lo, knots[(knots > lo) & (knots < hi)], hi])[::-1]
        x, first = np.unique(1./p, return_index=True)
        yield Edge(i, i, None, x, a.mean(p[first]))
    for i, j in combinations(range(len(tails)), 2):
        a, b = tails[i], tails[j]
        for p in ((lo, hi) if lo != hi else (lo,)):
            c, mass = pair_data(a, b, p)
            x = np.unique(np.r_[0., c, 1.])
            yield Edge(i, j, p, x, curve(x, a.mean(p), b.mean(p), c, mass))


@dataclass(frozen=True)
class Grid:
    points: np.ndarray
    loss: np.ndarray
    gap: float

    def interval(self, reference):
        v = np.asarray(reference, float)
        if v.shape != self.loss.shape or not np.isfinite(v).all():
            raise ValueError("Missing or invalid comparator values")
        best = int(np.argmax(self.loss-v))
        d = float(self.loss[best]-v[best])
        return d, d+self.gap, best


def grid(tails, lo=.01, hi=.05, tol=0.):
    """An exact (tol=0) or compressed candidate grid, and maximum omitted gap."""
    points, losses, bounds = [], [], []
    for edge in edges(tails, lo, hi):
        idx, gap = compress(edge.x, edge.f, tol)
        points.append(edge.scenarios(len(tails), idx))
        losses.append(edge.f[idx])
        bounds.append(gap)
    x, take = np.unique(np.vstack(points), axis=0, return_index=True)
    f = np.concatenate(losses)[take]
    if not np.isfinite(x).all() or not np.isfinite(f).all():
        raise ArithmeticError("Shortfall grid overflow")
    return Grid(x, f, max(bounds))


def direct(tails, lam):
    """Evaluate a finite family by forming the actual mixture (small controls)."""
    z = np.asarray(lam, float)
    if (z.shape != (len(tails),) or not np.isfinite(z).all()
            or np.any(z < 0.) or z.sum() < 1.-1.e-12):
        raise ValueError("Invalid inverse masses")
    x = np.concatenate([a.x for a in tails])
    w = np.concatenate([v*np.diff(a.p) for a, v in zip(tails, z, strict=True)])
    return Tail.fit(x, w).mean(min(1., 1./z.sum()))
