"""P263. Independent face enumeration, radius grids and subgradient checks."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from experiments.radial import Population


@dataclass
class Case:
    b: np.ndarray
    c: np.ndarray
    event: np.ndarray
    group: np.ndarray
    w: np.ndarray
    t: float
    r: float
    gamma: float
    hard: bool
    separate: bool

    def population(self):
        return Population(self.b, self.c, self.event, self.group, self.w, self.t, self.r,
                          gamma=self.gamma, hard=self.hard, separate=self.separate)

    def events(self):
        return np.arange(len(self.b)) if self.separate else self.event


def interval(center, radii, kind, t):
    l, h = center-radii, center+radii
    if kind == "high":
        return np.maximum(l, t), h, h >= t, l >= t
    if kind == "low":
        return l, np.minimum(h, t), l < t, h < t
    return l, h, np.ones_like(l, bool), np.ones_like(l, bool)


def values(a, b, w, lower, upper):
    # Every endpoint and every clipped baseline knot. Direct weighted sums.
    z = np.clip(np.broadcast_to(b, (len(lower), len(b))), lower[:, None], upper[:, None])
    y = np.column_stack([lower, upper, z])
    return np.sum(w*(abs(a-y[:, :, None])-abs(b-y[:, :, None])), axis=2)


def faces(case, a, kind):
    """Enumerate each line's region of optimality by intersecting half spaces."""
    e = case.events()
    seq = np.unique(case.group)
    records = []
    for v in np.unique(e):
        i = np.flatnonzero(e == v)
        c, t, r = case.c[i[0]], case.t, case.r
        g = np.searchsorted(seq, case.group[i[0]])
        w = case.w[i]
        if case.hard or not r:
            l, h, use, force = interval(c, np.array([r]), kind, t)
            if use[0]:
                excess = values(a[i], case.b[i], w, l, h).max()/w.sum()
                records.append((g, force[0], excess, excess, w.sum()))
            continue
        knots = np.unique(np.clip(abs(np.r_[c, a[i], case.b[i], t, c+r]-c), 0., r))
        knots = np.union1d(knots, [0., r])
        for left, right in zip(knots[:-1], knots[1:], strict=True):
            pair = left+np.array([.25,.75])*(right-left)
            l, h, use, force = interval(c, pair, kind, t)
            if not use[0]:
                continue
            # All possible references clipped to the current interval produce
            # affine excesses here. Identify lines from two interior values.
            z = np.unique(values(a[i], case.b[i], w, l, h).T, axis=0)
            slope = (z[:, 1]-z[:, 0])*2.
            base = z[:, 0]-.25*slope
            for s, b in zip(slope, base, strict=True):
                if np.any((slope == s) & (base > b)):
                    continue
                lo = max([0.]+[(bb-b)/(s-ss) for bb, ss in zip(base, slope) if ss < s])
                hi = min([1.]+[(bb-b)/(s-ss) for bb, ss in zip(base, slope) if ss > s])
                if hi > lo:
                    u, v0 = sorted([(b+s*lo)/w.sum(), (b+s*hi)/w.sum()])
                    records.append((g, force[0], u, v0, w.sum()*(right-left)*(hi-lo)/r))
    return records


def reference(case, a, kind):
    pieces = faces(case, a, kind)
    if not pieces or not any(p[1] for p in pieces):
        return None
    table = np.asarray(pieces)
    g = table[:, 0].astype(int)
    forced = table[:, 1].astype(bool)
    u, v, mass = table[:, 2:].T
    # Enumerate the extreme sequence multipliers. Optional labels can be
    # assigned to the other class when their residual is negative.
    corners = np.array(list(product([1., case.gamma], repeat=len(np.unique(case.group)))))
    weights = corners[:, g]*mass
    def objective(q):
        pay = (u+v)*.5-q
        mixed = ~forced & (u < q) & (v > q)
        pay[(~forced) & (v <= q)] = 0.
        pay[mixed] = .5*(v[mixed]-q)**2/(v[mixed]-u[mixed])
        return np.sum(weights*pay, axis=1).max()
    root = brentq(objective, u.min()-1., v.max()+1., xtol=1.e-14)
    return np.array([root, mass[forced].sum()/case.w.sum(), mass.sum()/case.w.sum()])


def grid(case, a, kind, steps, side):
    """Discretize all radii. Monotone ambiguity sets bracket the true answer."""
    r = case.r
    radii = np.array([r]) if case.hard or not r else (np.arange(steps)+side)*(r/steps)
    rows = []
    ev = case.events()
    for event in np.unique(ev):
        i = np.flatnonzero(ev == event)
        center, g = case.c[i[0]], case.group[i[0]]
        l, u, use, forced = interval(center, radii, kind, case.t)
        if not use.any():
            continue
        value = values(a[i], case.b[i], case.w[i], l[use], u[use]).max(axis=1)
        rows.append((g, value, case.w[i].sum(), forced[use]))
    if not rows or not any(v[3].any() for v in rows):
        return None
    def cost(q):
        total = {}
        for g, v, m, req in rows:
            d = v-q*m
            total[g] = total.get(g, 0.)+np.where(req, d, np.maximum(0., d)).sum()
        return sum(max(t, case.gamma*t) for t in total.values())
    bound = 1.+abs(case.b-a).max()
    return brentq(cost, -bound, bound, xtol=1.e-13)


def synthetic(rng, k):
    n = int(rng.integers(2, 6))
    ev = np.repeat(np.arange(n), rng.integers(1, 5, size=n))
    rng.shuffle(ev)
    g = rng.integers(0, 3, size=n)[ev]
    c = rng.integers(-6, 7, size=n)/8.
    if k%5:
        c[:2] = [-1., 1.]
    t = 0.
    radius = [0., .25, .5, .75, 1., 1.25][k%6]
    weights = rng.integers(1, 7, size=len(ev)).astype(float)
    b = rng.integers(-12, 13, size=len(ev))/8.
    a = rng.integers(-12, 13, size=len(ev))/8.
    gamma = [1., 1.25, 3.][k//6%3]
    return Case(b, c[ev], ev, g, weights, t, radius, gamma, k%7 == 0, k%4 == 2), a


def check(case, a, rng, k, grids=()):
    pop = case.population()
    out, comparisons = [], []
    for kind in ("all", "low", "high"):
        exact = reference(case, a, kind)
        ans = pop.worst(a, kind)
        stats = dict(case=k, kind=kind, rows=len(a), radius=case.r, gamma=case.gamma,
                     hard=case.hard, separate=case.separate, empty=exact is None)
        if (exact is None) != (ans is None):
            raise ArithmeticError(("empty", k, kind))
        if exact is None:
            out.append(stats)
            continue
        discrepancy = abs(exact-[ans.value, ans.forced, ans.possible]).max()
        violation = 0.
        for _ in range(6):
            x = a+rng.normal(0., 1., size=len(a))
            minorant = ans.value+np.sum(ans.gradient*(x-a))
            violation = max(violation, minorant-pop.worst(x, kind).value)
        if discrepancy > 1.e-10 or violation > 1.e-10:
            raise ArithmeticError((k, kind, case, a, exact, ans, violation))
        out.append(dict(**stats, value=ans.value, error=discrepancy, violation=violation,
                        pieces=ans.pieces, iterations=ans.iterations, residual=ans.residual,
                        replay=ans.replay))
        for m in grids:
            lo, mid, hi = [grid(case, a, kind, m, j) for j in (0., .5, 1.)]
            if ((lo is not None and lo > ans.value+1.e-10)
                    or (hi is not None and hi < ans.value-1.e-10)):
                raise ArithmeticError(("grid", k, kind, lo, ans, hi))
            comparisons.append(dict(case=k, kind=kind, m=m, value=ans.value, lower=lo,
                                    mid=mid, upper=hi,
                                    error=None if mid is None else abs(mid-ans.value)))
    return out, comparisons


def speed(rng):
    # At least one high and low event remain at every radius.
    rows = []
    for n in (20, 200, 2000):
        m = 4*n
        ev = np.repeat(np.arange(n), 4)
        y = rng.uniform(-1., 1., size=n)
        y[:2] = [-1., 1.]
        b = y[ev]+rng.normal(0., .2, size=m)
        case = Case(b, y[ev], ev, ev//3, rng.uniform(.5, 1.5, size=m), 0., .25, 1.25,
                    False, False)
        a = b+rng.normal(0., .1, size=m)
        pop = case.population()
        for kind in ("all", "high"):
            goal = pop.worst(a, kind).value
            for count in (0, 16, 128, 1024):
                times = []
                for _ in range(3):
                    start = perf_counter()
                    val = grid(case, a, kind, count, .5) if count else pop.worst(a, kind).value
                    times.append(perf_counter()-start)
                rows.append(dict(events=n, kind=kind, m=count, estimate=val, error=abs(val-goal),
                                 seconds=np.median(times)))
    return pd.DataFrame(rows)


def main(dest=Path("results/radial")):
    rng = np.random.default_rng(263)
    rows, checks = [], []
    for k in range(1024):
        problem, a = synthetic(rng, k)
        grids = (4, 16, 64, 256) if not problem.hard and problem.r else ()
        r, q = check(problem, a, rng, k, grids)
        rows.extend(r)
        checks.extend(q)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("checks", pd.DataFrame(rows)), ("grid", pd.DataFrame(checks)),
                       ("timing", speed(rng))):
        data.to_csv(dest/f"{name}.csv", index=False, float_format="%.17g")
        print(name, len(data), data.max().to_dict(), flush=True)


if __name__ == "__main__":
    main()
