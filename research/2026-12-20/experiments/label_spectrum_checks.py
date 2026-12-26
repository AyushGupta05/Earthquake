"""P258. Check label replacement, single-row allocation and sharp opposing examples."""
from __future__ import annotations

import argparse
from itertools import product, combinations_with_replacement
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.label_spectrum import Row, Directions, TailMixture, coupling, offsets, ranked


def mean(t):
    return t


def linear(t):
    return 1.5*t-.5*t**2


def exponential(t):
    return np.expm1(-4.*t)/np.expm1(-4.)


def truncation(t):
    z = np.minimum(1., t/.7)
    return z*(2.-z)


def convex_drop(t):
    # w is concave. Its drop density 1+3t^2 is log-convex near zero.
    return (2.*t-.5*t**2-.25*t**4)/1.25


def positive_floor(t):
    # Drop density is log-linear. Weight itself is strictly log-convex.
    return (t-np.expm1(-4.*t)/4.)/(1.-np.expm1(-4.)/4.)


SAFE = (mean, linear, exponential, truncation)


def split_score(x, y, q, H):
    return ranked(x.ravel(), q.ravel(), H)-ranked(y.ravel(), q.ravel(), H)


def replace(i):
    # Several uncertain rows. Replace one at a time, keeping all other atoms.
    rng = np.random.default_rng([258, i, 1])
    n = int(rng.integers(2, 8))
    H = (*SAFE, TailMixture([rng.uniform(.01, .95)], [1.]))[i % 5]
    kind = "tail" if i % 5 == 4 else H.__name__
    q = rng.dirichlet(np.ones(n))
    r = np.array([rng.dirichlet([1., 2., .5]) for _ in q])*q[:, None]
    l, u = np.sort(rng.uniform(-1., 1., size=(2, n)), axis=0)
    labels = np.column_stack((l, u, rng.uniform(l, u)))
    a, b = rng.uniform(-1., 1., size=(2, n))
    if i % 6 == 0:
        a = b.copy()
    if i % 7 == 0:
        a, b, labels = np.rint(a), np.rint(b), np.rint(labels)
        l, u = labels.min(axis=1), labels.max(axis=1)
    if i % 4 == 0:
        C = Directions()
    elif i % 4 == 1:
        C = Directions(.2, .8)
    else:
        C = Directions(.7, 1.3, True)
    x, y = C.cost(a[:, None], labels), C.cost(b[:, None], labels)
    start = current = split_score(x, y, r, H)
    err, outside = 0., 0
    for j in rng.permutation(n):
        keep = np.arange(n) != j
        row = Row(a[j], b[j], l[j], u[j], q[j], x[keep].ravel(),
                  y[keep].ravel(), r[keep].ravel(), C)
        best, v = row.deterministic(H)
        outside += int(min(abs(labels[j]-v)) > 1.e-8)
        x[j], y[j] = C.cost(a[j], v), C.cost(b[j], v)
        check = split_score(x, y, r, H)
        err = max(err, current-check, abs(best-check))
        current = check
    if err > 2.e-9:
        raise ArithmeticError(f"Replacement on {i} lost {err}")
    return dict(trial=i, rows=n, spectrum=kind, warp=C.warp,
                start=start, final=current, outside=outside, error=err)


def menus(i):
    # Arbitrary finite pairs for exponential weights. Exhaust every assignment.
    rng = np.random.default_rng([258, i, 2])
    n = int(rng.integers(2, 5))
    q = rng.dirichlet(np.ones(n))
    p = np.array([rng.dirichlet([2., 3., 2.]) for _ in q])*q[:, None]
    x, y = rng.uniform(0., 5., (2, n, 3))
    if i % 2 == 0:
        x, y = np.rint(x), np.rint(y)
    mixed = split_score(x, y, p, exponential)
    idx = np.arange(n)
    best = max(split_score(x[idx, j], y[idx, j], q, exponential)
               for j in product(range(3), repeat=n))
    if mixed > best+1.e-10:
        raise ArithmeticError("Exponential comparison failed")
    return dict(trial=i, rows=n, assignments=3**n, mixed=mixed, best=best)


def check_matching(step, grid, chosen):
    """Verify the sharper bound from pairs of pieces realized on this path."""
    full = step[:, -1]
    p = np.maximum(0., full).sum()
    d = np.max(np.r_[0., np.cumsum(full)])
    # The largest ratio difference occurs at some common allocation knot,
    # since the denominators are fixed and every numerator is piecewise linear.
    kappa = 0.
    for i in np.flatnonzero(full < -1.e-11):
        for j in np.flatnonzero(full > 1.e-11):
            if j > i:
                kappa = max(kappa, np.max(step[j]/full[j]-step[i]/full[i]))
    value = step[np.arange(len(step)), np.searchsorted(grid, chosen)].sum()
    return kappa, value-d, kappa*(p-d)


def allocation(i, exhaustive):
    rng = np.random.default_rng([258, i, 3])
    n = 2 if exhaustive else int(rng.integers(1, 9))
    q = rng.dirichlet(np.ones(n+1))
    a, b = rng.normal(size=2)
    x, y = rng.uniform(0., 2., (2, n))
    l, u = sorted(rng.uniform(-1., 1., size=2))
    C = Directions(.8, .3, bool(i % 2))
    k = 1 if i % 3 == 0 else 2 if exhaustive else 4
    H = TailMixture(rng.uniform(.02, .96, k), rng.uniform(.2, .95, k))
    row = Row(a, b, l, u, q[-1], x, y, q[:-1], C)
    p = row.program(H)
    error = p.replay_error
    if k == 1:
        error = max(error, p.value-p.deterministic)
    tested = 0
    t = len(p.path)-1
    if exhaustive and comb(len(p.grid)+t-1, t) <= 6000:
        best = -np.inf
        for r in combinations_with_replacement(p.grid, t):
            weights = -np.diff(np.r_[row.m, np.array(r)[::-1], 0.])
            best = max(best, row.direct(p.path[:, 2], weights, H))
            tested += 1
        error = max(error, abs(p.value-best))
    # Try five unrelated allocations with labels outside the optimization grid.
    for _ in range(5):
        labels = rng.uniform(l, u, 4)
        v = row.direct(labels, q[-1]*rng.dirichlet(np.ones(4)), H)
        error = max(error, v-p.value)
    local, gap, bound = check_matching(p.gain, p.grid, p.fractions)
    error = max(error, gap-bound, abs(gap-p.value+p.deterministic))
    if error > 1.e-8:
        raise ArithmeticError(f"Allocation {i} failed by {error}")
    return dict(trial=i, levels=k, knots=len(p.grid), pieces=t, exhaustive=tested,
                value=p.value, deterministic=p.deterministic, gap=gap,
                local=local, upper=bound, error=error)


def counter(H, m, h, indices, kind):
    """Build two segments of equal opposite full change for (A) and (B)."""
    i, j, u, v = indices
    def amounts(t):
        a = offsets(i, H, t)-offsets(j, H, t)
        b = offsets(u, H, t)
        return a, b-offsets(v, H, t) if kind == "A" else b
    gain, cost = amounts(m)
    partial_gain, partial_cost = amounts(h)
    if min(gain, cost) <= 0.:
        raise ValueError("Trivial normalized comparison")
    first, last = gain/max(gain, cost), cost/max(gain, cost)
    end = first+last
    if kind == "A":
        x, y, q = coupling(m, (i, j), (v, u), first, end)
        row = Row(0., 0., 0., end, m, x, y, q)
        labels = (0., end)
    elif kind == "B":
        x, y, q = coupling(m, (i, j), (i, u), first, end)
        row = Row(-first/2., 0., -end, 0., m, x, y, q)
        labels = (0., -end)
    else:
        raise ValueError("Unknown rank criterion")
    z = row.direct(labels, [m-h, h], H)
    pure, _ = row.deterministic(H)
    c = partial_gain/gain-partial_cost/cost
    variation = gain*last
    err = abs(z-pure-c*variation)
    exact = np.nan
    if isinstance(H, TailMixture):
        p = row.program(H)
        err = max(err, p.replay_error, z-p.value)
        exact = p.value
    if err > 2.e-10:
        raise ArithmeticError(f"Paired construction missed by {err}")
    return dict(test=kind, m=m, h=h, pure=pure, random=z, optimum=exact,
                positive=variation, gap=z-pure, coefficient=c, error=err)


def examples():
    # A violation of only one log-concavity test at a time.
    q = (.03, .1, .28, .35)
    for H in (convex_drop, positive_floor, np.sqrt, exponential, linear):
        for kind in ("A", "B"):
            yield dict(spectrum=H.__name__, **counter(H, .2, .1, q, kind))
    # Drop at .01. Vary the second share and the mass reaching the second segment.
    for share in (.5, .1, .01, .0001):
        H = TailMixture([.01, .05], [1.-share, share])
        for h in (.001, .0001, .00001, .000001):
            yield dict(spectrum="two_tails", share=share,
                       **counter(H, .004, h, (.01-h, .01, .01, .02), "B"))
    H = TailMixture([.01, .05], [.5, .5])
    yield dict(spectrum="two_tails", share=.5,
               **counter(H, .004, .002, (.009, .01, .047, .048), "A"))


def main(n, dest):
    if n < 1:
        raise ValueError("Need a positive number of checks")
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("examples", examples()), ("allocation", (allocation(j, j < 256) for j in range(n))),
                       ("replace", (replace(j) for j in range(n))),
                       ("menus", (menus(j) for j in range(min(n, 512))))):
        data = pd.DataFrame(rows)
        print(name, len(data), data.error.max() if "error" in data else "", flush=True)
        data.to_csv(dest/(name+".csv"), index=False, float_format="%.17g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--dest", type=Path, default=Path("results/label_spectrum"))
    args = p.parse_args()
    main(args.count, args.dest)
