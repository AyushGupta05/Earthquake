"""P119. Independent small-instance checks for the directed pair claims."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.robust_pairs import (defect, distances, extend, floor_and_edges, match,
                                       optimize, witness)


def corner_oracle(lo, hi, k, y, a, b, bands):
    """Optimize fitted values at all corners with direct shape and error constraints."""
    n, dim = lo.shape
    bits = np.asarray(list(product([False, True], repeat=dim)))
    points = np.where(bits[None], hi[:, None], lo[:, None]).reshape(-1, dim)
    ids = np.repeat(np.arange(n), len(bits))
    m = len(points)
    rows, rhs = [], []
    for i, point in enumerate(points):
        for j, other in enumerate(points):
            if i == j:
                continue
            r = np.zeros(m+n+1)
            r[i], r[j] = 1., -1.
            rows.append(r)
            rhs.append(k*max(0., *(point-other)))
        for s in (-1., 1.):
            r = np.zeros(m+n+1)
            r[i], r[m+ids[i]] = s, -1.
            rows.append(r)
            rhs.append(s*y[ids[i]])
    for row, cap in zip(a, b):
        rows.append(np.r_[np.zeros(m), row, -1.])
        rhs.append(cap)
    bounds = ([(None, None)]*m if bands is None else
              [(bands[0][i], bands[1][i]) for i in ids])
    bounds += [(0., None)]*n+[(None, None)]
    lp = linprog(np.r_[np.zeros(m+n), 1.], rows, rhs, bounds=bounds, method="highs-ipm")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return lp.fun, points


def boxes(seed):
    gen = np.random.default_rng(seed+694710)
    n = int(gen.integers(2, 8))
    dim = (seed % 2)+1
    lo = gen.integers(-6, 7, (n, dim))/4.
    hi = lo+(gen.integers(0, 6, (n, dim))/4. if seed % 5 else 0.)
    y = gen.integers(-8, 9, n)/4.
    k = [0., .5, 1., 2., 3.][(seed//2) % 5]
    # Known feasible monotone map on the whole box, possibly touching its bands.
    bands = None
    if seed % 3:
        bands = (.5*k*lo.mean(axis=1)-gen.integers(0, 4, n)/3.,
                 .5*k*hi.mean(axis=1)+gen.integers(0, 4, n)/3.)
    a = gen.integers(0, 8, (1+seed % 4, n)).astype(float)
    a[0] = 1.
    if len(a) > 1:
        a[1, :] = (y >= np.median(y))
    a[a.sum(axis=1) == 0., 0] = 1.
    a /= a.sum(axis=1, keepdims=True)
    b = gen.uniform(0., 1.5, len(a))
    direct, points = corner_oracle(lo, hi, k, y, a, b, bands)
    d = distances(lo, hi, k)
    z = optimize(d, y, a, b, bands)
    gap = max(abs(direct-z.value), abs(direct-z.lower))
    if gap > 2.e-7:
        raise AssertionError("Different projected and direct optima")
    query = np.vstack((points, gen.normal(size=(7, dim))))
    below, above = extend(lo, hi, k, y, z.errors, query, bands)
    if np.any(below > above+2.e-9):
        raise AssertionError("Empty extension")
    movement = 0.
    for value in (below, above, .25*below+.75*above):
        for i in range(len(query)):
            # A separate pair test for monotonicity and Lipschitz on sampled points.
            penalty = k*np.maximum(0., np.max(query[i]-query, axis=1))
            if np.any(value[i]-value > penalty+2.e-8):
                raise AssertionError("Extension failed shape constraints")
        f = value[:len(points)].reshape(n, -1)
        if bands is not None and (np.any(f.min(axis=1) < bands[0]-2.e-8)
                                  or np.any(f.max(axis=1) > bands[1]+2.e-8)):
            raise AssertionError("Extension violated a band")
        errors = np.max(abs(f-y[:, None]), axis=1)
        if np.any(errors > z.errors+2.e-8):
            raise AssertionError("Robust error bound failed")
        movement = max(movement, abs(np.max(a@errors-b)-z.value))
    if movement > 2.e-7:
        raise AssertionError("The extracted map did not attain the objective")
    return dict(seed=seed, n=n, dim=dim, k=k, bands=bands is not None, risks=len(a),
                dual=z.lower, direct=direct, projected=z.value, gap=gap,
                extension_error=movement, active_prices=(z.prices > 1.e-7).sum())


def triples():
    y = np.asarray([(0, i, j) for i, j in product(range(-4, 5), repeat=2)])
    for sequence in product(range(3), repeat=6):
        d = np.zeros((3, 3), dtype=int)
        d[~np.eye(3, dtype=bool)] = sequence
        delta, _ = defect(d)
        g = y[:, :, None]-y[:, None, :]-d[None]
        val = np.maximum(0, np.maximum(g, g.transpose(0, 2, 1)))
        integral = val.max(axis=(1, 2))
        # On three vertices the only additional fractional choice is a half triangle.
        twice = np.maximum(2*integral, val.sum(axis=(1, 2))//2)
        difference = (twice-2*integral).max()
        if difference != delta:
            raise AssertionError("The additive bound was not attained on the label grid")
        if delta:
            y0, c = witness(d)
            edge = floor_and_edges(d, y0)[1]
            f, m = match(edge, c)
            if m != delta or 2*f != 3*m:
                raise AssertionError("Triangle witness did not attain both bounds")
        elif np.any(twice != 2*integral):
            raise AssertionError("An integral pairing should suffice")
        yield dict(array=" ".join(map(str, sequence)), labels=len(y), defect=delta,
                   difference=difference/2., normalized=difference/6.,
                   max_ratio=np.max(np.divide(twice, 2*integral, out=np.ones(len(y)),
                                              where=integral > 0.)))


def random_match(seed):
    g = np.random.default_rng(18442+seed)
    n = int(g.integers(3, 11))
    unit = int(g.integers(1, 11))
    c = g.multinomial(unit, np.ones(n)/n)
    if seed % 2:
        d = g.integers(0, 13, (n, n))
        np.fill_diagonal(d, 0)
    else:
        x = g.integers(0, 12, (n, 2))
        d = distances(x, x+g.integers(0, 4, (n, 2)), 1.)
    y = g.integers(-9, 9, n)
    edge = floor_and_edges(d, y)[1]
    numerator, denominator = match(edge, c)
    delta = defect(d)[0]
    value = optimize(d, y, c[None, :], [0.]).value
    if (abs(value-numerator) > 1.e-7 or numerator < denominator
            or 6*(numerator-denominator) > unit*delta or 2*numerator > 3*denominator):
        raise AssertionError("Assignment or matching bound failed")
    if delta:
        y2, c2 = witness(d)
        u, v = match(floor_and_edges(d, y2)[1], c2)
        if v != delta or 2*u != 3*v:
            raise AssertionError("Defect not attained")
    return dict(seed=seed, n=n, units=unit, defect=delta, label_optimum=value,
                assignment=numerator, integer=denominator, excess=numerator-denominator)


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for key, generator in [("triples", triples()), ("boxes", (boxes(i) for i in range(240))),
                           ("pairs", (random_match(i) for i in range(1000)))]:
        table = pd.DataFrame(generator)
        table.to_csv(dest/(key+".csv"), index=False)
        print(key, len(table), flush=True)


if __name__ == "__main__":
    run(Path("results/robust_pairs"))
