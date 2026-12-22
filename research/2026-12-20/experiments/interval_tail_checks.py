"""P256. Independent interval allocation LP, exhaustive labels and timings."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.interval_tail import inputs, paired, solve
from experiments.paired_shortfall import Tail


def relaxed(a, b, l, u, w, lo, hi):
    """LP using independent labels for in-tail and out-of-tail mass at each row."""
    a, b, l, u, w = inputs(a, b, l, u, w, lo, hi)
    m, n = w.shape
    # Scaled population mixture and tail mass for each row.
    lhs = np.zeros((2+n, m+n))
    lhs[0, :m], lhs[1, :m] = 1., -1.
    lhs[2:, :m], lhs[2:, m:] = -w.T, np.eye(n)
    rhs = np.r_[1./lo, -1./hi, np.zeros(n)]
    eq = np.r_[np.zeros(m), np.ones(n)][None, :]
    best = -np.inf
    # Also try intermediate values between all knots.
    grid = np.unique(np.r_[0., abs(l-b), abs(u-b)])
    for s in np.r_[grid, (grid[:-1]+grid[1:])*.5]:
        labels = np.stack([l, u, np.clip(a, l, u), np.clip(b, l, u),
                           np.clip(b+s, l, u), np.clip(b-s, l, u)])
        ref = np.maximum(0., abs(labels-b)-s)
        selected = (abs(labels-a)-ref).max(axis=0)
        rest = -ref.min(axis=0)
        coef = np.r_[np.einsum("ij,j->i", w, rest), selected-rest]
        result = linprog(-coef, A_ub=lhs, b_ub=rhs, A_eq=eq, b_eq=[1.], method="highs")
        if not result.success:
            raise ArithmeticError(result.message)
        best = max(best, -result.fun-s)
    return best


def finite(a, b, l, u, w, lo, hi):
    """Exhaust all integer labels and also calculate the corner-only answer."""
    best = end = -np.inf
    count = 0
    for y in map(np.array, product(*(range(i, j+1) for i, j in zip(l, u)))):
        value = paired(abs(a-y), abs(b-y), w, lo, hi).value
        best = max(best, value)
        if ((y == l) | (y == u)).all():
            end = max(end, value)
        count += 1
    return best, end, count


def trial(i, count_lp, count_grid):
    rng = np.random.default_rng([256, i])
    n = int(rng.integers(1, 5 if i < count_grid else 11))
    m = int(rng.integers(1, 5))
    scale = rng.choice([.02, .4, 1., 12.])
    if i % 2 == 0 or i < count_grid:
        a, b, l = rng.integers(-4, 5, (3, n))
        u = l+rng.integers(0, 4, n)
        scale = 1.
    else:
        a, b, l = rng.normal(size=(3, n))*scale
        u = l+2.*scale*rng.random(n)
    if i % 11 == 0:
        u = l.copy()
    if i % 17 == 0:
        b = a.copy()
    w = rng.integers(0, 6, (m, n)).astype(float)
    w[np.arange(m), rng.integers(0, n, m)] += 1.
    w /= w.sum(axis=1, keepdims=True)
    lo, hi = ((.01, .05), (.1, .5), (.2, 1.), (.75, .75), (1., 1.),
              (.1, .9), (.25, .75))[i % 7]
    z = solve(a, b, l, u, w, lo, hi)
    z2 = solve(a, b, l, u, w, lo, hi, prune=False)
    p = z.peak.fraction
    mix = np.einsum("i,ij->j", z.peak.weights(m), w)
    score = Tail.fit(abs(a-z.labels), mix).mean(p)-Tail.fit(abs(b-z.labels), mix).mean(p)
    joint = paired(abs(a-(l+u)/2.), abs(b-(l+u)/2.), w, lo, hi).value
    split = paired(np.maximum(abs(a-l), abs(a-u)), abs(b-np.clip(b, l, u)), w, lo, hi).value
    err = max(0., joint-z.value, z.value-split, abs(z.value-score), abs(z.value-z2.value))
    lp = exhaustive = corner = np.nan
    size = 0
    if i < count_lp:
        lp = relaxed(a, b, l, u, w, lo, hi)
        err = max(err, abs(lp-z.value))
    if i < count_grid:
        exhaustive, corner, size = finite(a, b, l, u, w, lo, hi)
        err = max(err, abs(exhaustive-z.value))
    if err > 2.e-8*max(1., scale):
        raise ArithmeticError(f"Trial {i} mismatch {err}")
    return dict(trial=i, rows=n, populations=m, lo=lo, hi=hi, maximum=z.value,
                midpoint=joint, independent=split, lp=lp, exhaustive=exhaustive, corners=corner,
                options=size, strike=z.strike, fraction=p, witness=score,
                populations_used=np.count_nonzero(z.peak.weights(m)), error=err)


def timing(n, count, radius=.05):
    rng = np.random.default_rng([256, n, count])
    a, b, y = rng.normal(size=(3, n))
    b = .75*a+.25*b
    w = rng.random((count, n))
    w[0] = 1.
    scores = []
    for prune in (True, False):
        if not prune and n > 100000:
            continue
        start = perf_counter()
        z = solve(a, b, y-radius, y+radius, w, prune=prune)
        elapsed = perf_counter()-start
        scores.append(z.value)
        if abs(scores[0]-z.value) > 1.e-8:
            raise ArithmeticError("Pruning changed the value")
        yield dict(rows=n, populations=count, radius=radius, prune=prune, retained=z.rows,
                   knots=z.knots, value=z.value, replay=z.peak.value, seconds=elapsed)


def run(n, count_lp, count_grid, dest, sizes):
    if not 0 <= count_grid <= count_lp <= n or n < 1:
        raise ValueError("Invalid trial counts")
    dest.mkdir(exist_ok=True, parents=True)
    rows = pd.DataFrame([trial(i, count_lp, count_grid) for i in range(n)])
    rows.to_csv(dest/"checks.csv", index=False, float_format="%.17g")
    print(n, "max error", rows.error.max(), "LP", rows.lp.notna().sum(),
          "exhaustive", rows.exhaustive.notna().sum(), "corners miss",
          (rows.maximum-rows.corners > 1.e-7).sum(), flush=True)
    if sizes:
        times = []
        for size in sizes:
            for count in (1, 2):
                for record in timing(size, count):
                    times.append(record)
                    print(size, count, record["prune"], record["seconds"], flush=True)
        pd.DataFrame(times).to_csv(dest/"timings.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=4096)
    parser.add_argument("--lp", type=int, default=512)
    parser.add_argument("--grid", type=int, default=256)
    parser.add_argument("--dest", type=Path, default=Path("results/interval_tail"))
    parser.add_argument("--sizes", type=int, nargs="*", default=[1000, 10000, 100000, 1000000])
    arg = parser.parse_args()
    run(arg.trials, arg.lp, arg.grid, arg.dest, arg.sizes)
