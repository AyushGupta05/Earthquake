"""P240. Test paired spectral regret by direct fractional allocation linear programs."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.paired_shortfall import Tail, worst


def _laws(loss, mass):
    x = np.asarray(loss, float)
    w = np.asarray(mass, float)
    if (x.ndim != 2 or min(x.shape) < 1 or x.shape != w.shape
            or not np.isfinite([x, w]).all() or np.any(x < 0.) or np.any(w < 0.)
            or np.any(w.sum(axis=1) <= 0.)):
        raise ValueError("Need a finite loss table and nonnegative probabilities")
    return x, w/w.sum(axis=1, keepdims=True)


def program(candidate, reference, lo, hi, a=(1.,), weights=(1.,)):
    """Use a tail allocation variable per level, population and candidate atom.

    No candidate quantiles, pair reduction, or tail-mass endpoint assumption.
    This dense check is for small finite laws.
    """
    x, p = _laws(*candidate)
    y, q = _laws(*reference)
    a, w = np.asarray(a, float), np.asarray(weights, float)
    if (len(x) != len(y) or not 0. < lo <= hi or a.ndim != 1 or w.shape != a.shape
            or not len(a) or not np.isfinite([a, w]).all() or np.min(a) <= 0.
            or np.max(a)*hi > 1. or np.any(w <= 0.) or not np.isclose(w.sum(), 1.)):
        raise ValueError("Invalid populations or spectral weights")
    m, n, d = len(x), x.size, len(a)
    objective = np.zeros(m+d*n)
    mat = np.zeros((2+d*n, m+d*n))
    rhs = np.zeros(len(mat))
    eq = np.zeros((d, m+d*n))
    mat[0, :m], rhs[0] = 1., 1./lo
    mat[1, :m], rhs[1] = -1., -1./hi
    grid = []
    for j in range(d):
        cells = np.arange(n)+j*n
        mat[2+cells, m+cells] = 1.
        mat[2+cells, np.arange(n)//x.shape[1]] = -p.ravel()
        eq[j, m+cells] = 1.
        objective[m+cells] = -(w[j]/a[j])*x.ravel()
        # A possible reference knot must have enough upper mass in at
        # least one law and little enough strict upper mass in another.
        valid = []
        for b in np.unique(y):
            more = (q*(y > b)).sum(axis=1).min()
            tied = (q*(y >= b)).sum(axis=1).max()
            if more <= hi*a[j]+1.e-12 and tied >= lo*a[j]-1.e-12:
                valid.append(b)
        grid.append(valid)
    if np.prod([len(g) for g in grid], dtype=float) > 50000:
        raise ValueError("Reference enumeration too large for this independent check")
    opt = -np.inf
    for b in product(*grid):
        objective[:m] = sum((w[j]/a[j])*(q*np.maximum(0., y-t)).sum(axis=1)
                            for j, t in enumerate(b))
        r = linprog(objective, A_ub=mat, b_ub=rhs, A_eq=eq, b_eq=a,
                    options={"primal_feasibility_tolerance": 1.e-10,
                             "dual_feasibility_tolerance": 1.e-10})
        if not r.success:
            raise ArithmeticError(r.message)
        gap = -r.fun-np.dot(w, b)
        if gap > opt:
            opt = gap
            scale = 1./r.x[:m].sum()
            mixture = scale*r.x[:m]
    if not np.isfinite(opt):
        raise ArithmeticError("No admissible reference threshold")
    return float(opt), float(scale), mixture


def random(rng, j):
    count = rng.integers(1, 8)
    lo, hi = ((.01, .05), (.1, .9), (.2, .2), (.025, 1.), (.25, .5))[j % 5]
    def sample():
        n = rng.integers(2, 9)
        w = rng.dirichlet(np.full(n, .8), size=count)
        if j % 7 == 1:
            w[:, -1] = 0.
        if j % 4 == 0:
            w[:] = 1.
        x = rng.uniform(0., 5., size=w.shape)
        if j % 3 == 1:
            x = np.floor(x)
        if j % 9 == 0:
            x[0] = 0.
        return x, w
    a, b = sample(), sample()
    if j % 17 == 0:
        b = a
    z, _, _ = program(a, b, lo, hi)
    pop, ref = ([Tail.fit(x, w) for x, w in zip(*bank, strict=True)] for bank in (a, b))
    best = worst(pop, ref, lo, hi)
    single = worst(pop, ref, lo, hi, mixed=False).value
    edge = max(worst(pop, ref, p, p).value for p in (lo, hi))
    if abs(best.value-z) > 1.e-7 or min(best.value-single, best.value-edge) < -1.e-8:
        raise ArithmeticError("Difference from direct allocation")
    return dict(trial=j, groups=count, lo=lo, hi=hi, numerical=z, computed=best.value,
                error=abs(z-best.value), interior=best.value-edge, mixed=best.value-single,
                fraction=best.fraction, first=best.first, second=best.second, share=best.share)


def sharp(d, interior, base):
    """Simplex with only one way to reach the prescribed tail vector at each scale."""
    if not 1 <= d <= 12 or not 0. < base <= .75:
        raise ValueError("Expected a small positive dimension and interior base")
    delta = .15/(d+1)
    a = np.arange(d, 0, -1)/(d+1)
    w = np.arange(1, d+1, dtype=float)
    w /= w.sum()
    if interior:
        vertices = np.eye(d)-1./d
    else:
        vertices = np.vstack([np.eye(d), -np.ones(d)])
    tail = base*(a+delta*vertices)
    n = len(tail)
    x = np.broadcast_to(np.arange(d+1), (n, d+1))
    mass = -np.diff(np.column_stack([np.ones(n), tail, np.zeros(n)]), axis=1)
    slopes = np.cumsum(w/a)-.5*w/a
    q = .25*base*a[-1]
    y = np.column_stack([np.zeros(n), (tail@slopes)/(q*(w/a).sum())])
    ref = np.broadcast_to([1.-q, q], (n, 2))
    half = base*delta/(4.*(d+1))
    lo, hi = base-half, base+half
    optimum = float(np.minimum(1., a[:, None]/a)@w @ np.ones(d) - slopes@a)
    value, scale, mixture = program((x, mass), (y, ref), lo, hi, a, w)
    support = (mixture > 1.e-8).sum()
    omitted = []
    for j in range(n):
        keep = np.arange(n) != j
        if np.any(keep):
            omitted.append(program((x[keep], mass[keep]), (y[keep], ref[keep]),
                                   lo, hi, a, w)[0])
    endpoints = max(program((x, mass), (y, ref), s, s, a, w)[0] for s in (lo, hi))
    if (abs(value-optimum) > 1.e-7 or support != n
            or (omitted and value-max(omitted) <= 1.e-8)
            or (interior and (value-endpoints <= 1.e-8 or abs(scale-base) > 1.e-7))):
        raise ArithmeticError("Sharpness witness did not require the claimed support")
    return dict(levels=d, interior=interior, base=base, support=support,
                fraction=scale, predicted=optimum, value=value, error=abs(value-optimum),
                loss_omit=value-max(omitted) if omitted else np.nan, loss_endpoint=value-endpoints)


def run(dest, trials):
    if trials < 1:
        raise ValueError("No random trials")
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(240)
    sharpness = pd.DataFrame([sharp(d, i, t) for d in range(1, 9)
                              for i in (False, True) for t in (.05, .25, .5)])
    sharpness.to_csv(dest/"sharp.csv", index=False, float_format="%.17g")
    print("sharp", len(sharpness), sharpness.error.max(), sharpness.loss_omit.min(), flush=True)
    tests = pd.DataFrame([random(rng, j) for j in range(trials)])
    tests.to_csv(dest/"random.csv", index=False, float_format="%.17g")
    print("random", len(tests), tests.error.max(), (tests.interior > 1.e-7).sum(),
          (tests.mixed > 1.e-7).sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/paired_shortfall"))
    parser.add_argument("--trials", type=int, default=2048)
    args = parser.parse_args()
    run(args.dest, args.trials)
