"""P243. Dense common-threshold program for independent small-scale checks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.shortfall_projection import Band, SHAPES, design, objective, solve


def dense(problem, x, cost):
    """One common candidate threshold per reference knot, all inequalities at once.

    For individual checks there is a separate common threshold per population.
    This small comparison does not call the shortfall witness or cut routine.
    """
    ref, weights = problem.x, problem.masses
    n, d = x.shape
    laws = [weights] if problem.mixed else [w[None, :] for w in weights]
    settings = [(b, group) for b in np.unique(abs(ref)) for group in laws]
    if problem.mean is not None:
        settings.append((None, problem.mean[None, :]))
    size = d+(n+1)*len(settings)
    mat, rhs = [], []
    for j, (b, group) in enumerate(settings):
        t = d+(n+1)*j
        aux = slice(t+1, t+1+n)
        for sign in (-1., 1.):
            rows = np.zeros((n, size))
            rows[:, :d] = sign*x
            if b is not None:
                rows[:, t] = -1.
            rows[:, aux] = -np.eye(n)
            mat.extend(rows)
            rhs.extend(-sign*ref)
        for w in group:
            if b is None:
                row = np.zeros(size)
                row[aux] = w
                mat.append(row)
                rhs.append(np.dot(w, abs(ref)))
            else:
                for p in (problem.lo, problem.hi):
                    row = np.zeros(size)
                    row[aux] = w
                    row[t] = p
                    mat.append(row)
                    rhs.append(p*b+np.dot(w, np.maximum(abs(ref)-b, 0.)))
    fit = linprog(np.r_[-cost, np.zeros(size-d)], A_ub=mat, b_ub=rhs,
                  bounds=[(0., 1.)]*d+[(0., None)]*(size-d),
                  options={"primal_feasibility_tolerance": 1.e-10,
                           "dual_feasibility_tolerance": 1.e-10})
    if not fit.success:
        raise ArithmeticError(fit.message)
    return -fit.fun


def trial(rng, j):
    n, m = rng.integers(3, 12), rng.integers(1, 6)
    residual = rng.normal(size=n)
    if j % 3 == 0:
        residual = np.round(residual)
    z = rng.random((m, n))
    if j % 4 == 0:
        z[:, 0] = 0.
    if j % 7 == 0:
        z[:] = 1.
    mixed = j % 5 != 1
    mean = z.sum(axis=0) if j % 6 == 1 else None
    lo, hi = ((.01, .05), (.2, .6), (.25, .25), (.05, 1.))[j % 4]
    problem = Band(residual, z, mean=mean, mixed=mixed, lo=lo, hi=hi)
    shape = SHAPES[(j//2) % len(SHAPES)]
    high = rng.normal(size=n)
    center = rng.normal(size=n) if j % 9 else high
    basis = design(residual, center, high, .7, shape)
    cost = objective(basis, z.sum(axis=0), shape in ("source", "full"))
    sol = solve(problem, basis, cost)
    compare = dense(problem, basis, cost)
    if (not np.isfinite(compare) or abs(compare-sol.value) > 1.e-6
            or compare > sol.upper+1.e-7):
        raise ArithmeticError(f"Disagreement with explicit program {j}: {compare} {sol}")
    return dict(trial=j, choices=shape, n=n, populations=m, mixed=mixed,
                mean=mean is not None, lo=lo, hi=hi, cuts=sol.cuts,
                fallback=sol.fallback, dense=compare, fitted=sol.value,
                upper=sol.upper, gap=sol.gap, error=abs(compare-sol.value))


def run(dest, trials):
    if trials < 1:
        raise ValueError("Need at least one comparison")
    rng = np.random.default_rng(243)
    stats = pd.DataFrame([trial(rng, j) for j in range(trials)])
    dest.mkdir(parents=True, exist_ok=True)
    stats.to_csv(dest/"projection.csv", index=False, float_format="%.17g")
    print(len(stats), stats.error.max(), stats.fallback.sum(), stats.cuts.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=1024)
    p.add_argument("--dest", type=Path, default=Path("results/paired_shortfall"))
    args = p.parse_args()
    run(args.dest, args.trials)
