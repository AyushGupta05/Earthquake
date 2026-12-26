"""P210. Check the common-rank calculation against original absolute losses."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from experiments.rank_games import Band, Problem, solve


def direct(p):
    """Primal benchmark. Work with actual physical actions and absolute distances.

    Each vertex of the band transport polytope chooses a rank for every
    interval of the uniform probability coordinate. The adverse payoff is
    separable over these intervals. No isotonic solution is supplied.
    """
    q, a, b, c, e = p.knots, p.anchor, p.mass, p.score, p.private
    n, k = q.shape
    w = b*(1.-e)
    costs = list(b*c)
    bounds = list(zip(q[:, 0], q[:, -1]))
    rhs, rows, cols, values = [], [], [], []

    def add(idx, coef, limit):
        rows.extend([len(rhs)]*len(idx))
        cols.extend(idx)
        values.extend(coef)
        rhs.append(limit)

    def variable(cost, lower=None):
        costs.append(cost)
        bounds.append((lower, None))
        return len(costs)-1

    def error(i, truth, cost):
        g = variable(cost, 0.)
        add([i, g], [1., -1.], truth)
        add([i, g], [-1., -1.], -truth)
        return g

    for i in range(n):
        error(i, a[i], b[i]*e[i])
    ids = [[error(i, q[i, j], 0.) for i in range(n)] for j in range(k)]
    for length, begin, end in zip(*p.band.intervals()):
        cap = variable(length)
        for j in range(begin, end+1):
            add([cap]+ids[j], [-1., *w], np.sum(w*abs(a-q[:, j])))
    mat = coo_matrix((values, (rows, cols)), shape=(len(rhs), len(costs)))
    ans = linprog(costs, mat, rhs, bounds=bounds, method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
    if not ans.success:
        raise ArithmeticError(ans.message)
    x = ans.x[:n].clip(q[:, 0], q[:, -1])
    if np.max(abs(x-ans.x[:n])) > 1.e-9:
        raise ArithmeticError("Infeasible primal action")
    return float(np.sum(b*c*a)-ans.fun), x


def scenario(seed, mode, n=None, k=None):
    rng = np.random.default_rng([seed, 210, mode])
    n = n or int(rng.integers(2, 13))
    k = k or int(rng.integers(1, 8))
    a = rng.random(n)
    b = rng.random(n)+.02
    c = rng.uniform(-1.5, 1.5, n)
    q = np.column_stack([np.zeros(n), np.sort(rng.random((n, k-1)), axis=1), np.ones(n)])
    z = np.sort(rng.random((2, k)), axis=1)
    lo, hi = z.min(0), z.max(0)
    e = rng.random(n)
    if mode in (0, 1, 2):
        e = np.full(n, [0., .25, 1.][mode])
        lo, hi = np.zeros(k), np.ones(k)
    if mode == 4:
        hi = lo
    if mode in (5, 6, 7):
        q = np.round(4.*q)/4.
        a = np.round(4.*a)/4.
        c = rng.integers(-5, 6, size=n)/4.
        e = rng.choice([0., .25, .5, 1.], n) if mode != 5 else np.zeros(n)
        b = rng.integers(1, 5, n)
        lo, hi = np.round(4.*lo)/4., np.round(4.*hi)/4.
        if mode == 7:
            hi = np.ones(k)
            lo = np.zeros(k)
    return Problem(q, a, b/b.sum(), c, e, Band(lo, hi))


def test_case(seed, mode, lp=True):
    p = scenario(seed, mode)
    fit = solve(p)
    actual, independent = fit.value, fit.independent
    q = fit.rule.predict(p.knots, p.anchor, p.score, p.private)
    first = fit.rule.predict(p.knots[:1], p.anchor[:1], p.score[:1], p.private[:1])
    delta = max(abs(q-fit.point).max(), abs(q[0]-first[0]))
    if lp:
        value, x = direct(p)
        primal = p.worst(x)
    else:
        value, primal = np.nan, np.nan
    error = np.nanmax([abs(value-actual), abs(primal-actual), fit.discrepancy, delta])
    if error > 2.e-8 or actual < independent-1.e-9:
        raise AssertionError((seed, mode, error))
    return dict(seed=seed, mode=mode, n=len(q), gaps=len(p.band.lower), optimal=actual,
                independent=independent, order_loss=actual-independent, lp=value,
                lp_attained=primal, discrepancy=fit.discrepancy, point=delta, gap=error)


def derivative(seed):
    p = scenario(seed, 0)
    i = int(np.argmax(p.mass))
    fit = solve(p)
    h = 1.e-6
    slope = p.mass[i]*(p.anchor[i]-fit.point[i])
    def at(delta):
        c = p.score.copy()
        c[i] += delta
        return solve(Problem(p.knots, p.anchor, p.mass, c, p.private, p.band)).value
    left, right = (fit.value-at(-h))/h, (at(h)-fit.value)/h
    if slope < left-5.e-8 or slope > right+5.e-8:
        raise ArithmeticError("Point not a subgradient")
    return dict(seed=seed, left=left, slope=slope, right=right, error=abs((right+left)/2.-slope))


def obstruction():
    return Problem([[0., 1., 1.], [0., 0., 1.]], [0., 1.], [1., 1.],
                   [-.5, .5], 0., Band.unrestricted(2))


def timing(n, k, repeats):
    p = scenario(100, 3, n, k)
    build, issue = [], []
    for _ in range(repeats):
        start = perf_counter()
        fit = solve(p)
        build.append(perf_counter()-start)
        start = perf_counter()
        fit.rule.predict(p.knots, p.anchor, p.score, p.private)
        issue.append(perf_counter()-start)
    return dict(n=n, gaps=k, repeats=repeats, fit_seconds=np.median(build),
                apply_seconds=np.median(issue), discrepancy=fit.discrepancy)


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    def write(name, data):
        table = pd.DataFrame(data)
        table.to_csv(folder/(name+".csv"), index=False, float_format="%.17g")
        return table
    a = write("support", [test_case(i, m, i < 64) for i in range(256) for m in range(8)])
    print(a.groupby("mode").agg({"lp":"count", "order_loss":"max", "gap":"max"}))
    b = write("derivative", [derivative(i) for i in range(192)])
    print("Largest central difference", b.error.max())
    p = obstruction()
    f = solve(p)
    write("obstruction", [dict(value=f.value, individual=f.independent,
                               direct=direct(p)[0], first=f.point[0], second=f.point[1])])
    z = write("timing", [timing(n, k, 3) for n in (1024, 8192, 32768) for k in (8, 32, 64)])
    print(z.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/rank_checks"))
    run(parser.parse_args().out)
