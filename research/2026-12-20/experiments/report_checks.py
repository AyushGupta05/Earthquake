"""Independent checks of single-report coverage, optimal grids and two batches."""
import argparse
from itertools import product
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.report_grid import (approximate_batch, cell_error, cell_grid, coverage,
                                     first_batch, fixed_errors, fixed_grid, intersections,
                                     last_batch, values)


def simultaneous(b, a):
    """Use the primal problem only. Search every pair and its equal-loss kink."""
    v = b[None, :, :]-a[:, None, :]
    best = v.max(axis=2).min(axis=1)
    x = v[:, :, 0]-v[:, :, 1]
    i, j = np.triu_indices(len(b), 1)
    r, s = np.nonzero(x[:, i]*x[:, j] < 0.)
    weight = -x[r, j[s]]/(x[r, i[s]]-x[r, j[s]])
    both = weight*v[r, i[s], 0]+(1.-weight)*v[r, j[s], 0]
    np.minimum.at(best, r, both)
    return best.max()


def coverage_trial(rng, trial):
    n = int(rng.integers(2, 30))
    p = rng.random((n, 2))
    kind = trial % 4
    if kind == 0:
        p = np.round(p*4)/4.
    if kind == 1:
        p = np.stack([p[:, 0]**2, (1.-p[:, 0])**2], axis=1)
    if kind == 2:
        p[:, 1] = 1.-p[:, 0]
    k = int(rng.integers(1, n))
    out = coverage(p[:k], p[k:])
    primal = simultaneous(p[:k], p)
    q = np.r_[0., np.sort(rng.random(11)), 1.]
    d = values(p[:k], q).min(axis=1)-values(p, q).min(axis=1)
    grid = .75*(d[0]+d[-1])+np.diff(q).dot((d[1:]+d[:-1])/2)+.25*np.diff(q).max()**2
    excess = max(out.delta**2-min(4.*out.uniform, 2.5*out.designed,
                                   2.5*out.alternative, grid), 0.)
    if max(excess, abs(primal-out.delta)) > 1.e-11:
        raise ArithmeticError("Simultaneous risk or mean regret check failed")
    return dict(trial=trial, family=kind, n=n, returned=k, simultaneous=primal,
                delta=out.delta, price=out.price, uniform=out.uniform,
                designed=out.designed, alternative=out.alternative, mesh=grid,
                discrepancy=abs(primal-out.delta), violation=excess)


def direct_lp(prices, t, z=None):
    """Choose *all* answers and a missing comparator. Enforce joint optimality.

    In a unit cell with switch mean z the given lines are (0,1-z) and (z,0).
    The last coordinate in the program is the guaranteed missing improvement.
    """
    n = len(prices)
    d = 2*(n+1)+1
    obj = np.zeros(d)
    obj[-1] = -1.
    rows = []
    for i, q in enumerate(prices):
        for j in range(n+1):
            if j != i:
                row = np.zeros(d)
                row[2*i:2*i+2] = [1.-q, q]
                row[2*j:2*j+2] = [q-1., -q]
                rows.append(row)
        row = np.zeros(d)
        row[-3:] = [1.-t, t, 1.]
        row[2*i:2*i+2] = [t-1., -t]
        rows.append(row)
    bounds = [(0., 1.)]*d
    if z is not None:
        if prices[0] != 0. or prices[-1] != 1.:
            raise ValueError("Missing conditioning points")
        bounds[:2] = [(0., 0.), (1.-z, 1.-z)]
        bounds[2*n-2:2*n] = [(z, z), (0., 0.)]
    fit = linprog(obj, A_ub=rows, b_ub=np.zeros(len(rows)), bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1.e-9,
                           "dual_feasibility_tolerance": 1.e-9})
    if not fit.success:
        raise ArithmeticError(fit.message)
    return -fit.fun


def formula(prices, t, z=None):
    i = np.searchsorted(prices, t)
    if i == 0 or i == len(prices):
        x = prices[0] if i == 0 else prices[-1]
        return abs(x-t)/max(x, 1.-x)
    l, u = prices[i-1:i+1]
    if u == t:
        return 0.
    f = 1./max(t, 1.-t) if z is None else min(z/t, (1.-z)/(1.-t))
    return (t-l)*(u-t)*f/(u-l)


def lp_trial(rng, trial, conditional):
    k = int(rng.integers(0 if conditional else 1, 9))
    q = np.sort(rng.choice(np.arange(1, 1000), k, replace=False))/1000.
    z = None
    if conditional:
        q = np.r_[0., q, 1.]
        z = [rng.random(), .5, rng.random(), .25, 0., 1., rng.random(), rng.random()][trial % 8]
    t = [0., 1., *rng.random(5), rng.choice(q)][trial % 8]
    theory = formula(q, t, z)
    oracle = direct_lp(q, t, z)
    delta = abs(theory-oracle)
    if delta > 1.e-7:
        raise ArithmeticError("Adversarial program disagrees with formula")
    return dict(trial=trial, queries=len(q), t=t, z=z, radius=theory, optimum=oracle,
                discrepancy=delta)


def grid_trial(n, endpoints):
    q = fixed_grid(n, endpoints)
    equal = (np.linspace(0., 1., n) if endpoints else (np.arange(n)+.5)/n)
    proposed = fixed_errors(q)
    initial = fixed_errors(equal)
    active = proposed[1:-1] if endpoints else proposed
    if np.ptp(active) > 1.e-12 or initial.max()+1.e-12 < proposed.max():
        raise ArithmeticError("Unequal or suboptimal fixed query design")
    if endpoints:
        np.testing.assert_allclose(cell_grid(n-2, .5), q, atol=1.e-12, rtol=0.)
    return dict(n=n, endpoints=endpoints, radius=proposed.max(), equal=initial.max(),
                scaled=n*proposed.max(), spread=np.ptp(active))


def query(rng, p, prices, tolerance):
    m = values(p, prices)
    # Independently select any nearly optimal, feasible report.
    return p[[rng.choice(np.flatnonzero(row <= row.min()+tolerance)) for row in m]]


def support_error(answers, all_pairs):
    # Between crossings of the library the gap is convex.
    q = np.r_[0., intersections(answers), 1.]
    return float((values(answers, q).min(axis=1)-values(all_pairs, q).min(axis=1)).max())


def batch_trial(rng, trial):
    n = int(rng.integers(3, 30))
    q = first_batch(n)
    k = n-len(q)
    count = int(rng.integers(3, 85))
    x = rng.random(count)
    mode = trial % 4
    if mode == 0:
        p = np.stack([x*x, (1.-x)**2], axis=1)
    elif mode == 1:
        p = np.round(rng.random((count, 2))*12)/12.
    else:
        gains = rng.dirichlet(np.full(count, [.1, 2.][mode-2]))
        t = np.sort(x)
        p = np.stack([np.r_[0., (gains*t).cumsum()],
                      np.r_[(gains*(1.-t))[::-1].cumsum()[::-1], 0.]], axis=1)
    original = query(rng, p, q, 0.)
    exact = last_batch(q, original, k)
    ans = np.vstack([original, query(rng, p, exact.new, 0.)])
    loss = support_error(ans, p)
    c = 4./log(2.)
    cells = len(q)-1
    budget = 2./(cells*(c*(k+1)-(c-4.)*cells))
    tol = float(10.**rng.uniform(-5., -1.))
    noisy = query(rng, p, q, tol)
    approx = approximate_batch(q, noisy, k, tol)
    observed = np.vstack([noisy, query(rng, p, approx.new, tol)])
    cost = support_error(observed, p)
    bound = 2.*tol+1./(2.*cells*k)
    excess = max(0., loss-exact.bound, exact.bound-budget, cost-approx.bound, approx.bound-bound)
    if excess > 1.e-11 or len(ans) != n or len(observed) != n:
        raise ArithmeticError("Batch design failed")
    return dict(trial=trial, family=mode, n=n, first=len(q), exact_loss=loss,
                conditional=exact.bound, universal=budget, tolerance=tol,
                inexact_loss=cost, inexact_bound=approx.bound, simple_bound=bound,
                violation=excess)


def allocation_trial(rng, trial):
    """Enumerate all budgets for three cells. Include uneven and tiny masses."""
    q = np.r_[0., np.sort(rng.uniform(.05, .95, 2)), 1.]
    z = rng.uniform(.01, .99, 3)
    t = q[:-1]+np.diff(q)*z
    mass = rng.dirichlet([.7]*3)
    first = np.stack([np.r_[0., (mass*t).cumsum()],
                      np.r_[(mass*(1.-t))[::-1].cumsum()[::-1], 0.]], axis=1)
    k = int(rng.integers(1, 11))
    table = []
    spread, excess = 0., 0.
    for u in z:
        row = []
        for r in range(k+1):
            grid = cell_grid(r, u)
            f = cell_error(grid, u)
            row.append(f)
            active = []
            for l, v in zip(grid, grid[1:]):
                price = np.clip(u, (l*v)**.5, 1.-((1.-l)*(1.-v))**.5)
                active.append(formula([l, v], price, u))
            spread = max(spread, np.max(np.abs(np.array(active)-f)))
            excess = max(excess, f-1./(4.+4.*r/log(2.)))
        table.append(row)
    cost = np.asarray(table)*(mass*np.diff(q))[:, None]
    check = min(max(cost[i, j] for i, j in enumerate(alloc))
                for alloc in product(range(k+1), repeat=3) if sum(alloc) == k)
    got = last_batch(q, first, k)
    if max(excess, spread, abs(got.bound-check)) > 1.e-10:
        raise ArithmeticError("Conditional allocation failed")
    return dict(trial=trial, new=k, oracle=check, returned=got.bound,
                discrepancy=abs(got.bound-check), spread=spread, violation=excess)


def run(folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(229230231)
    sets = [("coverage", coverage_trial, n, ()), ("fixed_lp", lp_trial, n, (False,)),
            ("cell_lp", lp_trial, n, (True,)), ("batches", batch_trial, n, ()),
            ("allocation", allocation_trial, 128, ())]
    for name, proc, rows, args in sets:
        df = pd.DataFrame([proc(rng, i, *args) for i in range(rows)])
        df.to_csv(folder/(name+".csv"), index=False, float_format="%.17g")
        print(name, len(df), df.max(numeric_only=True).to_dict(), flush=True)
    df = pd.DataFrame([grid_trial(i, forced) for forced in [False, True]
                       for i in range(1+int(forced), 129)])
    df.to_csv(folder/"grids.csv", index=False, float_format="%.17g")
    print("grids", len(df), df.spread.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/report_checks"))
    parser.add_argument("--trials", type=int, default=1024)
    opts = parser.parse_args()
    run(opts.dest, opts.trials)
