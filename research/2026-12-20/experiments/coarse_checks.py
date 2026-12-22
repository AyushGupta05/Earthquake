"""P203. Independent finite benchmark and checks of the interval calculation."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from experiments.coarse import Problem, solve, upper_bound, two_bounds


def benchmark(case, price=None):
    """LP on original absolute errors, with no splitting by action interval.

    With price=None maximize the smaller of the two class gains, on the
    unnormalized scale of the given table.
    """
    n, k = case.joint.shape
    if price is None and k != 2:
        raise ValueError("Only the two-class tradeoff is tested")
    rows, cols, data, rhs = [], [], [], []
    cost, bounds = [0.]*n, [(case.edges[0], case.edges[-1])]*n

    def variable(c=0., lo=None):
        cost.append(c)
        bounds.append((lo, None))
        return len(cost)-1

    def leq(items, limit):
        for i, v in items:
            rows.append(len(rhs))
            cols.append(i)
            data.append(v)
        rhs.append(limit)

    indices = [[] for _ in range(k)]
    for j, _, ix in case.blocks():
        # All knots of the *unprojected* reference that are inside the
        # interval, plus both ends. Between them the gain is concave.
        lo, hi = case.edges[j:j+2]
        a = case.reference[ix].ravel()
        v = np.unique(np.r_[lo, a[(lo < a) & (a < hi)], hi])
        g = variable(-price[j] if price is not None else 0.)
        indices[j].append(g)
        for y in v:
            terms = [(g, 1.)]
            limit = 0.
            for i in ix:
                z = variable(lo=0.)
                leq([(i, 1.), (z, -1.)], y)
                leq([(i, -1.), (z, -1.)], -y)
                terms.append((z, case.joint[i, j]))
                limit += case.joint[i, j]*np.sum(case.lottery[i]*np.abs(case.reference[i]-y))
            leq(terms, limit)
    if price is None:
        t = variable(-1.)
        for ids in indices:
            leq([(t, 1.)]+[(g, -1.) for g in ids], 0.)
    mat = coo_matrix((data, (rows, cols)), shape=(len(rhs), len(cost))).tocsr()
    result = linprog(cost, mat, rhs, bounds=bounds, method="highs-ds",
                     options=dict(dual_feasibility_tolerance=1.e-9,
                                  primal_feasibility_tolerance=1.e-9))
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun, result.x[:n]


def frontier(case):
    """Independent two-class calculation from the signal box, by fractional allocation."""
    limits = two_bounds(case)
    w = case.joint
    mu = np.sum(case.reference*case.lottery, axis=1)
    x = limits[:, 0].copy()
    # Starting at the lower vector, raise the most favorable high/low ratios
    # until the two gains meet. At either extreme the smaller gain may bind.
    diff = np.sum(w.sum(1)*(mu-x))
    for i in np.argsort(-w[:, 1]/w[:, 0], kind="stable"):
        step = np.clip(diff/w[i].sum(), 0., limits[i, 1]-x[i])
        x[i] += step
        diff -= step*w[i].sum()
    return x, np.array([np.sum(w[:, 0]*(mu-x)), np.sum(w[:, 1]*(x-mu))])


def example(seed, k, kind):
    rng = np.random.default_rng([seed, k, kind])
    n = 10 if kind == 0 else int(rng.integers(2, 11))
    mass = rng.uniform(.2, 1.2, size=(n, k))
    if kind == 1:
        mass[:2] = 1.
    if kind == 2:
        mass = rng.integers(0, 4, size=(n, k)).astype(float)
        mass[np.arange(n), np.arange(n) % k] += 1.
    if kind == 3:
        mass = np.ones_like(mass)
    probs = np.ones(k) if kind in (2, 3) else rng.uniform(.5, 2., size=k)
    edges = np.r_[0., np.cumsum(rng.uniform(.06, 2., size=k))]
    actions = rng.uniform(0., edges[-1], size=(n, 3 if kind != 0 else 1))
    if kind == 2:
        actions[:, 0] = rng.choice(edges, size=n)
    weights = rng.uniform(.1, 2., size=actions.shape)
    blocks = rng.integers(0, 3, size=(n, k)) if kind in (1, 2) else None
    return Problem(edges, mass/mass.sum(), actions, weights, blocks), probs, rng


def check(seed, k, kind):
    problem, price, rng = example(seed, k, kind)
    result = solve(problem, price)
    upper, average = upper_bound(problem, price, result.laws, result.point)
    worst = np.sum(price*problem.gains(result.point))
    optimum, x = benchmark(problem, price)
    attained = np.sum(price*problem.gains(x))
    # Same ambiguity set, different prices. The old opposing law still
    # provides an upper bound, though usually not a tight one.
    changed = rng.uniform(.25, 3., size=k)
    other = solve(problem, changed)
    lower = np.sum(changed*problem.gains(other.point))
    old_bound = upper_bound(problem, changed, result.laws)
    discrepancy = np.ptp([upper, average, worst, optimum, attained])
    if discrepancy > 2.e-8 or lower > old_bound + 1.e-10:
        raise AssertionError((seed, k, kind, discrepancy, lower-old_bound))
    main = dict(seed=seed, classes=k, kind=kind, signals=len(x), blocks=len(result.laws),
                objective=worst, lp=optimum, upper=upper, against_law=average,
                lp_achieved=attained, discrepancy=discrepancy, modified=lower, bound=old_bound)
    pair = None
    if k == 2 and np.all(problem.joint > 0.):
        x, gains = frontier(problem)
        z, _ = benchmark(problem)
        bounds = two_bounds(problem)
        check_x = rng.uniform(bounds[:, 0], bounds[:, 1])
        mu = np.sum(problem.reference*problem.lottery, axis=1)
        check_g = np.sum(problem.joint*(mu-check_x)[:, None], axis=0)*[1., -1.]
        gap = max(abs(z-gains.min()), np.abs(gains-problem.gains(x)).max(),
                  np.abs(check_g-problem.gains(check_x)).max())
        if gap > 2.e-8:
            raise AssertionError((seed, kind, gap))
        pair = dict(seed=seed, kind=kind, minimum=gains.min(), low=gains[0],
                    high=gains[1], lp=z, discrepancy=gap)
    return main, pair


def dependence():
    """A strictly better worst-case value under one law can conceal real damage."""
    # Two signals and equal class frequencies. Lower class weights favor the
    # first signal, higher class weights favor the second. Within the lower
    # class the true label here equals the original forecast for each signal.
    p = Problem([0., 1., 2.], [[.3, .1], [.2, .4]], [.9, .2])
    z = solve(p, np.ones(2))
    g = p.gains(z.point)
    y = np.array([[.9, 1.], [.2, 1.]])
    actual = (p.joint*(np.abs(p.reference-y)-np.abs(z.point[:, None]-y))).sum(0)
    if actual[0] >= 0. or g.sum() <= 0. or actual[0] >= g[0]-1.e-6:
        raise AssertionError("Need genuine dependence sensitivity")
    return pd.DataFrame(dict(signal=[0, 1], old=p.reference[:, 0], selected=z.point,
                             low_truth=y[:, 0], high_truth=y[:, 1],
                             low_mass=p.joint[:, 0], high_mass=p.joint[:, 1])), g, actual


def main(dest):
    start = monotonic()
    rows, pairs = [], []
    for seed in range(2030, 2040):
        for k in range(2, 7):
            for kind in range(4):
                first, second = check(seed, k, kind)
                rows.append(first)
                if second is not None:
                    pairs.append(second)
    frame, theory, measured = dependence()
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [("support", pd.DataFrame(rows)), ("box", pd.DataFrame(pairs)),
                       ("dependence", frame)]:
        data.to_csv(dest/f"{name}.csv", float_format="%.17g", index=False)
        print(name, len(data), data.discrepancy.max() if name != "dependence" else "")
    print("class gains under assumption", theory, "under dependence", measured,
          "elapsed seconds", round(monotonic()-start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/coarse_checks"))
    main(parser.parse_args().dest)
