"""P224. A direct epigraph LP for small cases, independent of separation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from experiments.path_aggregate import Discrepancy, Regret, optimize, pool
from experiments.path_learning import defect
from experiments.path_validation import anchors, center, distribution
from experiments.universal_checks import direct, scenario
from experiments.universal_path import Decision, geometry
from experiments.universal_rank import fit


def original(d, bands, models):
    """Directly impose every relevant price and window-rank inequality.

    Variables are simplex weights, the maximum regret, each absolute
    error and the worst loss difference per window per tested price.
    """
    m = len(models)
    cost = [0.]*m+[1.]
    bounds = [(0., 1.)]*m+[(0., None)]
    ii, jj, vv, rhs = [], [], [], []

    def variable(low=None):
        cost.append(0.)
        bounds.append((low, None))
        return len(cost)-1

    def add(row, upper):
        for col, v in row:
            ii.append(len(rhs))
            jj.append(col)
            vv.append(v)
        rhs.append(upper)

    weight = np.arange(m)
    cut = geometry(models[0])[1]
    keys = np.unique(cut[(cut >= 1.) & np.isfinite(cut)])
    tests = [(1., 0., .5)]
    for k in keys:
        tests.extend([(k, 0., k/(1.+k)), (k, 1., k/(1.+k))])
    tests.append((keys[-1] if len(keys) else 1., 1., 1.))
    for k, side, t in tests:
        price = np.array([1.-t, t])
        best, _ = direct(d, bands, price, 0.)
        reports = np.column_stack([Decision(k, side).apply(z) for z in models])
        line = [(m, -1.)]
        for c, (q, band) in enumerate(zip(d.knots, bands)):
            b = price[c]*d.mass[:, c]
            # One constrained absolute value per observation and rank.
            errors = np.empty(q.shape, int)
            for i, h in np.ndindex(q.shape):
                v = variable(0.)
                errors[i, h] = v
                add([(v, -1.), *zip(weight, reports[i])], q[i, h])
                add([(v, -1.), *zip(weight, -reports[i])], -q[i, h])
            for p, left, right in zip(*band.intervals()):
                v = variable()
                line.append((v, p))
                for h in range(left, right+1):
                    add([(v, -1.), *zip(errors[:, h], b)], np.sum(b*abs(q[:, h]-d.anchor)))
        add(line, -best)
    A = coo_matrix((vv, (ii, jj)), shape=(len(rhs), len(cost)))
    ans = linprog(cost, A, rhs, [np.r_[np.ones(m), np.zeros(len(cost)-m)]], [1.],
                  bounds=bounds, method="highs-ds", options=dict(
                      primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9))
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans.fun, ans.x[:m], len(tests)


def check(seed):
    rng = np.random.default_rng([224, seed])
    d, b = scenario(seed, 2, 1+seed % 5, 1+(seed//5) % 3)
    examples = [anchors(d, b), center(d, b)]
    for _ in range(3):
        atoms = [i+np.sort(rng.random(x.shape), axis=1)
                 for i, x in enumerate(examples[0].atoms)]
        examples.append(distribution(d, b, atoms))
    if seed % 4 == 0:
        examples.append(fit(d, b).issue(d))
    if seed % 5 == 2:
        examples.append(examples[0])
    answer, weights, tests = original(d, b, examples)
    z = Regret(d, b, examples)
    q = Discrepancy(d, b, examples)
    first, second = optimize(z), optimize(q)
    gaps = [abs(answer-first.value), abs(answer-z.evaluate(weights)[0])]
    error = 0.
    for a in [first.weights, second.weights, *rng.dirichlet(np.ones(len(examples)), 12)]:
        e = defect(d, b, pool(d, b, examples, a))
        for task, result in ((z, first), (q, second)):
            active, _ = task.evaluate(a)
            error = max(error, np.max(np.einsum("ij,j->i", result.planes, a))-active,
                        result.lower-active)
        error = max(error, abs(max(e[1], e.mean())-q.evaluate(a)[0]),
                    z.evaluate(a)[0]-q.evaluate(a)[0])
    if max(*gaps, first.gap, second.gap, error) > 1.e-7:
        raise AssertionError("Aggregation checks failed")
    return dict(seed=seed, prices=tests, original=answer, solution=first.value,
                lower=first.lower, independent=max(gaps), violation=error,
                planes=len(first.planes), defect_planes=len(second.planes),
                gap=first.gap, defect_gap=second.gap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/path_aggregate"))
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame([check(i) for i in range(90)])
    print(table.max())
    table.to_csv(args.dest/"direct.csv", index=False, float_format="%.17g")
