"""P205. Verification of the binary decomposition and the conditional CDF sweep."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from experiments import conditional_cuts as binary
from experiments.coarse import Problem, solve as common
from experiments.coarse_checks import example
from experiments.interval_transfer import scan, solve, attained, fractions


def benchmark(problem, price, share):
    """LP over *original* scalar decisions without any binary reduction.

    Use one independent epigraph per common law and one per private law.
    Between adjacent baseline knots the gain is concave in the outcome, so
    only those knots and the interval endpoints can be worst.
    """
    if problem.reference.shape[1] != 1:
        raise ValueError("Expected a deterministic comparator")
    b = problem.priced(price)
    n = len(b)
    a = problem.reference[:, 0]
    e = fractions(share, b.shape)
    c, bounds = [0.]*n, [(problem.edges[0], problem.edges[-1])]*n
    rhs, row, col, val = [], [], [], []

    def variable(cost, lower):
        c.append(cost)
        bounds.append((lower, None))
        return len(c)-1

    def add(idx, data, upper):
        row.extend([len(rhs)]*len(idx))
        col.extend(idx)
        val.extend(data)
        rhs.append(upper)

    def game(j, ix, mass):
        if not np.any(mass > 0.):
            return
        g = variable(-1., None)
        for y in problem.knots(j, ix):
            ids = []
            for i in ix:
                z = variable(0., 0.)
                add([i, z], [1., -1.], y)
                add([i, z], [-1., -1.], -y)
                ids.append(z)
            add([g]+ids, [1., *mass], np.sum(mass*abs(a[ix]-y)))

    for j, _, ix in problem.blocks():
        game(j, ix, b[ix, j]*(1.-e[ix, j]))
        for i in ix:
            game(j, np.array([i]), np.array([b[i, j]*e[i, j]]))
    A = coo_matrix((val, (row, col)), shape=(len(rhs), len(c))).tocsr()
    result = linprog(c, A, rhs, bounds=bounds, method="highs-ds",
                     options=dict(primal_feasibility_tolerance=1.e-9,
                                  dual_feasibility_tolerance=1.e-9))
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun, result.x[:n]


def scenarios(seed, k, kind, all_modes=False):
    raw, price, rng = example(seed, k, kind)
    p = Problem(raw.edges, raw.joint, raw.reference[:, 0], groups=raw.groups)
    shape = p.joint.shape
    settings = {"shared":0., "private":1., "small":.1, "half":.5,
                "variable":rng.random(shape), "ties":rng.choice([0., .1, .25, .5, 1.], shape)}
    rows = []
    for mode, e in settings.items():
        action, value = solve(p, price, e)
        got = np.sum(price*attained(p, action, e))
        tests = [value, got]
        optimum, exact = np.nan, np.nan
        if all_modes or mode == ("small", "variable", "ties", "half")[kind]:
            optimum, x = benchmark(p, price, e)
            exact = np.sum(price*attained(p, x, e))
            tests += [optimum, exact]
        if mode == "shared":
            q = common(p, price)
            tests.append(np.sum(price*p.gains(q.point)))
        delta = np.ptp(tests)
        if delta > 2.e-8 or value < -1.e-9:
            raise AssertionError((seed, k, kind, mode, tests))
        rows.append(dict(seed=seed, classes=k, kind=kind, mode=mode, signals=len(action),
                         value=value, achieved=got, lp=optimum, lp_achieved=exact, gap=delta))
    return rows


def cuts(seed, variant, n):
    rng = np.random.default_rng([seed, 205, variant, n])
    a, w = rng.random((2, n))
    w = (w+.2)/n
    c = rng.uniform(-1.5, 1.5, size=n)
    e = rng.uniform(.01, .99)
    M, h = binary.diameter(n, e)
    test = np.nan
    if variant == 0:
        g = binary.Game.block(0., 1., w, c, a, M, h)
        z = scan(a, w, c, e, 0., 1.)
        test = z.value
        attained_score = binary.solve(g, evaluate=z.point)
    else:
        # Arbitrary directed bounds, then a set with unequal marginal slopes.
        h = rng.uniform(.02, .8, size=len(h))
        if variant == 2:
            M = M*rng.uniform(.25, 1.75, size=M.shape)
        knots = np.linspace(0., 1., 6)
        B = np.sort(rng.random((len(knots)-1, n)), axis=0)
        g = binary.Game(knots, B, w, c, M, h)
        attained_score = np.nan
    linked, x, _ = binary.solve(g, True)
    independent, y, _ = binary.solve(g, False)
    left, right = (binary.solve(g, evaluate=u) for u in (x, y))
    gap = np.ptp([linked, independent, left, right]+([test, attained_score] if not variant else []))
    if gap > 2.e-8:
        raise AssertionError((seed, n, variant, gap))
    return dict(seed=seed, signals=n, variant=variant, linked=linked, independent=independent,
                linked_action=left, independent_action=right, fast=test, fast_action=attained_score,
                gap=gap)


def inserted(seed, n=64):
    rng = np.random.default_rng([205, seed])
    a = rng.uniform(.01, .99, size=n+1)
    w = rng.uniform(.1, 1., size=n+1)
    c = rng.uniform(-1.3, 1.3, size=n+1)
    e = rng.uniform(.01, .45, size=n+1)
    fitted = scan(a[:-1], w[:-1], c[:-1], e[:-1], 0., 1.)
    prediction = float(fitted.curve.issue(a[-1], c[-1], e[-1]))
    w[-1] = 1.e-5
    full = scan(a, w, c, e, 0., 1.)
    delta = abs(full.point[-1]-prediction)
    if delta > 1.e-6:
        raise AssertionError((seed, delta))
    return dict(seed=seed, signals=n, predicted=prediction, augmented=full.point[-1], gap=delta)


def time_scan(n):
    rng = np.random.default_rng([205, n])
    a = rng.random(n)
    w = rng.uniform(.5, 1.5, size=n)
    c = rng.uniform(-1.3, 1.3, size=n)
    timings = []
    for _ in range(3):
        start = monotonic()
        fitted = scan(a, w, c, .1, 0., 1.)
        duration = monotonic()-start
        start = monotonic()
        q = fitted.curve.issue(a, c, .1)
        timings.append([duration, monotonic()-start])
    fit, apply = np.median(timings, axis=0)
    return dict(signals=n, fit=fit, apply=apply, order_changes=len(fitted.curve.levels),
                value=fitted.value/w.sum(), mean_discrepancy=np.mean(np.abs(q-fitted.point)))


def run(dest):
    dest.mkdir(exist_ok=True, parents=True)
    support, binary_tests, inputs = [], [], []
    for seed in range(2050, 2060):
        for k in range(2, 7):
            for i in range(4):
                support.extend(scenarios(seed, k, i))
        for n in (3, 5, 8, 10):
            for v in range(3):
                binary_tests.append(cuts(seed, v, n))
        for n in (32, 64, 128, 512, 2048):
            inputs.append(inserted(seed, n))
    bad = binary.crossing()
    issue = []
    for linked in (True, False):
        value, x, u = binary.solve(bad, linked)
        issue.append(dict(linked=linked, optimum=value, actual=binary.solve(bad, True, x),
                          **{f"q{i}":v for i, v in enumerate(x)},
                          **{f"u{i}":v for i, v in enumerate(u.ravel())}))
    for key, data in (("support", support), ("cuts", binary_tests), ("inductive", inputs),
                      ("overlap", issue), ("runtime", [time_scan(2**k) for k in range(8, 19, 2)])):
        frame = pd.DataFrame(data)
        print(key, len(frame), frame.gap.max() if "gap" in frame else frame.to_string(index=False))
        frame.to_csv(dest/(key+".csv"), index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/interval_checks"))
    run(parser.parse_args().dest)
