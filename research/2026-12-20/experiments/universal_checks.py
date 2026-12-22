"""P217. Independent primal checks for the all-price reduction."""
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from experiments.coarse_policy import PRICES, gains_at
from experiments.exchange_numeric import select
from experiments.rank_games import Band, Problem, solve
from experiments.universal_path import Decision, path
from experiments.universal_rank import Design, fit, lower


def direct(design, boxes, price, private):
    """Solve for physical points and absolute errors. No ratio or rank-order oracle."""
    n = len(design.anchor)
    cost = [0.]*n
    bounds = [(design.ends[0], design.ends[-1])]*n
    rows, cols, weights, rhs = [], [], [], []

    def add(indices, values, bound):
        rows.extend([len(rhs)]*len(indices))
        cols.extend(indices)
        weights.extend(values)
        rhs.append(bound)

    def variable(c, low):
        cost.append(c)
        bounds.append((low, None))
        return len(cost)-1

    def error(i, y, c):
        index = variable(c, 0.)
        add([i, index], [1., -1.], y)
        add([i, index], [-1., -1.], -y)
        return index

    a = design.anchor
    constant = 0.
    for j, (q, box) in enumerate(zip(design.knots, boxes)):
        ref = a.clip(design.ends[j], design.ends[j+1])
        b = price[j]*design.mass[:, j]
        constant += private*np.sum(b*abs(a-ref))
        for i in range(n):
            error(i, ref[i], private*b[i])
        variables = [[error(i, y, 0.) for i, y in enumerate(column)] for column in q.T]
        for w, l, r in zip(*box.intervals()):
            v = variable((1.-private)*w, None)
            for k in range(l, r+1):
                add([v]+variables[k], [-1., *b], np.sum(b*abs(a-q[:, k])))
    matrix = coo_matrix((weights, (rows, cols)), shape=(len(rhs), len(cost)))
    ans = linprog(cost, matrix, rhs, bounds=bounds, method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
    if not ans.success:
        raise ArithmeticError(ans.message)
    return constant-ans.fun, ans.x[:n]


def reference(design, bands, price, private):
    """P209 solves a different problem for every price and class."""
    price_mass = design.mass*price
    a = design.anchor
    value = np.sum(price_mass.sum(1)*abs(a-a.clip(design.ends[0], design.ends[-1])))
    for j, (q, box) in enumerate(zip(design.knots, bands)):
        m = price_mass[:, j]
        use = m > 0.
        slope = price_mass[:, :j].sum(1)-price_mass[:, j+1:].sum(1)
        ref = a.clip(design.ends[j], design.ends[j+1])
        if use.any():
            task = Problem(q[use], ref[use], m[use], slope[use]/m[use], private, box)
            value += solve(task).value
        if not use.all():
            end = np.where(slope > 0., design.ends[j], design.ends[j+1])
            value += np.sum((slope*(ref-end))[~use])
    return value


def scenario(seed, d, n=None, m=None, mode=None):
    rng = np.random.default_rng([217, seed, d])
    n = n or int(rng.integers(1, 11))
    m = m or int(rng.integers(1, 9))
    mode = (seed % 6) if mode is None else mode
    a = rng.uniform(-.5, d+.5, n)
    if mode in (1, 3, 4):
        a = np.round(a*4.)/4.
    if d == 2:
        p = (rng.uniform(.02, .98, n) if mode in (0, 2)
             else rng.choice([0., .25, .5, .75, 1.], n))
        if mode == 4:
            p[:] = .5
        probabilities = np.column_stack((p, 1.-p))
    else:
        slope = rng.integers(-4, 5, n)/4.
        weights = np.exp(np.outer(slope, np.arange(d)))
        probabilities = weights/weights.sum(1, keepdims=True)
    q, boxes = [], []
    for j in range(d):
        values = j+np.column_stack([np.zeros(n), np.sort(rng.random((n, m-1)), axis=1),
                                    np.ones(n)])
        q.append(np.round(values*4.)/4. if mode in (1, 3, 4) else values)
        u = np.sort(rng.random((2, m)), axis=1)
        lo, hi = u.min(0), u.max(0)
        if mode in (1, 4):
            lo, hi = np.zeros(m), np.ones(m)
        elif mode == 2:
            lo = hi
        elif mode == 3:
            lo, hi = np.round(4.*lo)/4., np.round(4.*hi)/4.
        boxes.append(Band(lo, hi))
    b = rng.uniform(.05, 1., n)
    return Design(a, probabilities, tuple(q), b/b.sum()), tuple(boxes)


def discrepancy(x, y):
    return np.max(np.abs(np.asarray(x)-np.asarray(y)))


def basic(seed, classes, private, lp=True):
    design, boxes = scenario(seed, classes)
    policy = fit(design, boxes, private)
    dist = policy.issue(design)
    a = design.anchor
    n = len(a)
    rng = np.random.default_rng([seed, 217])
    check = policy.issue(design.part([0]))
    permutation = rng.permutation(n)
    shuffled = design.part(permutation)
    other = fit(shuffled, boxes, private).issue(design)
    row_error = max(discrepancy(x, y[:1]) for x, y in zip(check.atoms, dist.atoms))
    fit_error = max(discrepancy(x, y) for x, y in zip(other.atoms, dist.atoms))
    lower_error, exact_error, old_error, primal_error = 0., 0., 0., 0.
    loose = []
    for x in (a, a[::-1], rng.uniform(-1., classes+1., n)):
        delta = design.gains(boxes, x, private)-lower(policy.constant, design.mass, dist, x)
        lower_error = max(lower_error, -delta.min())
        loose.append(delta.sum())
    prices = [np.ones(classes), 10.**rng.uniform(-2., 2., classes),
              np.geomspace(1.e-2, 1.e2, classes), np.geomspace(1.e2, 1.e-2, classes)]
    for price in prices:
        x = dist.median(price)
        actual = design.gains(boxes, x, private)
        exact_error = max(exact_error, discrepancy(actual, lower(policy.constant, design.mass, dist, x)))
        value = np.sum(actual*price)
        old_error = max(old_error, abs(value-reference(design, boxes, price, private)))
        if lp:
            goal, action = direct(design, boxes, price, private)
            primal_error = max(primal_error, abs(goal-value),
                               abs(goal-np.sum(design.gains(boxes, action, private)*price)))
    errors = [lower_error, exact_error, old_error, primal_error, row_error, fit_error]
    if not np.isfinite(errors).all() or max(errors) > 2.e-7:
        raise ArithmeticError((seed, classes, private, errors))
    return dict(seed=seed, classes=classes, private=private, n=n, gaps=len(boxes[0].lower),
                changes=policy.changes, lp=len(prices) if lp else 0, loose=max(loose),
                violation=lower_error, equality=exact_error, previous=old_error,
                direct=primal_error if lp else np.nan, permutation=fit_error, scalar=row_error)


def curve(seed, private):
    design, boxes = scenario(seed, 2)
    policy = fit(design, boxes, private)
    dist = policy.issue(design)
    frontier = path(policy, design, dist)
    picked, gains = frontier.choose()
    rng = np.random.default_rng([seed, 327])
    gain_error, support_error = 0., 0.

    def issued(plan):
        x = plan.apply(dist, design.anchor)
        z = design.gains(boxes, x, private)
        return np.array([z.sum(), z[1]])

    baseline = np.column_stack([issued(Decision(k)) for k in PRICES])
    grid = gains_at(baseline, select(baseline))
    score = lambda line: max(0., line[0])**2*max(0., line[1])
    grid_value = score(grid)
    error = discrepancy(issued(picked), gains)
    best = score(gains)
    knots = np.column_stack([frontier.overall, frontier.high])
    # Include both endpoints and an interior point on every supported segment.
    for j, k in enumerate(frontier.prices):
        for s in (0., 1., rng.random()):
            expected = (1.-s)*knots[j]+s*knots[j+1]
            actual = issued(Decision(k, s))
            gain_error = max(gain_error, discrepancy(expected, actual))
            error = max(error, score(actual)-best)
        if j in (0, len(frontier.prices)-1):
            lam = np.array([1., k])
            value = reference(design, boxes, lam, private)
            support_error = max(support_error, abs(value-knots[j, 0]-(k-1.)*knots[j, 1]))
    err = max(error, gain_error, grid_value-best, support_error)
    if not np.isfinite(err) or err > 2.e-7:
        raise ArithmeticError((seed, private, err))
    return dict(seed=seed, private=private, n=len(design.anchor), steps=len(frontier.prices),
                best=best, grid=grid_value, advantage=best-grid_value, price=picked.price,
                share=picked.share, overall=gains[0], high=gains[1], line=gain_error,
                support=support_error, gap=err)


def counterexamples():
    """Crossed optima cannot both be attained by any common separable minorant."""
    box = Band.unrestricted(1)
    q = tuple(np.tile([j, j+1.], (2, 1)) for j in range(2))
    a = np.full(2, .5)
    for e in (1.e-3, .01, .05, .125, .25, .4, .49, .499):
        target = .5+e
        f = .25*(1.-2.*e)
        hi = target/(1.-f)
        rho = e/(1.-f)
        # Use unnormalized row masses, which is equivalent to using weights 1+rho_i.
        design = Design(a, [[1., rho], [1., f*rho]], q)
        price = [1., hi/rho]
        before = np.array([.5, .5])
        after = np.array([1., 0.])
        cross1, cross2 = np.array([1., .5]), np.array([.5, 0.])
        errors = []
        for k, z in zip(price, [before, after]):
            lam = np.array([1., k])
            optimum, point = direct(design, [box, box], lam, e)
            errors.extend([discrepancy(point, z),
                           abs(optimum-np.sum(lam*design.gains([box, box], z, e)))])
        g = [design.gains([box, box], x, e)[0] for x in (before, after, cross1, cross2)]
        yield dict(case="private", fraction=e, price=price[1], first=g[0], other=g[1],
                   cross_one=g[2], cross_two=g[3], deficit=g[0]+g[1]-g[2]-g[3],
                   error=max(errors))
    # The rows here violate the order restriction. Evaluate the original
    # absolute-loss game directly, without fitting the proposed reduction.
    for p, q in ((.05, .01), (.10, .02), (.25, .20)):
        # Signal 1 has *both* outer probabilities larger than signal 2.
        # Inside the middle interval the tilt is (right-left)*p or *q.
        price = ((1., 1., 2.), (2., 1., 1.))
        candidate = (np.array([2., 1.]), np.array([1., 2.]))
        errors = []
        for lam, goal in zip(price, candidate):
            slope = (lam[2]-lam[0])*np.array([p, q])
            # Max slope . (x-1.5) - |x1+x2-3|.
            z = linprog([*-slope, 1.], [[1., 1., -1.], [-1., -1., -1.]], [3., -3.],
                        bounds=[(1., 2.), (1., 2.), (0., None)], method="highs-ds")
            if not z.success:
                raise ArithmeticError(z.message)
            errors.append(discrepancy(z.x[:2], goal))
        yield dict(case="unordered", fraction=np.nan, price=p-q, first=0., other=0.,
                   cross_one=-1., cross_two=-1., deficit=2., error=max(errors))


def setcheck(seed, ordered):
    """Enumerate the set function, the modular lower bound and original gains."""
    rng = np.random.default_rng([seed, 127])
    n = 5
    q = rng.uniform(0., 1., (n, 7))
    if ordered:
        q.sort(axis=1)
    if not ordered and seed == 0:
        q = np.array([[1., 0.], [0., 1.]])
        n = len(q)
    a = rng.random(n) if seed else np.full(n, .5)
    sets = np.array(list(product([False, True], repeat=n)), bool)
    cost = np.where(sets[:, :, None], q-a[:, None], a[:, None]-q).clip(min=0.)
    values = np.min(cost.sum(1), axis=1)
    ix = np.arange(len(sets))
    bad = np.max(values[ix[:, None] & ix]+values[ix[:, None] | ix]
                 -values[:, None]-values)
    prefixes = np.r_[0, np.cumsum(2**np.arange(n)[::-1])]
    difference = np.diff(values[prefixes])
    excess = np.max(values[0]+np.sum(sets*difference, axis=1)-values)
    x = rng.random(n)
    direct_value = np.min(np.sum(abs(a[:, None]-q)-abs(x[:, None]-q), axis=0))
    via_sets = np.min(2.*values+np.sum((x-a)*(1.-2.*sets), axis=1))
    return dict(seed=seed, ordered=ordered, submodular_violation=bad, greedy=excess,
                game_error=abs(direct_value-via_sets))


def speed(n, m, mode, repeats=3):
    data, bands = scenario(491, 2, n, m, mode)
    fit_time, issue_time, curve_time = [], [], []
    for _ in range(repeats):
        t = perf_counter()
        model = fit(data, bands)
        u = perf_counter()
        dist = model.issue(data)
        v = perf_counter()
        frontier = path(model, data, dist)
        pick, estimate = frontier.choose()
        w = perf_counter()
        fit_time.append(u-t)
        issue_time.append(v-u)
        curve_time.append(w-v)
    actual = data.gains(bands, pick.apply(dist, data.anchor))
    err = discrepancy([actual.sum(), actual[1]], estimate)
    return dict(n=n, gaps=m, mode=mode, keys=len(np.unique(data.key)), changes=model.changes,
                windows=sum(len(r.windows) for r in model.rules), segments=len(frontier.prices),
                repeats=repeats, fit_seconds=np.median(fit_time), all_laws_seconds=np.median(issue_time),
                path_seconds=np.median(curve_time), error=err)


def run(dest):
    dest.mkdir(exist_ok=True, parents=True)

    def save(name, lines):
        d = pd.DataFrame(lines)
        d.to_csv(dest/(name+".csv"), float_format="%.17g", index=False)
        return d

    settings = [(2, e) for e in (0., .5, .75, 1.)]+[(3, 0.), (5, 0.)]
    test = save("direct", [basic(i, d, e, i < 48) for d, e in settings for i in range(144)])
    print(test[["violation", "equality", "previous", "direct", "permutation", "scalar"]].max())
    lines = save("frontier", [curve(i, e) for e in (0., .5, .75, 1.) for i in range(144)])
    print(lines.groupby("private")[["advantage", "line", "support", "gap"]].max())
    acts = save("crossed", counterexamples())
    sub = save("subsets", [setcheck(i, flag) for i in range(128) for flag in (False, True)])
    print(sub.groupby("ordered")[["submodular_violation", "greedy", "game_error"]].max())
    if (acts.error.max() > 1.e-7 or acts.deficit.min() <= 0. or sub.game_error.max() > 1.e-7
            or sub.loc[sub.ordered, ["greedy", "submodular_violation"]].max().max() > 1.e-7):
        raise ArithmeticError("Failed structural check")
    times = save("timing", [speed(n, m, mode) for n, m in
                 ((256, 8), (2048, 8), (2048, 32), (2048, 128), (24000, 32)) for mode in (0, 5)])
    if not np.isfinite(times.error).all() or times.error.max() > 1.e-7:
        raise ArithmeticError("Failed path on a larger problem")
    print(times.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/universal_checks"))
    run(parser.parse_args().dest)
