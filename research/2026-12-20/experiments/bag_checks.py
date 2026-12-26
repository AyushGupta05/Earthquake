"""Independent finite checks for P126, using permutations and direct linear programs."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.bag_frontier import Frontier, Order


def permutations(group, weights):
    links = np.repeat(np.arange(len(group)), weights)
    bins = [np.flatnonzero(group[links] == k) for k in np.unique(group)]
    choices = [sorted(set(itertools.permutations(links[idx]))) for idx in bins]
    for config in itertools.product(*choices):
        moved = links.copy()
        for idx, order in zip(bins, config):
            moved[idx] = order
        yield links, moved


def scores(operator, g):
    z, b, h, w = operator
    x = g[z]
    return np.stack((np.sum((b-abs(b-x))*w, axis=1), np.sum(h*x*w, axis=1)), axis=-1)


def assignments(cell, group, count, b, h, uncertainty):
    links, moved = zip(*permutations(group, count))
    i = links[0]
    pairs = np.c_[links, moved]
    weights = np.repeat([1.-uncertainty, uncertainty], len(i))/len(i)
    return cell[np.r_[i, i]], b[pairs], h[pairs], weights


def optimize(operator, order, p=None, scales=None):
    """A variable for every cell and every possible cell-label absolute error."""
    z, b, h, w = operator
    n = order.n
    # Auxiliary variable for each |g_i-b_j|, reuse across assignments.
    knots, ix = np.unique(b, return_inverse=True)
    ix = ix.reshape(b.shape)
    size = len(knots)*n
    length = n+size+1
    A, rhs = [], []
    for i, j in zip(*np.nonzero(order.reach & ~np.eye(n, dtype=bool))):
        row = np.zeros(length)
        row[i], row[j] = 1., -1.
        A.append(row)
        rhs.append(0.)
    for i in range(n):
        for j, v in enumerate(knots):
            for direction in (-1., 1.):
                row = np.zeros(length)
                row[i], row[n+i*len(knots)+j] = direction, -1.
                A.append(row)
                rhs.append(direction*v)
    for x, y, t in zip(b, h, ix):
        loss = np.bincount(z*len(knots)+t, w, minlength=size)
        high = np.bincount(z, w*y, minlength=n)
        if scales is None:
            A.append(np.r_[-p*high, loss, 1.])
            rhs.append(x@w)
        else:
            A.extend([np.r_[np.zeros(n), loss, scales[0]],
                      np.r_[-high, np.zeros(size), scales[1]]])
            rhs.extend([x@w, 0.])
    ans = linprog(np.r_[np.zeros(n+size), -1.], A, rhs,
                  bounds=[(0., 1.)]*(n+size)+[(None, None)])
    if not ans.success:
        raise ArithmeticError(ans.message)
    return -ans.fun


def fixed_program(op, order):
    """Minimize the most optimistic ordinary or high gain over all fixed couplings."""
    _, b, _, _ = op
    # Binary upper sets suffice to test simultaneous assignment of the high mark.
    # For the ordinary gain we also need a fraction at each response knot.
    values = np.unique(np.r_[0., b.ravel(), 1.])
    constraints = []
    for mask in order.top:
        last = None
        for t in values:
            if last is not None:
                # Feasible policies with increments on just this threshold interval.
                current = scores(op, np.where(mask, t, last))
                constraints.extend((current-current.min(axis=0)).T)
            last = t
    s = np.array(constraints)
    ans = linprog(np.r_[np.zeros(len(b)), 1.], np.c_[s, -np.ones(len(s))], np.zeros(len(s)),
                  A_eq=[np.r_[np.ones(len(b)), 0.]], b_eq=[1.])
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans.fun


def defect(front):
    """Measure failure of modularity for every threshold and the high-label reward."""
    n = front.order.codes
    a, b = np.triu_indices(len(n), 1)
    union = front.order.index(n[a] | n[b])
    both = front.order.index(n[a] & n[b])
    all_scores = np.vstack((front.ordinary, front.high))
    diff = all_scores[:, union]+all_scores[:, both]-all_scores[:, a]-all_scores[:, b]
    if diff.min() < -1.e-10:
        raise ArithmeticError("Negative lattice difference")
    return float(diff.max())


def trial(seed):
    rng = np.random.default_rng(17067+seed)
    n = int(rng.integers(2, 6))
    edges = [(i, j) for i in range(n) for j in range(i+1, n) if rng.random() < .25]
    poset = Order(n, edges)
    items = int(rng.integers(3, 7))
    cell = rng.integers(n, size=items)
    counts = np.ones(items, dtype=int)
    counts[0] += int(rng.integers(2))
    group = rng.integers(3, size=items)
    # Seven equal units in a single group is slow to enumerate.
    if len(set(group)) == 1:
        group[-1] = 4
    b = rng.integers(5, size=items)*.25
    high = (b == 1.) & (rng.random(items) < .7)
    if seed % 3:
        high[0], b[0] = True, 1.
    eta = (0., .2, .5, 1., 1.)[seed % 5]
    op = assignments(cell, group, counts, b, high, eta)
    sample = poset, cell, group, counts, b, high
    f = Frontier(*sample, eta)
    finer = Frontier(poset, cell, np.arange(len(cell)), counts, b, high, eta)
    error = 0.
    for _ in range(8):
        raw = rng.random(n)
        # Send the raw values on lower elements up along the directed order.
        g = (poset.reach*raw[:, None]).max(axis=0)
        gains = scores(op, g)
        truth = gains.min(axis=0)
        actual = f.value(g)
        better = finer.value(g)
        error = max(error, np.max(abs(truth-[actual.ordinary, actual.high])),
                    np.max(abs(gains-truth), axis=1).min(),
                    actual.ordinary-better.ordinary, actual.high-better.high)
    old = np.zeros(n)
    gap = 0.
    for p in (0., .05, 1., 2., 5.):
        point, bound = f.support(1., p)
        smaller, _ = f.support(1., p, largest=False)
        if np.any(old > point.g) or np.any(smaller.g > point.g):
            raise ArithmeticError("Non-nested policy")
        old = point.g
        opt = optimize(op, poset, p=p)
        error = max(error, abs(bound-opt), abs(point.ordinary+p*point.high-opt))
    fit = f.fit()
    if fit.status == "fit":
        scales = (fit.accuracy.ordinary, f.maximum)
        opt = optimize(op, poset, scales=scales)
        gap = max(opt-fit.lower, fit.upper-opt)
        value = min(scores(op, fit.point.g).min(axis=0)/scales)
        error = max(error, abs(value-fit.lower))
    dev = defect(f)
    best = fixed_program(op, poset)
    if (dev < 1.e-10) != (best < 1.e-10) or error > 1.e-8 or gap > 1.e-8:
        raise ArithmeticError((seed, dev, best, error, gap))
    return dict(seed=seed, cells=n, sets=len(poset.codes), edges=len(edges), links=len(op[1]),
                eta=eta, status=fit.status, benefit=fit.lower, error=error, gap=gap, defect=dev,
                fixed_discrepancy=best, solves=fit.iterations)


def graph(seed):
    """For binary bags, solve the fixed-law game directly and compare to Max-Cut."""
    rng = np.random.default_rng(seed+936)
    n = int(rng.integers(2, 10))
    i, j = np.triu_indices(n, 1)
    keep = rng.random(len(i)) < .5
    keep[0] = True
    i, j = i[keep], j[keep]
    m = rng.integers(1, 8, size=len(i))
    top = Order(n).top.astype(float)
    delta = top[:, i]-top[:, j]
    cut = (abs(delta)*m).sum(axis=1)
    # Each edge assigns its positive mark to endpoint i with probability p.
    A = np.c_[delta*m, -np.ones(len(top))]
    rhs = (np.minimum(0., delta)*m).sum(axis=1)
    fit = linprog(np.r_[np.zeros(len(i)), 1.], A, rhs, bounds=[(0., 1.)]*len(i)+[(0., None)])
    if not fit.success or abs(fit.fun-.5*cut.max()) > 1.e-9:
        raise ArithmeticError("Disagreement with direct coupling program")
    return dict(seed=seed, cells=n, groups=len(i), total=int(2*m.sum()),
                cut=int(cut.max()), discrepancy=fit.fun)


def run(dest, draws=180):
    dest.mkdir(exist_ok=True, parents=True)
    for key, f in (("orders", trial), ("graphs", graph)):
        data = pd.DataFrame(f(seed) for seed in range(draws))
        data.to_csv(dest/f"{key}.csv", index=False, float_format="%.16g")
        print(key, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/bag_checks"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.dest)
