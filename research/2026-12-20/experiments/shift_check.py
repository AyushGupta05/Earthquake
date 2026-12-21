"""P110. Compare worst transfer loss to a separate isotonic quantile LP."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.curve_check import breakpoints, lp
from experiments.priority_shift import envelope
from experiments.rank_curve import Curve, ideals


def quantile_lp(w, q, edges, alpha):
    """Primal in fitted q with positive and negative absolute deviations."""
    n = len(w)
    rows = np.zeros((len(edges), 3*n))
    for j, (i, k) in enumerate(edges):
        rows[j, i], rows[j, k] = -1., 1.
    eye = np.eye(n)
    cost = np.r_[np.zeros(n), alpha*w, (1.-alpha)*w]
    result = linprog(cost, A_eq=np.hstack((eye, eye, -eye)), b_eq=q,
                     A_ub=rows if len(rows) else None, b_ub=np.zeros(len(rows)) if len(rows) else None,
                     method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.fun


def integrate(w, q, edges):
    """Finite price cuts. Enumerate ideal error functions and integrate their minimum."""
    mask = ideals(len(w), edges).astype(float)
    prices = np.unique(q)
    area = 0.
    for value, next_value in zip(prices, prices[1:]):
        truth = (q > value).astype(float)
        missing = np.sum((1.-mask)*truth*w, axis=1)
        excess = np.sum(mask*(1.-truth)*w, axis=1)
        slope = missing-excess
        diff = slope[:, None]-slope[None, :]
        support = excess[None, :]-excess[:, None]
        idx = (diff > 0.) & (support > 0.) & (support < diff)
        a = np.unique(np.r_[0., support[idx]/diff[idx], 1.])
        optimum = np.min(excess+a[:, None]*slope, axis=1)
        area += (next_value-value)*np.sum(np.diff(a)*(optimum[:-1]+optimum[1:]))/2.
    return area


def verify(w, h, edges, points, chain):
    q = h/w
    model = Curve(np.arange(len(w)), w, q, None if chain else edges)
    levels = np.unique(np.r_[0., 1., points, breakpoints(model)])
    solution = model.solve(levels)
    loss = h.sum()*levels-solution.loss
    area = np.sum(np.diff(levels)*(loss[:-1]+loss[1:]))/2.
    integral = integrate(w, q, edges)
    check = abs(integral-area)
    if chain:
        diag = envelope(w, h, levels)
        check = max(check, abs(integral-diag.area))
    # The greatest support loss is concave in the budget.
    slopes = np.diff(loss)/np.diff(levels)
    # Budget intersections can be closer than solver precision.
    gaps = np.diff(levels) > 1.e-8
    if np.any(np.diff(slopes[gaps]) > 1.e-6):
        raise ArithmeticError("Loss is not concave")
    delta, cost = 0., 0.
    for a in points:
        expected = loss[np.searchsorted(levels, a)]
        actual = quantile_lp(w, q, edges, a)
        flow = a*h.sum()-lp(np.arange(len(w)), w, q, w, edges, a)
        delta, cost = max(delta, abs(expected-actual)), max(cost, abs(expected-flow))
    if max(delta, check, cost) > 1.e-9:
        raise ArithmeticError("Transfer duality mismatch")
    return dict(groups=len(w), edges=len(edges), chain=chain, quantile_gap=delta,
                transport_gap=cost, area_gap=check, area=area, worst=loss.max())


def trials(seed, count):
    rng = np.random.default_rng(seed)
    for rep in range(count):
        n = rep % 5+2
        chain = rep % 2 == 0
        edges = [(k, k+1) for k in range(n-1)] if chain else [
            (i, j) for i, j in combinations(range(n), 2) if rng.random() < .4]
        w = rng.integers(1, 12, n)/8.
        target = rng.integers(0, 11, n)/8.
        if rep % 6 == 2:
            target = np.sort(target)[::-1]*w
        if rep % 6 == 3:
            target = np.sort(target)*w
        points = np.r_[.5, rng.random(3)]
        yield dict(trial=rep, **verify(w, target, edges, points, chain))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/priority_shift_checks.csv"))
    args = parser.parse_args()
    table = pd.DataFrame(trials(11033, 300))
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.dest, index=False, float_format="%.16g")
    print(table[["quantile_gap", "transport_gap", "area_gap"]].max().to_string())
