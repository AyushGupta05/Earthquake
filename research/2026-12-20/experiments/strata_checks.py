"""P192. Independent small-design LPs, minimax duality and verification fixtures."""
from __future__ import annotations

import argparse
from itertools import product
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.strata import Oracle, ROLES, expand, issue
from experiments.strata_solver import solve, tangent


def gains(q, t, y, w):
    d = np.abs(y-q[:, 0])[:, None]-np.abs(y[:, None]-q)
    return np.einsum("ai,ij->aj", np.stack([w, w*(y >= t)]), d)/w.sum()


def example(m=None):
    if m is None:
        return np.array([[0., .5, -2.], [0., -1., 1.]]), 1., np.array([.5, 1.]), np.array([.9, .1])
    if m < 2 or m % 2:
        raise ValueError("Use a positive even size")
    q = np.zeros((m+2, m+2))
    q[:m, 1:-1] = np.eye(m)
    q[:m, -1] = 1./m
    q[-2, 1:-1] = 1.
    q[-1, 1:-1] = np.tile([1., 3.], m//2)
    q[-1, -1] = 2.
    y = np.ones(m+2)
    y[-1] = 2.
    return q, 2., y, np.ones(m+2)/(m+2)


def knots(q, t):
    grid = np.unique(np.r_[q, t])
    return (np.r_[grid[grid <= t], grid[grid >= t]],
            np.r_[np.zeros((grid <= t).sum()), np.ones((grid >= t).sum())])


def charge(q, t, p, z):
    """Include both one-sided limits at the cutoff."""
    y, high = knots(q, t)
    gap = np.abs(y[:, None]-q)
    fore = np.abs(y-z)
    old = np.einsum("ij,kj->ik", gap, p)
    all_excess = fore-np.where(high, old[:, 1], old[:, 0])
    high_excess = high*(fore-old[:, 2])
    return all_excess.max(), high_excess.max()


def direct_lp(q, t, w, g, family):
    """One free prediction and two charges per row. Impose all limiting
    label inequalities without substituting the certificate formula."""
    n, m = q.shape
    roles = ROLES[family]
    r = max(roles)+1
    na = r*m
    nv = na+3*n
    eq = np.zeros((r, nv))
    for i in range(r):
        eq[i, i*m:(i+1)*m] = 1.
    rows = []
    scores = np.zeros((2, nv))

    def columns(j):
        return slice(roles[j]*m, (roles[j]+1)*m)

    scores[0, columns(0)] = g[0]-g[1]
    scores[0, columns(1)] += g[1]
    scores[1, columns(2)] = g[1]
    w = w/w.sum()
    scores[0, na+n:na+2*n] = -w
    scores[1, na+2*n:] = -w
    for i, one in enumerate(q):
        y, above = knots(one, t)
        for knot, high in zip(y, above):
            # Add each sign of the absolute value separately. Constants
            # below use the probability constraint on the selected mixture.
            for sign in (-1., 1.):
                for endpoint in ((0, 1) if high else (0,)):
                    row = np.zeros(nv)
                    row[columns(2 if endpoint else int(high))] = -sign*knot-np.abs(one-knot)
                    row[na+i] = sign
                    row[na+(1+endpoint)*n+i] = -1.
                    rows.append(row)
    # Clamp the prediction to the original menu range. This is valid for
    # the three-probability problem and protects against exterior labels.
    bounds = ([(0., None)]*na+list(zip(q.min(1), q.max(1)))
              +[(None, None)]*n+[(0., None)]*n)
    rows.extend(-scores)
    rows = np.array(rows)

    def support(weight):
        c = -np.einsum("i,ij->j", weight, scores)
        z = linprog(c, rows, np.zeros(len(rows)), eq, np.ones(r), bounds=bounds,
                    method="highs-ds", options=dict(primal_feasibility_tolerance=1.e-9,
                                                    dual_feasibility_tolerance=1.e-9))
        if not z.success:
            raise ArithmeticError(z.message)
        return np.einsum("ij,j->i", scores, z.x)
    return support


def independent(q, t, w, g, family, scales, steps=25):
    """Bound the utility optimum from support intersections in two dimensions."""
    support = direct_lp(q, t, w, g, family)
    lower, upper = 0., np.inf
    left, right = -22., 22.
    for _ in range(steps):
        mid = (left+right)/2.
        ratio = math.exp(mid)
        cost = tangent(1., ratio)
        u, v = np.maximum(0., support(cost/np.array(scales))/scales)
        upper = min(upper, cost[0]*u+cost[1]*v)
        lower = max(lower, (u*u*v)**(1./3.))
        if v > ratio*u:
            left = mid
        else:
            right = mid
    return lower, upper


def signed(q, t, w, g, forecast, endpoint):
    """Compare optimization over conditional label laws to its signed dual."""
    n, m = q.shape
    w = w/w.sum()
    columns, cost = [], []
    for i, row in enumerate(q):
        y, hi = knots(row, t)
        d = np.abs(y-row[0])[:, None]-np.abs(y[:, None]-row[None])
        action = (np.abs(y-row[0])-np.abs(y-forecast[i]))*(hi if endpoint else 1.)
        for j in range(len(y)):
            columns.append(np.r_[np.eye(n)[i], (1.-hi[j])*d[j], hi[j]*d[j]])
            cost.append(action[j])
    matrix = np.array(columns)
    target = np.r_[w, g[0]-g[1], g[1]]
    z = linprog(np.array(cost), A_eq=matrix.T, b_eq=target, method="highs")
    d = linprog(-target, matrix, np.array(cost), bounds=(None, None), method="highs")
    if not z.success or not d.success:
        raise ArithmeticError("Unsolved feasible moment comparison")
    return z.fun, -d.fun


def small_cases():
    rng = np.random.default_rng(191)
    for n, m, rep in product((4, 9, 16), (3, 6), range(4)):
        y = rng.normal(size=n)
        y[:2] = [-2., 2.]
        t = (0., .8, 1.5, 2.)[rep]
        q = rng.normal(size=(n, m))
        q[:, 1] = .8*y+.25*q[:, 1]  # A synthetic correlation, no real inputs.
        if rep == 0:
            q[:, 2] = q[:, 1]
        elif rep == 2:
            q[::2, -1] = t
        w = rng.uniform(.2, 1., n)
        w /= w.sum()
        yield n, m, rep, q, t, y, w
    # A harder suite. Several correlated candidates trade low errors for
    # high performance. Include open-endpoint limits and ties in the inputs.
    for n, m, rep in product((5, 13), (4, 8), range(4, 8)):
        t = 1.
        y = np.round(rng.uniform(-2., .9, n), 1)
        y[:2] = [1., 1.8]
        q = y[:, None]+rng.normal(size=(n, m))
        q[:, 0] = .5*y+rng.normal(0., .65, n)
        q[:2, 1] -= 1.5
        q[2:, 2] += 1.4
        q[:, 3:] += rng.uniform(-.7, .7, m-3)
        if rep == 5:
            q = np.round(q, 0)
        if rep == 6:
            q[2:] = np.minimum(q[2:], t-.15)
        if rep == 7:
            q = np.minimum(q, t-.1)
        w = rng.uniform(.4, 1., n)
        w[:2] *= .3
        yield n, m, rep, q, t, y, w/w.sum()


def panels():
    for n, m, rep, q, t, y, w in small_cases():
        oracle = Oracle(q, t, w)
        g = gains(q, t, y, w)
        for family in ROLES:
            result = solve(oracle, g, family, max_steps=160, relative=1.e-6, absolute=1.e-8)
            a = result.result
            z = issue(q, t, a.lotteries, a.share)[:, 0]
            bills = np.array([charge(row, t, a.lotteries, val) for row, val in zip(q, z)])
            expected = np.array([a.charge+a.share*a.distance, (1.-a.share)*a.distance])
            error = np.max(np.abs(np.einsum("i,ij->j", w, bills)-expected))
            actual = gains(np.column_stack([q[:, 0], z]), t, y, w)[:, 1]
            margin = (actual-np.array([a.all_gain, a.high_gain])).min()
            lower, upper = independent(q, t, w, g, family, result.scales)
            if error > 1.e-9 or margin < -1.e-9:
                raise ArithmeticError("Incorrect loss certificate")
            if result.lower > upper+2.e-7 or result.upper < lower-2.e-7:
                raise ArithmeticError("Conflicting upper and lower estimates")
            yield dict(n=n, m=m, rep=rep, family=family, iterations=result.iterations,
                       reason=result.reason, lower=result.lower, upper=result.upper,
                       independent_lower=lower, independent_upper=upper,
                       error=error, margin=margin, gap=result.gap)


def moments():
    for n, m, rep, q, t, y, w in small_cases():
        g = gains(q, t, y, w)
        result = solve(Oracle(q, t, w), g).result
        z = issue(q, t, result.lotteries, result.share)[:, 0]
        for endpoint in (0, 1):
            value, dual = signed(q, t, w, g, z, endpoint)
            claim = (result.all_gain, result.high_gain)[endpoint]
            if abs(value-dual) > 1.e-7 or value < claim-1.e-7:
                raise ArithmeticError("Moment LP check failed")
            yield dict(n=n, m=m, rep=rep, endpoint=endpoint, restricted=claim,
                       minimum=value, dual=dual, improvement=value-claim)


def supports():
    for m in (2, 4, 6, 8, 10, 20, 40):
        q, t, y, w = example(m)
        g = gains(q, t, y, w)
        oracle = Oracle(q, t, w)
        r = solve(oracle, g, max_steps=160, relative=1.e-6)
        p = r.result.lotteries
        np.testing.assert_allclose(p[0, 1:-1], 1./m, atol=1.e-9)
        np.testing.assert_allclose([r.result.all_gain, r.result.high_gain], [4./(m+2), 2./(m+2)])
        # Optimistic bound for mixing separately computed pure certificates.
        pure = np.nan
        if m <= 8:
            bounds = []
            for idx in product(range(m+2), repeat=3):
                plan = expand(np.eye(m+2), idx)
                shape = oracle.evaluate(plan, g)
                bounds.extend([(shape.ordinary-shape.distance, shape.high),
                               (shape.ordinary, shape.high-shape.distance)])
            b = np.array(bounds)/r.scales
            cost = tangent(r.result.all_gain/r.scales[0], r.result.high_gain/r.scales[1])
            pure = np.einsum("ij,j->i", b, cost).max()
            if pure >= r.lower-1.e-7:
                raise ArithmeticError("Pure separation missing")
        yield dict(m=m, iterations=r.iterations, low_support=(p[0] > 1.e-8).sum(),
                   ordinary=r.result.all_gain, high=r.result.high_gain, utility=r.lower,
                   pure_upper=pure, gap=r.gap)


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in (("supports", supports), ("moments", moments), ("panels", panels)):
        df = pd.DataFrame(list(source()))
        df.to_csv(dest/(name+".csv"), index=False, float_format="%.16g")
        print(name, len(df), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/strata_checks"))
    with threadpool_limits(1):
        run(parser.parse_args().dest)
