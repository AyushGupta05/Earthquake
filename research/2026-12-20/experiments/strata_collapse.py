"""P196. A price diagnostic for the three-comparator decision.

Compare an independent LP over label knots with two charge-allocation
duals. Prices are on high gains in units of unconditioned ordinary gain.
These are small deterministic checks, not a production-scale solver.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.strata import Oracle
from experiments.strata_checks import gains, knots, small_cases


PRICES = (.0625, .25, 1., 2., 8., 32.)


def solve(c, rows, b, eqs, d, bounds):
    ans = linprog(c, np.array(rows), np.array(b), np.array(eqs) if len(eqs) else None,
                  np.array(d) if len(eqs) else None, bounds, method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans


def primal(oracle, g, price):
    """Free signs on both gains. Enforce every label knot and both limits at T."""
    q, lo, _ = oracle.table
    # Shift of the cutoff is needed in the centered coordinates. Either
    # (q-lo)/2 or (hi-q)/2 may vanish, but their difference always works.
    hi = oracle.table[2]
    cutoff = .5*(lo[:, 0]+hi[:, 0])
    n, m = q.shape
    a, b, h = slice(m), slice(m, 2*m), slice(2*m, 3*m)
    z, k, j = 3*m, 3*m+n, 3*m+2*n
    eq = np.zeros((3, j+n))
    eq[0, a] = eq[1, b] = eq[2, h] = 1.
    c = np.r_[-(g[0]-g[1]), -g[1], -price*g[1], np.zeros(n), oracle.w, price*oracle.w]
    rows, rhs = [], []
    for i, one in enumerate(q):
        grid, active = knots(one, cutoff[i])
        for y, high in zip(grid, active):
            for sign in (-1., 1.):
                for block, charge in ([(b, k), (h, j)] if high else [(a, k)]):
                    v = np.zeros_like(c)
                    v[block] = -np.abs(one-y)
                    v[z+i] = sign
                    v[charge+i] = -1.
                    rows.append(v)
                    rhs.append(sign*y)
    bounds = [(0., None)]*z+[(None, None)]*(2*n)+[(0., None)]*n
    return -solve(c, rows, rhs, eq, np.ones(3), bounds).fun


def allocate(oracle, g, price, polygon=True):
    """Optimize the allocation of the slopes to the three menus."""
    x, l, r = oracle.table
    w, m, n = oracle.w, oracle.m, oracle.n
    if not 0. < price < np.inf:
        raise ValueError("Need a finite positive price")
    if polygon and (x != l).any():
        raise ValueError("The two-coordinate reduction needs q <= cutoff")
    parts = 2 if polygon else 6
    size = parts*n+3
    c = np.r_[np.zeros(size-3), np.ones(3)]
    eq, d, rows, rhs = [], [], [], []
    coef = np.zeros((3, m, size))
    for b in range(3):
        coef[b, :, size-3+b] = -1.
    base = np.array([g[0]-g[1], g[1], price*g[1]])
    for i in range(n):
        s = i*parts
        limits = np.zeros(size)
        if polygon:
            limits[s:s+2] = [2., 1.]
            rows.append(limits)
            rhs.append(1.)
            coef[0, :, s:s+2] = (w[i]*x[i])[:, None]
            coef[1, :, s] = -w[i]*x[i]
            coef[2, :, s+1] = -w[i]*x[i]
        else:
            # Active faces z-x, l-z, y-z, z-u and h-z, z-u_h.
            limits[s:s+4] = 1.
            eq.append(limits)
            d.append(1.)
            balance = np.zeros(size)
            balance[s:s+6] = [1., -1., -1., 1., -1., 1.]
            eq.append(balance)
            d.append(0.)
            cap = np.zeros(size)
            cap[s+4:s+6] = 1.
            rows.append(cap)
            rhs.append(price)
            coef[0, :, s] = w[i]*x[i]
            coef[0, :, s+1] = -w[i]*l[i]
            coef[1, :, s+2] = -w[i]*x[i]
            coef[1, :, s+3] = w[i]*r[i]
            coef[2, :, s+4] = -w[i]*x[i]
            coef[2, :, s+5] = w[i]*r[i]
    rows.extend(coef.reshape(-1, size))
    rhs.extend(-base.ravel())
    bounds = ([(0., None), (0., min(1., price))]*n if polygon else [(0., None)]*(6*n))
    res = solve(c, rows, rhs, eq, d, bounds+[(None, None)]*3)
    h = base+np.einsum("ijk,k->ij", coef[:, :, :-3], res.x[:-3])
    return res.fun, h


def estimate(oracle, g, price, alpha):
    """The approximate upper bound (6) decomposed by source."""
    q, l, _ = oracle.table
    w = oracle.w
    alpha = np.asarray(alpha, float)
    if alpha.shape != w.shape or not ((alpha >= 0.) & (alpha <= 1.)).all():
        raise ValueError("Need one probability per row")
    eps = g[1]-np.einsum("i,ij->j", w*alpha, q)
    xi = (2.+price)*alpha-1.
    first = (1.+price)*np.ptp(eps)
    second = np.sum(w*xi.clip(0.)*np.ptp(q, axis=1))
    third = np.sum(w*(-xi).clip(0.)*(q-l).max(1))*.5
    return first, second, third


def check(q, t, w, g, price, alpha):
    oracle = Oracle(q, t, w)
    g = oracle.scores(g)
    baseline = np.max(g[0]+price*g[1])
    dual, _ = allocate(oracle, g, price, False)
    direct = primal(oracle, g, price)
    residual, excess, height = estimate(oracle, g, price, alpha)
    upper = residual+excess+height
    small = np.nan
    at_once = np.nan
    if np.max(q) <= t:
        small, h = allocate(oracle, g, price)
        # Equality in the maximum-of-sums inequality.
        at_once = (h.max(1, keepdims=True)-h).sum(0).min()
        if max(abs(dual-small), abs(at_once-(small-baseline))) > 1.e-7:
            raise ArithmeticError("Inconsistent polygon dual")
    if max(abs(dual-direct), baseline-dual, dual-baseline-upper) > 1.e-7:
        raise ArithmeticError("Inconsistent full allocation or upper estimate")
    return dict(price=price, common=baseline, direct=direct, dual=dual, polygon=small,
                improvement=dual-baseline, common_maximizer_gap=at_once, discrepancy=residual,
                excess=excess, crossing=height, bound=upper)


def sharp(price, p):
    """Three non-reference actions and the unnormalized masses of section 2."""
    a = min(p, .25)
    w = 1./(1.+2.*(price-1.)*a)
    gap = (2.+price)*p-1.
    delta = .25/max(gap, 1.)
    weight = np.array([1., delta, w])
    q = np.array([[0., 1., 0., 0.], [0., 0., 2., 1.], [0., 1., 1., 1.]])
    prob = np.array([0., p, a])
    normal = weight.sum()
    low = np.array([1., 2.*p-1., 2.*a-1.])
    g = np.einsum("ij,ik->jk", (weight[:, None]*np.stack((low, prob), 1)), q)/normal
    return q, 3., weight, g, prob, delta*gap/normal


def thresholds():
    for rho in PRICES:
        threshold = 1./(2.+rho)
        for p in (threshold*.5, threshold, threshold+1.e-5, (threshold+1.)*.5, 1.):
            q, t, w, g, alpha, lower = sharp(rho, p)
            row = check(q, t, w, g, rho, alpha)
            if not np.isclose(g[0, 1], 2.*rho*g[1, 1]) or g[1, 1] <= 0.:
                raise ArithmeticError("Invalid tangent")
            if row["improvement"] < lower-1.e-8 or (p <= threshold and row["improvement"] > 1.e-8):
                raise ArithmeticError("Threshold verification failed")
            yield dict(threshold=threshold, p=p, advantage=lower, **row)


def examples():
    rng = np.random.default_rng(196)
    for n, m, rep, q, t, y, w in small_cases():
        for rho in PRICES:
            g = gains(q, t, y, w)
            yield dict(n=n, m=m, rep=rep, kind="observed",
                       **check(q, t, w, g, rho, (y >= t).astype(float)))
            z = np.minimum(t, q)
            a = rng.uniform(0., 1./(2.+rho), n)
            high = np.einsum("i,ij->j", a*w, z-z[:, :1])
            artificial = np.stack((g[0], high))
            yield dict(n=n, m=m, rep=rep, kind="represented",
                       **check(z, t, w, artificial, rho, a))
            shifted = artificial+rng.normal(0., .01, artificial.shape)
            shifted[:, 0] = 0.
            yield dict(n=n, m=m, rep=rep, kind="perturbed",
                       **check(q, t, w, shifted, rho, a))


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for label, rows in (("thresholds", thresholds), ("examples", examples)):
        df = pd.DataFrame(list(rows()))
        df.to_csv(dest/(label+".csv"), index=False, float_format="%.16g")
        print(label, len(df), "max gap", abs(df.direct-df.dual).max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/strata_collapse"))
    with threadpool_limits(1):
        run(parser.parse_args().dest)
