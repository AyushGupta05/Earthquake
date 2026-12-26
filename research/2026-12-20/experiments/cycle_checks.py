"""P198. Independent linear-program checks of two midpoint decompositions."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.pair_cycles import Auction, utility


def support_fn(table, fixed=None, disjoint=False, shared=False):
    """Optimize directly over one or two laws on the undirected edges."""
    m = table.shape[1]
    i, j = np.triu_indices(m)
    cols = len(i)
    incidence = .5*(np.eye(m)[i]+np.eye(m)[j]).T
    a, b = table[:, i, j]
    eq = np.ones((1, cols)) if fixed is None else incidence
    rhs = np.array([1.]) if fixed is None else np.asarray(fixed)
    score = np.vstack([a, b])
    if not shared:
        eq = np.block([[eq, np.zeros_like(eq)], [incidence, -incidence]])
        rhs = np.r_[rhs, np.zeros(m)]
        score = np.zeros((2, 2*cols))
        score[0, :cols] = a
        score[1, cols:] = b
        if disjoint:
            score[0, :cols] -= b
            score[0, cols:] = b

    def support(t):
        obj = (1.-t)*score[0]+t*score[1]
        out = linprog(-obj, A_eq=eq, b_eq=rhs, bounds=(0., None), method="highs-ds",
                      options=dict(primal_feasibility_tolerance=1.e-9,
                                   dual_feasibility_tolerance=1.e-9))
        if not out.success:
            raise ArithmeticError(out.message)
        return np.einsum("ij,j->i", score, out.x)
    return support


def independent(support, target, steps=33):
    """Bracket the product by an attained point and bisected supporting prices."""
    lo, hi = 0., 1.
    low, high = 0., np.inf
    for _ in range(steps):
        t = .5*(lo+hi)
        x, y = support(t)
        value = (1.-t)*x+t*y
        high = min(high, max(0., value)*(4./(27.*(1.-t)**2*t))**(1./3.))
        low = max(low, utility(x, y))
        if high < target-1.e-7 or low > target+1.e-7:
            raise ArithmeticError("Product disagreement")
        if (1.-t)*x > 2.*t*y:
            lo = t
        else:
            hi = t
    return low, high


def table(q, y, weights):
    values = q[:, :, None]*.5+q[:, None, :]*.5
    error = np.abs(values-y[:, None, None])
    return np.einsum("in,njk->ijk", weights, error[:, :1, :1]-error)


def attained(q, y, weights, p):
    z = np.einsum("nj,j->n", q, p)
    return np.einsum("in,n->i", weights, np.abs(q[:, 0]-y)-np.abs(z-y))


SIGNS = np.array([[1., 1., -1., -1.], [1., -1., 1., -1.], [1., -1., -1., 1.]])


def example():
    y = np.repeat([1., 1., 3.], 2)
    e = np.repeat(SIGNS, 2, axis=0)*np.tile([1., -1.], 3)[:, None]
    ref = np.repeat([0., 9./16., 1./8.], 2)
    q = np.column_stack((ref, e))+y[:, None]
    w = np.repeat([.2, .2, .1], 2)
    return q, y, np.stack([w, w*(y >= 2.)])


def matching(m):
    if m < 4 or m%2:
        raise ValueError("Need an even number >= 4")
    y = np.arange(m)%2
    q = y[:, None]+np.eye(m)-np.roll(np.eye(m), 1, axis=1)
    w = (2.-y)/(1.5*m)
    return q, y, np.stack([w, w*y])


def fixtures():
    for m in (5, 4, 6, 8, 10, 16, 32, 40, 64):
        q, y, weights = example() if m == 5 else matching(m)
        g = table(q, y, weights)
        z = Auction(g).optimize()
        s = Auction(g, shared=True).optimize()
        if s.upper >= z.lower:
            raise ArithmeticError("Missing strict cycle")
        if m == 5:
            if s.upper > 1.e-9:
                raise ArithmeticError("Unexpected shared improvement")
            p = np.r_[0., np.ones(4)*.25]
            a = (g[0, 1, 4]+g[0, 2, 3])*.5
            b = (g[1, 1, 2]+g[1, 3, 4])*.5
            actual = attained(q, y, weights, p)
            np.testing.assert_allclose([a, b, *actual], [.05, .025, .25, .025], atol=1.e-12)
        else:
            np.testing.assert_allclose(z.p, np.ones(m)/m, atol=1.e-11)
        yield dict(kind="reference" if m == 5 else "long", m=m, ordinary=z.gains[0],
                   high=z.gains[1], support=(z.p > 1.e-10).sum(), gap=z.gap, shared=s.upper,
                   utility=z.lower, calls=z.calls)


def comparison(g, m, j, group, disjoint=False):
    solver = Auction(g, disjoint=disjoint, scales=np.ones(2))
    answer = solver.optimize()
    lp = support_fn(g, disjoint=disjoint)
    errs, dual = [], []
    for t in (0., .125, .5, .9, 1.):
        point, val = solver.support(t)
        actual = (1.-t)*point.x+t*point.y
        dual.append(val-actual)
        x, y = lp(t)
        errs.append(abs((1.-t)*x+t*y-actual))
        # Recheck potentials even when the witnessing walk is tied.
        h = solver.potentials
        a = 2.*(1.-t)*solver.red+h[:m, None]-h[m:][None, :]
        b = 2.*(t+solver.extra*(1.-t))*solver.blue+h[m:, None]-h[:m][None, :]
        if max(a.max(), b.max()) > val+1.e-11:
            raise ArithmeticError("Invalid edge potential")
    lo, hi = independent(lp, answer.lower)
    if max(errs+[answer.gap, hi-answer.lower]) > 2.e-6:
        raise ArithmeticError("Unresolved LP gap")
    rng = np.random.default_rng([198, m, j])
    scale = 10.**rng.uniform(-12., 10., size=2)
    # Scaling both rows independently would change a disjoint low part.
    if disjoint:
        scale[1] = scale[0]
    alt = Auction(g*scale[:, None, None], disjoint=disjoint).optimize()
    if abs(utility(*(alt.gains/scale))-answer.lower) > 1.e-8:
        raise ArithmeticError("Rescaling changed product optimum")
    return dict(kind=group, m=m, trial=j, disjoint=disjoint, support_error=max(errs),
                potential=max(dual), lower=answer.lower, upper=answer.upper,
                lp_lower=lo, lp_upper=hi, gap=answer.gap, calls=answer.calls)


def comparisons():
    rng = np.random.default_rng(198)
    for m, j in product((2, 3, 5, 8, 12), range(6)):
        g = rng.normal(size=(2, m, m))
        g = .5*(g+g.transpose(0, 2, 1))
        g[:, 0, 0] = 0.
        if j == 0:
            g = np.round(g)
        if j == 1:
            g[1] = -abs(g[1])
        if j == 2:
            g[:] = 0.
        yield comparison(g, m, j, "arbitrary")
        q, y = rng.normal(size=(16, m)), rng.normal(size=16)
        q[:, 1] = y+.4*q[:, 1]
        if j == 2:
            q[:, -1] = q[:, 0]
        w = rng.uniform(.25, 1., 16)
        w /= w.sum()
        weights = np.stack([w, w*(y >= .5)])
        g = table(q, y, weights)
        for disjoint in (False, True):
            row = comparison(g, m, j, "labels", disjoint)
            z = Auction(g, disjoint=disjoint).optimize()
            margin = np.min(attained(q, y, weights, z.p)-z.gains)
            if margin < -1.e-9:
                raise ArithmeticError("Jensen violation")
            yield dict(**row, margin=margin)


def range_checks():
    rng = np.random.default_rng(197)

    def run_one(q, y, w, s, j, kind, p):
        g = table(q, y, np.stack([w*s, w*(1.-s)]))
        bound = np.ptp(s)*w.dot(np.ptp(q, axis=1))/6.
        for fixed in (None, p/p.sum()):
            sol = support_fn(g, fixed)(.5)
            old = support_fn(g, fixed, shared=True)(.5)
            gap = sol.sum()-old.sum()
            if gap < -1.e-8 or gap > bound+1.e-8:
                raise ArithmeticError("Price inequality violation")
            if kind == "sharp" and abs(gap-bound) > 1.e-9:
                raise ArithmeticError("Missing equality")
            yield dict(kind=kind, fixed=fixed is not None, m=len(p), trial=j,
                       minimum=s.min(), maximum=s.max(), gap=gap, bound=bound)

    for m, k in product((3, 4, 6, 8), range(12)):
        q, y = rng.normal(size=(20, m)), rng.normal(size=20)
        s = rng.uniform(0., 1., len(y))
        if k%3 == 0:
            s = (y >= .5).astype(float)
        elif k%3 == 1:
            s = 1./(1.+(y >= .5)*(1.+k))
        w = rng.exponential(size=20)
        p = rng.exponential(size=m)
        if k%2:
            p[1] = 0.
        yield from run_one(q, y, w/w.sum(), s, k, ("disjoint", "nested", "random")[k%3], p)
    for j, (u, v) in enumerate(((0., 1.), (.1, .9), (.2, .7), (.5, .5),
                                (.99, 1.), (.5, 1.), (1./9., 1.))):
        yield from run_one(SIGNS, np.zeros(3), np.ones(3)/3., np.array([v, v, u]),
                           j, "sharp", np.ones(4))


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for key, source in (("witness", fixtures), ("range", range_checks), ("lp", comparisons)):
        data = pd.DataFrame(list(source()))
        data.to_csv(folder/(key+".csv"), index=False, float_format="%.16g")
        print(key, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/cycle_checks"))
    with threadpool_limits(1):
        run(parser.parse_args().dest)
