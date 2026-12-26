"""Direct physical comparisons and extremal populations for class-conditional prices."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog

from experiments.class_design import Continuous, Menu


def signals(prices):
    """Enumerate the vertices of conditional sample probabilities at two signals.

    On the unit square choose (P(X=0|low), P(X=0|high)). Intersect the
    equal-cost lines for zero/one labels and the edges of this square.
    """
    lines = [(1., 0., 0.), (1., 0., 1.), (0., 1., 0.), (0., 1., 1.)]
    for t in prices:
        lines.extend([(1.-t, -t, 0.), (1.-t, -t, 1.-2.*t)])
    laws = []
    for first, second in combinations(lines, 2):
        a, b, c = first
        x, y, z = second
        if abs(a*y-x*b) < 1.e-12:
            continue
        p = np.array([c*y-z*b, a*z-x*c])/(a*y-x*b)
        if ((p >= -1.e-10) & (p <= 1.+1.e-10)).all():
            p = np.clip(p, 0., 1.)
            p[p < 1.e-12] = 0.
            p[p > 1.-1.e-12] = 1.
            laws.append(p)
    return np.unique(np.round(laws, 14), axis=0)


def action_solution(t):
    # Each signal gets one policy from all increasing binary policies.
    n = len(t)
    decisions = (np.arange(n)[:, None] >= np.arange(n+1)).astype(float).T
    positions = np.array(list(product(range(n+1), repeat=2)))
    paths = decisions[positions]   # policy x signal x user
    tables = []
    for p in signals(t):
        prob = np.column_stack([p, 1.-p])
        labels = [np.array([[0., 0.], [1., 1.]])]
        # Label immediately below a high cutoff approaching one or immediately
        # above a low cutoff approaching zero. Include the simultaneous limit
        # only for one choice of the common physical cutoff.
        for group in range(2):
            alt = labels[0].copy()
            alt[group, prob[1-group] == 0.] = float(1-group)
            if np.any(alt != labels[0]):
                labels.append(alt)
        for y in labels:
            loss = np.zeros((len(paths), n))
            for h, price in enumerate([1.-t, t]):
                err = abs(paths-y[h, :, None])
                loss += np.einsum("pst,s->pt", err, prob[h])*price
            tables.append(loss-loss.min(axis=0, keepdims=True))
    d = np.vstack(tables)
    high = d.max(axis=1)
    z = high > 1.e-11
    result = linprog(np.ones(n), A_ub=-d[z]/high[z, None], b_ub=-high[z], method="highs",
                     options={"dual_feasibility_tolerance": 1.e-9,
                              "primal_feasibility_tolerance": 1.e-9})
    if not result.success:
        raise ArithmeticError(result.message)
    return result.fun, len(d)


def conditional_trials(rng, prices, measure, trials):
    """Evaluate arbitrary increasing actions and conditional laws on physical labels."""
    threshold = rng.uniform(.001, .999, size=(trials, 1, 1))
    n = len(prices)
    forecasts = np.sort(rng.uniform(size=(trials, 4, n)), axis=-1)
    supports, weighted = [], []
    for h in (0, 1):
        within = rng.random((trials, 4, 5))
        y = threshold*within if h == 0 else threshold+(1.-threshold)*within
        signals = rng.dirichlet(np.full(4, .12), size=trials)
        out = rng.dirichlet(np.full(5, .18), size=(trials, 4))
        supports.append(y)
        price = prices if h else 1.-prices
        weighted.append(signals[:, :, None, None]*out[..., None]*price)
    y = np.concatenate(supports, axis=2)
    weights = np.concatenate(weighted, axis=2)
    best = np.einsum("dskl,dslt->dskt", abs(y[..., :, None]-y[..., None, :]),
                     weights).min(axis=2)
    issued = np.sum(abs(forecasts[:, :, None, :]-y[..., None])*weights, axis=2)
    d = np.sum(issued-best, axis=1)
    return float((d.max(axis=1)**2-np.einsum("ij,j->i", d, measure)).max())


def menu_checks(t, rng, verify, trials=32):
    menu = Menu(t)
    ans = menu.solve()
    q, r = menu.rows(ans.pairs)
    np.testing.assert_allclose(float(np.sum(ans.dual*r)), ans.lower)
    assert (np.einsum("ij,i->j", q, ans.dual) <= 1.+1.e-12).all()
    direct, count = action_solution(t) if verify else (np.nan, 0)
    excess = conditional_trials(rng, t, ans.masses, trials)
    if excess > 1.e-9 or (verify and abs(ans.cost-direct) > 2.e-7):
        raise ArithmeticError("Disagreement on conditional loss")
    return dict(users=len(t), first=t[0], last=t[-1], upper=ans.cost, lower=ans.lower,
                gap=ans.cost-ans.lower, equal=ans.uniform_cost, rounds=ans.iterations,
                inequalities=ans.hypotheses, retained=len(q), direct_rows=count,
                direct_gap=abs(ans.cost-direct), draws=trials, physical_excess=excess,
                first_mass=ans.masses[0], last_mass=ans.masses[-1])


def boundary_trial(obj, x):
    """The limiting adversary uses two signals and low-only within-class errors."""
    t = obj.point(x)
    r = (1.-x)/2.
    # At signal L, the lower-class label is arbitrarily close to 1. Predict 0
    # up to t, then predict the correct value. At signal R, report 1 from t.
    # For x=1/3 these are right limits as t tends to zero, excluding the
    # atom at 0 from the second integral.
    p = (1.-2.*r)/(1.-r)
    # At signal R the lower and upper labels are 0 and 1, respectively.
    d = p*(1.-t)+(1.-p)*(1.-t)-t
    # Split integrals are evaluated without the cumulative mass identities.
    from scipy.integrate import quad
    def integrate(fn, lo, hi):
        def integrand(u):
            v = obj.point(u)
            return 2.*u*fn(v)/(1.-2.*v)
        return quad(integrand, lo, hi, epsabs=1.e-13)[0]

    def err(v):
        return (1.-p)*(1.-v)-v
    left = obj.atom+4.*quad(lambda v: 1.-v, 0., t)[0]+integrate(lambda v: 1.-v, x, 1./3.)
    right = 4.*quad(err, t, r)[0]+integrate(err, 0., x)
    return dict(x=x, price=t, switch=r, low_only=p, worst_at_price=d,
                bound=p*left+right, discrepancy=abs(d*d-(p*left+right)))


def cost_primitives(obj, t):
    """Mass and first moment strictly inside the left edge piece through price t."""
    if t <= 0.:
        return 0., 0.
    if t >= obj.support:
        return obj.extra, obj.moment
    x = brentq(lambda x: obj.point(x)-t, 0., 1./3., xtol=1.e-15)
    e = obj.integral(x, 1./3.)
    return e, .5*(e-(1./9.-x*x))


def compete(obj, t, r):
    """Within-class type plus a switch on the opposite side of the report."""
    e, m = cost_primitives(obj, t)
    u, k = cost_primitives(obj, r)
    p = (1.-2.*r)/(1.-r)
    d = 1.-2.*t
    cost_l = obj.atom+4.*t-2.*t*t+e-m
    cost_r = (2.*(r-t)**2+r*(u-e)-(k-m))/(1.-r)
    return d*d-p*cost_l-cost_r


def run(dest, irregular, seed):
    dest.mkdir(parents=True, exist_ok=True)
    obj = Continuous()
    boundary = pd.DataFrame([boundary_trial(obj, x) for x in np.linspace(0., 1./3., 257)])
    if boundary.discrepancy.max() > 1.e-10:
        raise ArithmeticError("Boundary equation mismatch")
    boundary.to_csv(dest/"boundary.csv", index=False, float_format="%.17g")
    prices = np.unique(np.r_[np.linspace(0., obj.support, 51), np.linspace(0., .5, 101)])
    support = np.unique(np.r_[np.linspace(0., obj.support, 51), np.linspace(0., .5, 201)])
    rows = []
    for t in prices:
        options = [(compete(obj, t, r), r) for r in support if r > t]
        if not options:
            continue
        e, r = max(options)
        if e > 1.e-10:
            raise ArithmeticError("Boundary case violated")
        rows.append(dict(price=t, alternatives=len(options), largest_gap=e, worst_switch=r))
    pd.DataFrame(rows).to_csv(dest/"boundary_grid.csv", index=False, float_format="%.17g")
    rng = np.random.default_rng(seed)
    summary = []
    for i in range(irregular):
        n = rng.integers(2, 8)
        t = np.sort(rng.choice(1001, size=n, replace=False))/1000.
        summary.append(dict(trial=i, kind="irregular", **menu_checks(t, rng, True)))
    for n in (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160):
        t = np.linspace(0., 1., n+1)
        row = menu_checks(t, rng, n <= 6)
        summary.append(dict(trial=n, kind="regular", **row))
        print(n, row["upper"], row["gap"], row["rounds"], flush=True)
    pd.DataFrame(summary).to_csv(dest/"menus.csv", index=False, float_format="%.17g")
    print(obj.cost, obj.atom, obj.moment, obj.support, obj.extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("results/class_checks"))
    p.add_argument("--irregular", type=int, default=192)
    p.add_argument("--seed", type=int, default=227342)
    a = p.parse_args()
    run(a.dest, a.irregular, a.seed)
