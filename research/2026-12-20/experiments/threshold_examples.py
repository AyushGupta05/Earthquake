"""P267. Finite checks for the conditional mean inverse and the need for a cutoff query."""
from __future__ import annotations

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import threshold_means as tm


ROOT = Path("results/threshold_means")
PRICES = (0., .125, 1., 4., 16., 64.)


def expected(p, matrix):
    return np.einsum("ij,jk->ik", p, matrix, optimize=False)


def report_error(a, b):
    err = [abs(x-y).reshape(len(x), -1).max(axis=1) for x, y in zip(a, b, strict=True)]
    return np.maximum.reduce(err)


def evaluate(law, x, p, t, k, noise, rng):
    """Use direct finite sums as the reference for risks and predicted reports."""
    high = x >= t
    above = 1.+(k-1.)*(x[:, None] >= x[None, 1:])
    below = 1.+(k-1.)*(~high)
    mu = (p*x).sum(axis=1)
    plus = expected(p*x, above)/expected(p, above)
    minus = (p*below*x).sum(axis=1)/(p*below).sum(axis=1)
    true = mu, plus, minus
    target = tm.profile(x, p, t, k)
    discrepancy = report_error(true, target).max()
    if not discrepancy <= 1.e-11:
        raise ArithmeticError("Population training targets disagree")
    reports = tuple(v+rng.uniform(-noise, noise, size=v.shape) for v in true)
    eps = report_error(true, reports)
    dec = tm.decode(x, *reports, t, k)
    gap = x[:, None]-x
    call = expected(p, np.maximum(gap, 0.))
    surv = p[:, high].sum(axis=1)
    scale = (p*abs(x-t)).sum(axis=1)
    err_call = abs(call-dec.call).max(axis=1)
    err_high = scale*abs(surv-dec.survival)
    b, a = tm.constants(k)
    checks = [err_call-b*eps, err_high-a*eps]
    ordinary = expected(p, abs(gap))
    tail = expected(p*high, abs(gap))
    rr, rel = [], []
    for price in PRICES:
        cost = ordinary+price*tail
        idx = np.searchsorted(x, dec.choose(price))
        regret = cost[np.arange(len(p)), idx]-cost.min(axis=1)
        bound = tm.regret_bound(k, price)*eps
        rr.append(regret)
        rel.append(np.divide(regret, bound, out=np.zeros_like(regret), where=bound > 0.))
        checks.append(regret-bound)
    worst = np.max(checks)
    if not worst <= 2.e-10:
        raise ArithmeticError(f"Failed simultaneous inverse check by {worst}")
    return dict(law=law, grid=len(x), threshold=t, k=k, noise=noise,
                n=len(p), decisions=len(p)*len(PRICES), max_error=eps.max(),
                target=discrepancy, call=err_call.max(), scaled_survival=err_high.max(),
                regret=np.max(rr), fraction=np.max(rel), excess=worst)


def finite_panel():
    rng = np.random.default_rng(267)
    x = np.array([-1., -.5, -.25, 0., .25, 1.])
    p = np.array([np.bincount(v, minlength=len(x))
                  for v in combinations_with_replacement(range(len(x)), 10)])/10.
    yield evaluate("simplex", x, p, 0., 4., 0., rng)
    for n in (2, 3, 5, 9, 17, 33, 65, 129, 257):
        x = np.cumsum(rng.uniform(.2, 2., n))
        x = 2.*(x-x[0])/(x[-1]-x[0])-1.
        t = x[n//2]
        p = np.vstack([rng.dirichlet(np.full(n, s), 16) for s in (.02, .1, 1., 10.)])
        for k in (1.25, 2., 4., 16.):
            for noise in (0., 1.e-8, .0001, .03, .3):
                yield evaluate("random", x, p, t, k, noise, rng)


def ambiguity(delta):
    """The complete one-multiplier profiles approach one another at fixed regret."""
    if not 0. < delta < 1.:
        raise ValueError("Expected an interior offset")
    x = np.array([-1., -delta, 0., delta, 1.])
    p = np.array([[.60, .25, 0., 0., .15], [.60, 0., 0., .25, .15]])
    mu, m, b = tm.profile(x, p, 0.)
    d = tm.decode(x, mu, m, b, 0.)
    a = d.choose(1.)
    np.testing.assert_array_equal(a, [-1., delta])
    weighted_loss = expected(p*(1.+(x >= 0.)), abs(x[:, None]-x))
    regret = weighted_loss-weighted_loss.min(axis=1, keepdims=True)
    # A lower bound for the minimax regret, valid for randomized reports too.
    mixture = (.8*regret[0]+.2*regret[1]).min()
    error = max(abs(mu[1]-mu[0]), abs(m[1]-m[0]).max())
    np.testing.assert_allclose(error, 10.*delta/11., atol=2.e-15, rtol=0.)
    if mixture+.00000000000001 < .04*(1.-delta):
        raise ArithmeticError("Regret lower bound failed")
    return dict(delta=delta, distance=error, reverse=abs(b[1]-b[0]),
                left=a[0], right=a[1], lower=mixture, bound=.04*(1.-delta))


def shells(n):
    """Mean-preserving spreads on disjoint dyadic intervals."""
    if not isinstance(n, int) or not 1 <= n <= 40:
        raise ValueError("Use 1 to 40 shells")
    left = 2.**(-np.arange(1, n+1))
    scale = 2.**(-n)/8.
    mass = scale/left
    neg = 4.*(1.5*left*mass).sum()
    x = np.unique(np.r_[-1., 0., left, 1.5*left, 2.*left])
    p = np.zeros((2, len(x)))
    p[:, 0], p[:, 1] = neg, 1.-neg-mass.sum()
    p[0, np.searchsorted(x, 1.5*left)] = mass
    for v in (left, 2.*left):
        p[1, np.searchsorted(x, v)] += mass/2.
    mu, m, b = tm.profile(x, p, 0.)
    err = max(abs(mu[1]-mu[0]), abs(m[1]-m[0]).max(), abs(b[1]-b[0]))
    w1 = (np.diff(x)*abs(np.cumsum(p[0]-p[1])[:-1])).sum()
    np.testing.assert_allclose(w1, n*scale/2., atol=0., rtol=1.e-13)
    if not 0. < err <= 24.*scale:
        raise ArithmeticError("Dyadic construction failed")
    return dict(shells=n, scale=scale, w1=w1, distance=err, ratio=w1/err,
                reverse=abs(b[1]-b[0]))


def run(root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    tables = {"checks":pd.DataFrame(finite_panel()),
              "ambiguous":pd.DataFrame(ambiguity(2.**(-j)) for j in range(1, 41)),
              "shells":pd.DataFrame(shells(j) for j in range(1, 41))}
    for key, table in tables.items():
        table.to_csv(root/f"{key}.csv", index=False, float_format="%.17g")
        print(key, len(table), table.iloc[-1].to_dict(), flush=True)


if __name__ == "__main__":
    run()
