"""P249. Independent rank checks, exact group experiments and a paired Pareto law."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binom

from experiments.paired_learning import contrast, fixed_margin, path, uniform_margin
from experiments.paired_shortfall import Tail


def crossing_trials(n=4096):
    rng = np.random.default_rng(226249)
    for i in range(n):
        m = int(rng.integers(2, 14))
        if i % 2:
            a, b = rng.integers(0, 5, size=(2, m)).astype(float)
            w = rng.integers(1, 5, size=m).astype(float)
        else:
            a, b = rng.uniform(size=(2, m))
            w = rng.random(m)
        p = float(rng.choice([1., .01, .05, .5, rng.random()]))
        x = contrast(a, b, p, w)
        e = Tail.fit(a, w).mean(p)-Tail.fit(b, w).mean(p)
        independent = path(a, b, p, w)
        if max(abs(x-e), abs(x-independent)) > 2.e-11:
            raise ArithmeticError("Tail integrals disagree")
        yield dict(case=i, n=m, p=p, tied=bool(i % 2), value=x, endpoint=abs(x-e),
                   integrated=abs(x-independent))


def heterogeneous():
    """Eight independent non-identical groups, each with three dependent rows."""
    rng = np.random.default_rng(8249)
    n = 8
    q = rng.uniform(.15, .85, n)
    w = np.arange(1., n+1)
    w /= w.sum()
    b = rng.integers(4, 14, size=(n, 2, 3)).astype(float)
    a = b+rng.integers(-2, 3, size=b.shape)
    mass = (w[:, None, None]*np.stack([1.-q, q], axis=1)[:, :, None])*np.ones(3)/3
    ww = np.repeat(w/3, 3)
    idx = np.arange(n)
    for p in (1., .5, .2, .05, .01):
        truth = contrast(a.ravel(), b.ravel(), p, mass.ravel())
        prob, values = [], []
        for choice in product((0, 1), repeat=n):
            c = np.array(choice)
            prob.append(np.where(c, q, 1.-q).prod())
            values.append(contrast(a[idx, c].ravel(), b[idx, c].ravel(), p, ww))
        np.testing.assert_allclose(np.sum(prob), 1., atol=1.e-13)
        err = np.array(values)-truth
        bound = fixed_margin(2., w.max(), p)
        yield dict(p=p, groups=n, states=len(values), truth=truth, expected=np.dot(prob, values),
                   max_abs=np.max(abs(err)), rmse=np.sqrt(np.dot(prob, err**2)), bound=bound,
                   exceedance=np.dot(prob, abs(err) > bound))


def binomial_failure(n, p, q, bound):
    """Exact probability that the estimate in the two-point example misses its bound."""
    if (not 0 < p <= 1. or not 0 <= q <= 1. or n < 1 or not 0 <= bound <= 2.):
        raise ValueError("Invalid two-point experiment")
    def difference(k):
        return 2.*(min((k/n)/p, 1.)-min(q/p, 1.))
    def first(predicate):
        a, b = -1, n+1
        while b-a > 1:
            m = (a+b)//2
            if predicate(difference(m)):
                b = m
            else:
                a = m
        return b
    lower = first(lambda x: x >= -bound)
    upper = first(lambda x: x > bound)
    return float(binom.cdf(lower-1, n, q)+binom.sf(upper-1, n, q))


def binomial_cases():
    for n, p, frac in product((64, 256, 4096, 65536, 1048576),
                              (.01, .05, .25, 1.), (.25, .5, .95, 1.)):
        q = p*frac
        for scope, b in (("fixed", fixed_margin(1., 1./n, p)),
                         ("band", uniform_margin(1., 1./n, p, 1, 1)),
                         ("wrong_independence", fixed_margin(1., 1./(64*n), p))):
            yield dict(groups=n, p=p, q=q, ratio=frac, scope=scope, bound=b,
                       exceedance=binomial_failure(n, p, q, b))


def pareto_truth(p, d=.25):
    """B = 1/U^2 and A = B plus an independent fair sign times d."""
    if not 0. <= d <= .5 or not .001 <= p <= .5:
        raise ValueError("Threshold must be interior to both survival branches")
    b = 1./p**2
    if not d:
        return 0.
    a = brentq(lambda u:.5/np.sqrt(u-d)+.5/np.sqrt(u+d)-p, b-d, b+d)
    correction = sum((b-a-v)/(np.sqrt(b)+np.sqrt(a+v)) for v in (-d, d))
    return float(a-b+correction/p)


def pareto_trials(repeats=256):
    rng = np.random.default_rng(95249)
    d = .25
    for n, p in product((400, 2400, 20000), (.01, .05, .25, .5)):
        truth = pareto_truth(p, d)
        error = []
        for _ in range(repeats):
            b = 1./(1.-rng.random(n))**2
            a = b+rng.choice([-d, d], n)
            if np.any(abs(a-b) > d+1.e-12):
                raise ArithmeticError("Unrepresentable movement")
            value = contrast(a, b, p)
            error.append(value-truth)
        r = np.asarray(error)
        bound = fixed_margin(d, 1./n, p)
        yield dict(n=n, p=p, truth=truth, repetitions=repeats, bias=r.mean(),
                   rmse=np.sqrt(np.mean(r**2)), max_abs=abs(r).max(),
                   q95=np.quantile(abs(r), .95), bound=bound, violations=sum(abs(r) > bound))


def cancellation():
    for big in (1.e3, 1.e12, 1.e16, 1.e20, 1.e60, 1.e120):
        x, y = [big, 2., 0.], [big, 1., 0.]
        yield dict(common=big, naive=(sum(x)-sum(y))/2.,
                   paired=contrast(x, y, 2./3.), truth=.5)


def run(dest=Path("results/paired_learning")):
    dest.mkdir(exist_ok=True, parents=True)
    for key, func in (("crossings", crossing_trials), ("groups", heterogeneous),
                      ("binomial", binomial_cases), ("pareto", pareto_trials),
                      ("cancellation", cancellation)):
        z = pd.DataFrame(func())
        z.to_csv(dest/f"{key}.csv", index=False, float_format="%.17g")
        print(key, len(z), flush=True)


if __name__ == "__main__":
    run()
