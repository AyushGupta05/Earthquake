"""Numerical tests of P236. Enumerate all crossings independently of the scanner."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ordered_regret import scan, segment
from experiments.ordered_regret_audit import direct, ordered
from experiments.regret_checks import breakpoints, table


def trial(rng, i):
    n = int(rng.integers(3, 12))
    p = rng.dirichlet(np.full(n, .7), size=5)
    if i % 6 == 0:
        p[0] = 0.
        p[0, [0, -1]] = .5
        p[1] = p[0]
    if i % 11 == 0:
        p[2:] = p[:1]
    if i % 17 == 0:
        p[:, :] = 0.
        p[:, [0, -1]] = .5
    cut = int(rng.integers(1, n))
    price = np.array([1., rng.uniform(1.01, 4.), rng.uniform(5., 256.)])
    law = np.stack([p, segment(p[:1], p[-1:])[0]])
    result = scan(law, [cut], price)[:, 0]
    excess, distance = 0., 0.
    for j, k, a, r in np.ndindex(result.shape):
        e, d = direct(law[j], cut, price[k], a, (5, 1, 2)[r], result[j, k, a, r])
        excess, distance = max(excess, abs(e)), max(distance, d)
    drop = -np.diff(result, axis=1)/(n-1)
    # Extra checks on all ordered sums over line mixtures at an intermediate
    # exponent. Weights here are unrestricted beyond the required order.
    y = np.arange(n, dtype=float)
    alpha = rng.uniform()
    h = np.sort(rng.uniform(size=5))
    points = []
    for v in price:
        r = table(y, law[1], np.where(y >= cut, v, 1.), .5, alpha, np.ones(5))
        points.append(breakpoints(y, r, lambda x: np.sum(np.sort(x)*h)))
    margin = -np.diff(np.array(points), axis=0).min()/(n-1)
    return dict(trial=i, bins=n, excess=excess, outside=distance,
                line=drop[1].max(), universal=drop[:, :, :, :2].max(),
                raw=drop[0, :, 0, 2].max(), normalized=drop[0, :, 1, 2].max(),
                irregular=margin)


def example(n, k, delta, eps, tau=.5, alpha=0.):
    """Three labels suffice. The two optimizer intervals are found by enumeration."""
    if not 2 <= k < n:
        raise ValueError("Need a proper subset including at least two scenarios")
    eta = delta/(k-1)
    if k == 2:
        d = 2.*delta/(1.-2.*delta)
        right = 1.-delta
        slopes = [1.]
        special = 1.-2.*delta
    else:
        d = 2.*delta/(1.-delta)
        right = 1.
        slopes = [(1.-eta)/(k-2)]*(k-2)+[eta*(1.+delta)]
        special = eta*(1.-delta)
    s = special*eps
    points = np.array([-d, 0., 1.])
    def ordinary(z):
        return 0., tau+z, 1.-tau-z
    mass = [ordinary(-right*eps)]+[ordinary(v*eps) for v in slopes]
    mass += [(tau+s, 0., 1.-tau-s)]+[ordinary(0.)]*(n-k-1)
    m = np.array(mass)
    dec = 1.-s/((1.-tau)*(tau+s))
    if m.shape != (n, 3) or (m < 0.).any() or dec <= 0.:
        raise ValueError("Invalid construction")
    def interval(w):
        r = table(points, m, w, tau, alpha, np.ones(n))
        # Scale out epsilon so the crossing test's fixed tie tolerance
        # remains small relative to the constructed slopes.
        return breakpoints(points, r/eps, lambda x: ordered(x, k))
    old = interval(np.ones(3))
    new = interval(np.array([dec, 1., 1.]))
    theory = right/(right+slopes[-1])/(1.+d)
    observed = (old[0]-new[1])/(1.+d)
    return dict(laws=n, worst=k, delta=delta, epsilon=eps, tau=tau, alpha=alpha,
                ratio=1./dec, predicted=theory, observed=observed, gap=abs(theory-observed))


def run(folder, trials):
    if trials < 1:
        raise ValueError("Expected a positive trial count")
    folder.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(236)
    data = pd.DataFrame([trial(rng, i) for i in range(trials)])
    sharp = pd.DataFrame([example(n, k, d, e, t, a)
                          for n in (3, 4, 5, 8) for k in range(2, n)
                          for d in (.1, .03, .01, .003, .001)
                          for e in (.1, .001) for t in (.25, .5, .75)
                          for a in (-min(t/(1.-t), (1.-t)/t), 0., 1.)])
    data.to_csv(folder/"checks.csv", index=False, float_format="%.17g")
    sharp.to_csv(folder/"sharp.csv", index=False, float_format="%.17g")
    print(len(data), data.max().to_dict(), flush=True)
    print(len(sharp), sharp.gap.max(), sharp.groupby("worst")["observed"].max().to_dict(),
          flush=True)
    if (not np.isfinite(data.values).all() or not np.isfinite(sharp.values).all() or
            data[["excess", "line", "universal", "irregular"]].max().max() > 1.e-7 or
            data[["raw", "normalized"]].max().max() > .5+1.e-7 or sharp.gap.max() > 1.e-6):
        raise ArithmeticError("A check of the reversal bounds failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=2048)
    parser.add_argument("--dest", type=Path, default=Path("results/ordered_regret"))
    args = parser.parse_args()
    run(args.dest, args.trials)
