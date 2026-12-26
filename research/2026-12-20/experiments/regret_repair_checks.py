"""P237. Independent full-menu linear programs and sharpness witnesses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.regret_checks import table
from experiments.regret_repair import factor, solve, top


def linear(labels, costs, target=None):
    """Epigraph constraints from every affine piece of each group."""
    n = len(costs)
    slope = np.diff(costs, axis=2)/np.diff(labels)
    offset = costs[:, :, :-1]-slope*labels[:-1]
    a = np.zeros((slope.size+n-1, n+1))
    b = np.zeros(len(a))
    b[:slope.size] = -offset.ravel()
    width = slope.size//n
    for j in range(n):
        use = slice(j*width, (j+1)*width)
        a[use, j] = slope[j].ravel()
        a[use, -1] = -1. if target is None else -target[j]
        if j:
            a[slope.size+j-1, j-1:j+1] = 1., -1.
    cost = np.r_[np.zeros(n), 1.]
    q = linprog(cost, A_ub=a, b_ub=b,
                bounds=[(labels[0], labels[-1])]*n+[(0. if target is None else 1., None)],
                options={"primal_feasibility_tolerance": 1.e-10,
                         "dual_feasibility_tolerance": 1.e-10})
    if not q.success:
        raise ArithmeticError(q.message)
    return q.fun


def compare(y, p, w, groups, tau, alpha, limit):
    r = solve(y, p, w, groups, tau, alpha)
    direct = np.stack([np.einsum("gn,nm->gm", groups,
                                  table(y, p, u, tau, alpha, np.ones(len(p)))) for u in w])
    base = np.array([linear(y, cost[None]) for cost in direct])
    target = linear(y, direct, base)
    if (np.any(np.diff(r.ordered) < 0.) or r.ratio > limit+2.e-7
            or abs(r.ratio-target) > 2.e-6):
        raise ArithmeticError(f"Order repair mismatch {r.ratio}, {target}, {limit}")
    return dict(gap=abs(r.ratio-target), factor=r.ratio, bound=limit,
                minimum_error=abs(r.minimum-base).max(), optimum=target,
                violation=max(0., -np.diff(r.independent).min()))


def example(n, k, tau, alpha, epsilon):
    """Use k=0 for the maximum of two sums."""
    a, b = 1.-tau, tau
    small = .4*min(a, b)
    p = np.zeros((n, 4))
    if k:
        d = min(n-k, k-1)
        if d < 1:
            raise ValueError("The witness needs 1 < k < n")
        q = np.sqrt(k/(d+1.))
        z = q/(1.+q)
        sigma = epsilon*a*b*(1.+epsilon*a)**-alpha
        y = np.array([-1./(d*z), 0., 1., small/(d*sigma)])
        p[:d, 1] = b-small/d
        p[d, 0] = b+small*z
        p[d+1:, 1] = b
        p[:, 2] = 1.-p.sum(axis=1)
        p[d+1:d+k, 2:] = 0., a
        groups, limit = top(n, k), factor(n, k)
    else:
        if n != 4:
            raise ValueError("The two-sum example uses four scenarios")
        h = small/(epsilon*a*b)
        y = np.array([-h, 0., 1., h])
        p[:2, 1] = b+small, b-small
        p[:2, 2] = 1.-p[:2, 1]
        p[2:, 0] = b*(1.+epsilon)/(1.+epsilon*b), b
        p[2:, 3] = 1.-p[2:, 0]
        groups, limit = np.array([[0., 1., 1., 0.], [1., 0., 0., 1.]]), 1.5
    w = np.ones((2, len(y)))
    w[1, -1] += epsilon
    return y, p, w, groups, tau, alpha, limit


def random_test(rng, j):
    m = rng.integers(3, 9)
    n = rng.integers(3, 8)
    y = np.sort(rng.choice(100, m, replace=False))/100.
    p = rng.dirichlet(np.full(m, .5), size=n)
    count = rng.integers(2, 8)
    w0 = np.exp(rng.uniform(-1., 1., m))
    tilt = np.sort(rng.uniform(-.8, .8, (count, m)), axis=1)
    if j % 3 == 0:
        tilt = .65*(tilt > 0.)
    w = w0*np.exp(np.cumsum(tilt, axis=0))
    tau = (.25, .5, .75)[j % 3]
    alpha = (-min(tau/(1.-tau), (1.-tau)/tau), 0., .5, 1.)[(j//3) % 4]
    if j % 5:
        k = rng.integers(2, n)
        groups = top(n, k)
        limit = factor(n, k)
    else:
        k = 0
        groups = rng.uniform(.01, 1., (rng.integers(2, 9), n))
        limit = 1.5
    groups *= rng.uniform(.5, 2., n)
    return dict(trial=j, n=n, k=k, prices=count, tau=tau, alpha=alpha,
                **compare(y, p, w, groups, tau, alpha, limit))


def witnesses():
    for n, k in [(4, 0), (3, 2), (5, 2), (4, 3), (5, 3), (7, 4), (8, 6)]:
        for tau in (.25, .5, .75):
            for alpha in (-min(tau/(1.-tau), (1.-tau)/tau), 0., 1.):
                for eps in (.01, .001, .0001, .00001, .000001):
                    yield dict(n=n, k=k, tau=tau, alpha=alpha, epsilon=eps,
                               **compare(*example(n, k, tau, alpha, eps)))


def run(dest, trials):
    if trials < 1:
        raise ValueError("No random trials")
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(237)
    for key, data in [("sharp", witnesses()), ("random", (random_test(rng, j)
                                                           for j in range(trials)))]:
        f = pd.DataFrame(data)
        f.to_csv(dest/(key+".csv"), index=False, float_format="%.17g")
        print(key, len(f), f[["gap", "minimum_error", "factor", "violation"]].max(),
              (f.factor > 1.+1.e-7).sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/regret_repair"))
    parser.add_argument("--trials", type=int, default=2048)
    args = parser.parse_args()
    run(args.dest, args.trials)
