"""P242/244. Check common-mixture factors against exhaustive small arrangements."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.common_mixture import Menu
from experiments.regret_checks import table
from experiments.regret_repair import top
from experiments.regret_repair_checks import linear


def vertices(raw):
    """Intersect slope-zero hyperplanes and simplex faces for two or three laws."""
    m, n, length = raw.shape
    if n not in (2, 3):
        raise ValueError("Enumeration is for a simplex of dimension one or two")
    steps = np.diff(raw, axis=2).transpose(0, 2, 1).reshape(-1, n)
    rows = np.vstack([np.eye(n), steps])
    if n == 2:
        roots = np.column_stack([rows[:, 1], -rows[:, 0]])
    else:
        i, j = np.triu_indices(len(rows), k=1)
        roots = np.cross(rows[i], rows[j])
    den = roots.sum(axis=1)
    keep = abs(den) > 1.e-13
    v = roots[keep]/den[keep, None]
    v = v[v.min(axis=1) >= -1.e-10].clip(0., 1.)
    return v/v.sum(axis=1, keepdims=True)


def interval_minima(lines):
    """Check knots and all pairwise crossings of affine losses within each cell."""
    knots = lines.max(axis=0)
    n = len(knots)
    out = np.full((n, n), np.inf)
    np.fill_diagonal(out, knots)
    for j in range(n-1):
        a, d = lines[:, j], lines[:, j+1]-lines[:, j]
        positions = [0., 1.]
        for i, k in combinations(range(len(a)), 2):
            if d[i] != d[k]:
                x = (a[k]-a[i])/(d[i]-d[k])
                if 0. < x < 1.:
                    positions.append(x)
        out[j, j+1] = (a[:, None]+d[:, None]*positions).max(axis=0).min()
    for l in range(2, n):
        i = np.arange(n-l)
        out[i, i+l] = np.minimum(out[i, i+l-1], out[i+1, i+l])
    return out


def joint(labels, costs, minimum, bounds):
    """Independent epigraph problem with order and fixed quantile intervals."""
    m = len(costs)
    mat, rhs = [], []
    for i, block in enumerate(costs):
        for row in block:
            for j, slope in enumerate(np.diff(row)/np.diff(labels)):
                line = np.zeros(m+1)
                line[i], line[-1] = slope, -minimum[i]
                mat.append(line)
                rhs.append(slope*labels[j]-row[j])
        if i:
            line = np.zeros(m+1)
            line[i-1:i+1] = 1., -1.
            mat.append(line)
            rhs.append(0.)
    fit = linprog(np.r_[np.zeros(m), 1.], A_ub=mat, b_ub=rhs,
                  bounds=[*bounds, (1., None)],
                  options={"primal_feasibility_tolerance": 1.e-10,
                           "dual_feasibility_tolerance": 1.e-10})
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.fun


def enumerate_small(y, p, price, rows, tau, alpha):
    unit = np.ones(len(p))
    raw = np.array([table(y, p, u, tau, 0., unit) for u in price])
    points = vertices(raw)
    norm = np.array([table(y, p, u, tau, alpha, unit) for u in price])
    costs = np.einsum("gn,jnl->jgl", rows, norm)
    # Every closed cell of the arrangement has a vertex. At a boundary point
    # all optimum reports of an incident cell remain optimal.
    e = np.einsum("vn,jnl->vjl", points, raw)
    ok = e <= e.min(axis=2, keepdims=True)+1.e-11
    first, last = ok.argmax(2), len(y)-1-ok[:, :, ::-1].argmax(2)
    best = np.ones(len(points))
    minimum = []
    for j, c in enumerate(costs):
        val = interval_minima(c)
        base = val[0, -1]
        minimum.append(base)
        part = val[first[:, j], last[:, j]]
        if base < 1.e-11:
            best[part > 1.e-10] = np.inf
        else:
            best = np.maximum(best, part/base)
    i = best.argmin()
    order = linear(y, costs, np.asarray(minimum))
    bounds = list(zip(y[first[i]], y[last[i]], strict=True))
    actual = joint(y, costs, minimum, bounds)
    if abs(actual-max(order, best[i])) > 2.e-6:
        raise ArithmeticError("Inconsistent joint price from exhaustive comparison")
    return best[i], actual, len(points)


def trial(rng, j):
    n = 2+j % 2
    l, m = rng.integers(3, 8), rng.integers(2, 7)
    y = np.sort(rng.choice(40, l, replace=False))/10.
    p = rng.dirichlet(np.ones(l), size=n)
    if j % 13 == 0:
        p = rng.integers(0, 5, size=p.shape).astype(float)
        p[:, -1] += 1.
    if j % 17 == 0:
        p[:] = p[0]
    alpha = (0., 1., -.25, .5)[(j//2) % 4]
    tau = (.25, .5, .75)[(j//8) % 3]
    if j % 3:
        price = np.ones((m, l))
        price[:, rng.integers(1, l):] = np.geomspace(1., rng.uniform(1., 9.), m)[:, None]
    else:
        price = np.exp(np.cumsum(np.sort(rng.uniform(-.6, .6, (m, l)), axis=1), axis=0))
    k = rng.integers(1, n+1) if j % 5 else 0
    rows = (top(n, k) if k else rng.uniform(.1, 1., size=(3, n)))
    r = Menu(y, p, price, rows, tau, alpha).solve()
    prior, exact, count = enumerate_small(y, p, price, rows, tau, alpha)
    gap = max(abs(prior-r.independent_mix), abs(exact-r.optimal.factor))
    if not np.isfinite(gap) or gap > 2.e-6:
        raise ArithmeticError(f"Disagreement in trial {j}: {prior}, {exact}, {r}")
    return dict(trial=j, laws=n, prices=m, labels=l, k=k, tau=tau, alpha=alpha,
                vertices=count, independent=prior, direct=exact, order=r.order,
                factor=r.optimal.factor, uniform=r.equal.factor, residual=r.optimal.residual,
                error=gap, tests=r.tests)

def block_case(n, m, k, tau, eta=.001, epsilon=.05):
    """Single cutoff with disjoint price-specific conflict blocks and equal h."""
    if not 1 <= k < n or not 2 <= m <= n or not 0. < tau < 1. or not 0. < eta < 1.:
        raise ValueError("Invalid rank-sum witness")
    y = np.arange(2*m+1, dtype=float)
    high_mass = (1.-tau)/4.
    price = np.ones((m, len(y)))
    price[:, -1] = np.linspace(1., 1.+epsilon, m)
    theta = tau*(1.+(price[:, -1]-1.)*high_mass)
    if epsilon <= 0. or theta[-1] >= 1.-high_mass:
        raise ValueError("Invalid range of prices")
    block = np.array_split(np.arange(n), m)
    d = np.array([min(k, len(b))/k for b in block])
    c = (1.-eta)*(d.sum()-d)/d
    size = min(np.diff(theta).min(), theta[0], 1.-high_mass-theta[-1])
    tiny = .25*size/max(1., c.max())
    cdf = np.ones((n, len(y)))
    for j, idx in enumerate(block):
        cdf[:, 2*j] = theta[j]+tiny
        cdf[idx, 2*j] = theta[j]-tiny*c[j]
        cdf[:, 2*j+1] = ((theta[j]+theta[j+1])*.5 if j+1 < m else 1.-high_mass)
    p = np.diff(cdf, axis=1, prepend=0.)
    return (y, p, price, top(n, k), tau), (d*(1.+c)).min(), d.sum()


def scale_case(tau, alpha, r):
    """Two prices with opposing mass requirements under normalization."""
    if not 0. < tau < 1. or not 0. < r < .5 or alpha == 0.:
        raise ValueError("Invalid normalization witness")
    a, b = 1.-tau, tau
    c = 1.+4./b
    large = c*r**(-2./abs(alpha))
    k = 1.+4.*(large-1.)/a
    z = np.array([large, c] if alpha > 0. else [c, large])
    h = (z-1.)/(k-1.)
    step = min(a, b)/4.
    slope = step*np.array([1., -.5*r])
    p = np.zeros((2, 4))
    p[:, 0] = b-step, b+step*r
    p[:, 1] = 1.-h-p[:, 0]
    p[:, 2] = b*h+(slope-a*(1.-h))/k
    p[:, 3] = h-p[:, 2]
    w = np.ones((2, 4))
    w[1, 2:] = k
    return np.arange(4.), p, w, np.eye(2), tau, alpha


def witnesses():
    for n in range(2, 9):
        for m in range(2, n+1):
            for k in sorted({1, n//2, n-1}):
                for tau in (.25, .5, .75):
                    for eta in (.05, .0001):
                        args, lower, upper = block_case(n, m, k, tau, eta)
                        for alpha in (0., 1.):
                            menu = Menu(*args, alpha)
                            sol = menu.solve()
                            sub = []
                            if k == 1 and n == m and alpha == 0.:
                                y, p, w, groups, _ = args
                                for index in range(m):
                                    r = Menu(y, p, np.delete(w, index, axis=0), groups, tau)
                                    sub.append(r.solve().optimal.factor)
                            if (sol.optimal.factor < lower-1.e-6
                                    or sol.optimal.factor > upper+1.e-6
                                    or (sub and max(sub) > 1.+1.e-6)):
                                raise ArithmeticError("Block factor outside proposed range")
                            yield dict(n=n, m=m, k=k, tau=tau, eta=eta, alpha=alpha,
                                       lower=lower, factor=sol.optimal.factor,
                                       upper=upper, omit_max=max(sub) if sub else np.nan,
                                       residual=sol.optimal.residual)


def scaled():
    for tau in (.25, .5, .75):
        for alpha in (-1., -.5, .5, 1.):
            for r in (.25, .125, .0625, .03125, .015625):
                args = scale_case(tau, alpha, r)
                k = args[2].max()
                opt = Menu(*args).solve()
                lower, upper = .5/r, 2.*k**(.5*abs(alpha))
                if (opt.optimal.factor < lower-1.e-5 or opt.optimal.factor > upper+1.e-5):
                    raise ArithmeticError("Unexpected normalization factor")
                yield dict(tau=tau, alpha=alpha, r=r, largest_price=k, lower=lower,
                           upper=upper, factor=opt.optimal.factor, residual=opt.optimal.residual)


def run(dest, trials):
    if trials < 1:
        raise ValueError("No tests")
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(244)
    for name, rows in [("random", (trial(rng, i) for i in range(trials))),
                       ("blocks", witnesses()), ("growth", scaled())]:
        stats = pd.DataFrame(rows)
        stats.to_csv(dest/(name+".csv"), index=False, float_format="%.17g")
        print(name, len(stats), stats.factor.max(), stats.residual.max(),
              stats.error.max() if "error" in stats else "", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/mixture_checks"))
    parser.add_argument("--trials", type=int, default=1024)
    args = parser.parse_args()
    run(args.dest, args.trials)
