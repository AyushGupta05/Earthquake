"""P234. Direct risk programs, continuous integration and boundary witnesses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar
import torch

from experiments.projection import UniformBins
from experiments.regret_median import Pair
from experiments.regret_order import Curve, proxy


def table(y, mass, weights, tau, alpha, scale):
    """Integrate the original check loss at all knots, without CDF differences."""
    m = mass/mass.sum(axis=1, keepdims=True)*weights
    d = y[:, None]-y
    loss = (1.-tau)*d.clip(min=0.)+tau*(-d).clip(min=0.)
    risk = np.einsum("ji,ki->jk", m, loss)
    return (risk-risk.min(axis=1, keepdims=True))*(m.sum(axis=1)**-alpha*scale)[:, None]


def independent(points, risk, power):
    if power == 1.:
        return risk.sum(axis=0).min()
    if power == np.inf:
        # Each law is the upper envelope of its affine loss segments.
        slope = np.diff(risk)/np.diff(points)
        offset = risk[:, :-1]-slope*points[:-1]
        mat = np.column_stack([slope.ravel(), -np.ones(slope.size)])
        sol = linprog([0., 1.], A_ub=mat, b_ub=-offset.ravel(),
                      bounds=[(points[0], points[-1]), (0., None)],
                      options={"primal_feasibility_tolerance": 1.e-10,
                               "dual_feasibility_tolerance": 1.e-10})
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.fun
    def f(x):
        return np.linalg.norm([np.interp(x, points, q) for q in risk], ord=power)
    out = minimize_scalar(f, bounds=(points[0], points[-1]), method="bounded",
                          options={"xatol": 1.e-13})
    if not out.success:
        raise ArithmeticError(out.message)
    return min(out.fun, np.linalg.norm(risk, ord=power, axis=0).min())


def slope_test(rng, i):
    n, m = rng.integers(2, 9), rng.integers(3, 14)
    p = rng.dirichlet(np.full(m, .65), size=n)
    tau = [.1, .25, .5, .75, .9][i % 5]
    if i % 7 == 0:
        p[0] = 0.
        p[0, [0, -1]] = tau, 1.-tau
        if i % 14 == 0:
            p[:] = p[0]
    y = np.linspace(0., 1., m)
    price = np.ones(m) if i % 7 == 0 else np.exp(rng.uniform(-.8, .8, m))
    uplift = np.sort(rng.uniform(-1., 1., m))
    if i % 3 == 0:
        uplift = .7*(uplift > 0.)
    if i % 13 == 0:
        uplift[:] = .3
    scale = rng.uniform(.3, 2., n)
    bound = -min(tau/(1.-tau), (1.-tau)/tau)
    alpha = [bound, 0., .65, 1.][(i//4) % 4]
    power = [1., 2., 3., np.inf][i % 4]
    results = []
    data = []
    for w in (price, price*np.exp(uplift)):
        c = Curve.build(y, p, w, tau, alpha, scale)
        a, b = c.optimal(power)
        if a > b:
            raise ArithmeticError("Reversed interval")
        r = table(y, p, w, tau, alpha, scale)
        v = independent(y, r, power)
        diff = max(abs(np.linalg.norm(c.costs(x), ord=power)-v) for x in (a, b))
        results.append(dict(start=a, end=b, discrepancy=diff, risk_error=abs(r-c.regret).max()))
        data.append(c)
    old, new = results
    ratio = np.exp((1.-alpha)*uplift)
    d_bound = (data[1].slope-data[0].slope*ratio[:-1]).max()
    l_bound = (data[1].left-data[0].left*ratio).max()
    r_bound = (data[0].right*ratio-data[1].right).max()
    reversal = max(old[x]-new[x] for x in ("start", "end"))
    return dict(trial=i, laws=n, support=m, tau=tau, alpha=alpha, power=power,
                before=old["start"], after=new["start"], reversal=reversal,
                discrepancy=max(r["discrepancy"] for r in results),
                risk_error=max(r["risk_error"] for r in results),
                inequality=max(d_bound, l_bound, r_bound))


def proxy_test(rng, i):
    n = rng.integers(3, 23)
    x = np.sort(rng.uniform(size=n))
    if i % 3 == 0:
        x = np.round(x, 1)
    y = np.unique(x)
    tilt = rng.uniform(.001, .2, size=(n, len(y)))
    if i % 4 == 0:
        tilt[::2] = 0.
    if i % 4 == 1:
        tilt[:, y < .5] = 0.
    if i % 4 == 2:
        tilt[:] = 0.
    logw = np.cumsum(np.cumsum(tilt/len(y), axis=1), axis=0)
    w = np.exp(logw+rng.uniform(-1., 1., len(y)))
    tau = rng.uniform(.1, .9)
    z = proxy(x, w, tau)
    d = x[:, None]-y
    loss = (1.-tau)*d.clip(min=0.)+tau*(-d).clip(min=0.)
    value = np.einsum("ij,kj->ik", z*w, loss)
    return dict(trial=i, decisions=n, knots=len(y), mass=z.min(),
                regret=(value.diagonal()-value.min(axis=1)).max())


def breakpoints(y, risk, evaluate):
    """Solve a convex piecewise linear ordered sum by checking all order changes."""
    candidates = [(a, evaluate(b)) for a, b in zip(y, risk.T, strict=True)]
    for j in range(len(y)-1):
        for a in range(len(risk)):
            for b in range(a):
                d = risk[a, j:j+2]-risk[b, j:j+2]
                if d[0]*d[1] < 0.:
                    t = d[0]/(d[0]-d[1])
                    x = (1.-t)*y[j]+t*y[j+1]
                    v = (1.-t)*risk[:, j]+t*risk[:, j+1]
                    candidates.append((x, evaluate(v)))
    best = min(s for x, s in candidates)
    near = [x for x, s in candidates if s <= best+1.e-12]
    return min(near), max(near)


def special(rng, i):
    y = np.linspace(0., 1., rng.integers(5, 16))
    p = rng.dirichlet(np.ones(len(y)), size=2)
    w = rng.uniform(.2, 2., len(y))
    ratio = np.exp(np.sort(rng.uniform(-1., 1., len(y))))
    tau = rng.uniform(.1, .9)
    alpha = rng.uniform(-min((1.-tau)/tau, tau/(1.-tau)), 1.)
    scale = rng.uniform(.4, 1.8, 2)
    h = rng.uniform(.1, .9)
    def objective(r):
        return r.max()+h*r.sum()
    out = [breakpoints(y, table(y, p, q, tau, alpha, scale), objective)
           for q in (w, w*ratio)]
    return dict(trial=i, before=out[0][0], after=out[1][0],
                reversal=max(np.subtract(*out)))


def failures():
    # Each row must exhibit a *strict* reversal under a favorable change.
    rows = []
    def example(name, y, p, w1, w2, tau, alpha, scale, top=1):
        def objective(r):
            return np.sort(r)[-top:].sum()
        assert (np.diff(np.array(w2)/w1) >= 0.).all()
        out = [breakpoints(np.array(y), table(np.array(y), np.array(p, float),
                 np.array(w), tau, alpha, np.array(scale)), objective) for w in (w1, w2)]
        rows.append(dict(example=name, tau=tau, alpha=alpha, initial_min=out[0][0],
                         final_max=out[1][1], reversal=out[0][0]-out[1][1]))
    for alpha in (-1., 0., 1.):
        example("top_two", [-10., -2., 1., 6.],
                [[0, 0, 0, 1], [0, 1, 0, 0], [.75, 0, .25, 0]], [1.]*4, [.5, 1., 1., 1.],
                .5, alpha, [.5, 1., .5], 2)
    for tau in (.1, .25, .5, .75, .9):
        for eps in (.01, .1, 1.):
            example("over", [0., 1.], [[1, 0], [0, 1]], [1., 1.], [1., 2.],
                    tau, 1.+eps, [tau, 1.-tau])
            b = min(tau, 1.-tau)
            a = 1.-b
            alpha = -b/a-eps
            e = (a-b/(-alpha))*.125
            p = [[1.-e, 0., e], [0., 1., 0.]]
            w1, w2 = [1.]*3, [1., 1., 1.02]
            if tau > .5:
                p = [v[::-1] for v in p]
                w1, w2 = w2[::-1], w1[::-1]
            example("under", [0., 1., 2.], p, w1, w2, tau, alpha, [b, a-e])
    return pd.DataFrame(rows)


def integrated(rng, i):
    """Independent exact integration and scalar minimization for continuous bins."""
    k = rng.integers(2, 11)
    t = rng.uniform(.1, k-.1)
    ratio = np.exp(rng.uniform(-1., np.log(256.)))
    a, b = (UniformBins(rng.gamma(.55, size=(1, k)), 0., 1.) for _ in range(2))
    pair = Pair.fit(a, b, t, [ratio])
    knots = np.unique(np.r_[np.arange(k+1), t])
    l, r = knots[:-1], knots[1:]
    mid = (l+r)*.5
    density = np.stack([v.p[0, mid.astype(int)] for v in (a, b)])*np.where(mid >= t, ratio, 1.)
    total = np.sum(density*(r-l), axis=1)
    def value(x):
        # Primitive of |y-x| in y.
        return .5*np.sum(density*((r-x)*abs(r-x)-(l-x)*abs(l-x)), axis=1)
    opt = dict(method="bounded", bounds=(0., k), options={"xatol": 1.e-13})
    low = np.array([minimize_scalar(lambda x: value(x)[j], **opt).fun for j in range(2)])
    results = []
    for normalized in (False, True):
        def objective(x):
            return np.max((value(x)-low)/(total if normalized else 1.))
        q = pair.balance(normalized)
        x = q.item()
        v = minimize_scalar(objective, **opt)
        if not v.success:
            raise ArithmeticError(v.message)
        results.append(dict(trial=i, bins=k, cut=t, price=ratio, normalized=normalized,
                            report=x, value_error=abs(pair.worst(q, normalized).item()-objective(x)),
                            excess=objective(x)-v.fun))
    return results


def run(folder, trials, hist):
    if trials < 1 or hist < 1:
        raise ValueError("Need positive run sizes")
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    def generator(i):
        return np.random.default_rng([234, i])
    def test(fn):
        rng = generator(dict(order=1, proxy=2, two=3)[fn])
        func = dict(order=slope_test, proxy=proxy_test, two=special)[fn]
        return pd.DataFrame([func(rng, i) for i in range(trials)])
    order, mass, two = [test(k) for k in ("order", "proxy", "two")]
    counter = failures()
    rng = generator(4)
    check = pd.DataFrame([z for i in range(hist) for z in integrated(rng, i)])
    for name, data, probe in [
        ("order", order, ["risk_error", "inequality", "discrepancy", "reversal"]),
        ("proxy", mass, ["regret"]), ("two", two, ["reversal"]),
        ("histogram", check, ["value_error", "excess"]), ("reversals", counter, ["reversal"])
    ]:
        data.to_csv(folder/f"{name}.csv", index=False, float_format="%.17g")
        limits = data[probe].max()
        print(name, len(data), limits.to_dict(), flush=True)
        if data.isna().any().any():
            raise ArithmeticError("Missing measurement")
        if name == "reversals":
            if data.reversal.min() <= 0.:
                raise ArithmeticError("Counterexample did not reverse the report")
        elif limits.max() > 1.e-7:
            raise ArithmeticError("Unexpected discrepancy")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("results/regret_checks"))
    p.add_argument("--trials", type=int, default=2048)
    p.add_argument("--hist", type=int, default=512)
    opt = p.parse_args()
    run(opt.dest, opt.trials, opt.hist)
