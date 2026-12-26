"""P271. Check the coherent cutoff formula with independent probability-mass LPs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments import mean_repair as mr


DEST = Path("results/mean_repair")


def exhaustive(x, y, mu):
    """All lower chords through the original clipped observations."""
    floor = np.maximum(mu-x, 0.)
    upper = (mu-x[0])*(x[-1]-x)/(x[-1]-x[0])
    c = np.maximum(floor, np.minimum(y, upper))
    c[0], c[-1] = mu-x[0], 0.
    out = c.copy()
    for j in range(1, len(x)-1):
        for a in range(j):
            for b in range(j+1, len(x)):
                s = (x[j]-x[a])/(x[b]-x[a])
                out[j] = min(out[j], c[a]*(1.-s)+c[b]*s)
    return out


def solve(x, j, mu, f, p, w):
    """Represent the two possible classes at the cutoff as two distinct atoms."""
    value = np.insert(x, j, x[j])
    high = (np.arange(len(value)) > j).astype(float)
    call = np.maximum(value[None, :]-x[:, None], 0.)
    q = np.vstack([call, -call, high*w, -high*w])
    a = np.column_stack([q, -np.ones(len(q))])
    b = np.r_[f, -f, p*w, -p*w]
    eq = np.vstack((np.r_[np.ones(len(value)), 0.], np.r_[value, 0.]))
    cost = np.r_[np.zeros(len(value)), 1.]
    def optimize(objective, radius):
        result = linprog(objective, A_ub=a, b_ub=b, A_eq=eq, b_eq=[1., mu],
                         bounds=[(0., None)]*len(value)+[(0., radius)], method="highs",
                         options=dict(primal_feasibility_tolerance=1.e-9,
                                      dual_feasibility_tolerance=1.e-9))
        if not result.success:
            raise ArithmeticError(result.message)
        return result
    first = optimize(cost, None)
    radius = first.fun
    def edge(sign):
        result = optimize(np.r_[sign*call.sum(axis=0), 0.], radius)
        v = result.x[:-1]
        return np.einsum("ij,j->i", call, v), np.sum(high*v)
    return radius, edge(1.), edge(-1.)


def trial(x, j, mu, y, p):
    obj = mr.repair(x[None], np.array([j]), np.array([mu]), y[None], np.array([p]))
    f = exhaustive(x, y, mu)
    w = max(0., 2.*f[j]+x[j]-mu)
    radius, (lo, slo), (hi, shi) = solve(x, j, mu, f, p, w)
    errors = dict(hull_error=np.max(abs(obj.shaped[0]-f)), width_error=abs(w-obj.width[0]),
                  radius_error=abs(obj.radius[0]-radius), low_error=np.max(abs(obj.lower[0]-lo)),
                  high_error=np.max(abs(obj.upper[0]-hi)),
                  probability_error=w*max(abs(slo-obj.survival[0]), abs(shi-obj.survival[0])),
                  violation=mr.violations(obj, np.array([p])))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 2.e-7:
        raise ArithmeticError(str(errors))
    return dict(points=len(x), cutoff=j, radius=radius, width=w,
                changed=abs(obj.survival[0]-p), span=np.max(hi-lo), **errors)


def examples():
    rng = np.random.default_rng(271)
    for n in (3, 4, 5, 6, 8, 11, 16, 26):
        for rep in range(96):
            x = np.cumsum(rng.uniform(.05, 1., n))
            x = 2.*(x-x[0])/(x[-1]-x[0])-1.
            j = rng.integers(1, n-1)
            mass = rng.dirichlet(np.full(n, .7))
            mode = rep % 8
            if mode in (0, 1, 2):
                mass[:] = 0.
                mass[(0, j, n-1)[mode]] = 1.
            mu = np.clip((mass*x).sum(), x[0], x[-1])
            y = (np.maximum(x[None, :]-x[:, None], 0.)*mass).sum(axis=1)
            p = (mass[j:].sum() if mode == 3 else (0. if mode == 4 else
                 1. if mode == 5 else rng.random()))
            if mode >= 6:
                y += rng.normal(size=n)*(.01 if mode == 6 else .5)
            yield dict(case=rep, mode=mode, **trial(x, j, mu, y, float(np.clip(p, 0., 1.))))


if __name__ == "__main__":
    table = pd.DataFrame(examples())
    DEST.mkdir(parents=True, exist_ok=True)
    table.to_csv(DEST/"linear.csv", index=False, float_format="%.17g")
    print(len(table), "problems", 3*len(table), "independent LPs")
    print(table.max(axis=0))
