"""P198. Integrate losses one bin at a time and verify a full absolute-error LP."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.cycle_checks import independent
from experiments.midpoint import DIRECT, MODEL, JOINT, PREVIOUS, Law, continuous, recover
from experiments.pair_cycles import Auction
from experiments.projection import UniformBins


def lp_support(q, y, t, w, scales):
    """Fit the point directly with one epigraph per absolute residual."""
    n, m = q.shape
    weights = np.stack((w, w*(y >= t)))/w.sum()/np.array(scales)[:, None]
    a = np.block([[q, -np.eye(n)], [-q, -np.eye(n)]])
    b = np.r_[y, -y]
    eq = np.array([np.r_[np.ones(m), np.zeros(n)]])
    ref = np.abs(q[:, 0]-y)

    def support(price):
        v = (1.-price)*weights[0]+price*weights[1]
        ans = linprog(np.r_[np.zeros(m), v], a, b, eq, [1.], bounds=(0., None),
                      method="highs-ds", options=dict(primal_feasibility_tolerance=1.e-9,
                                                      dual_feasibility_tolerance=1.e-9))
        if not ans.success:
            raise ArithmeticError(ans.message)
        z = np.einsum("ij,j->i", q, ans.x[:m])
        return np.einsum("ij,j->i", weights, ref-np.abs(z-y))
    return support


def integral(f, z, t):
    """Independent uniform-bin calculation of the conditional absolute risk."""
    hi = f.lower+f.width*(np.arange(f.k)+1)
    lo = np.maximum(hi-f.width, t)
    upper, lower = hi-z[:, None], lo-z[:, None]
    area = .5*(upper*np.abs(upper)-lower*np.abs(lower))
    return (np.where(hi > lo, area, 0.)*f.p).sum(1)/f.width


def independent_score(law, z, source):
    f, y, w, t = law.f, law.y, law.w, law.t
    ref = law.ref
    diff = np.abs(ref-y)-np.abs(z-y)
    h = np.stack([diff, diff*(y >= t)], 1)
    g = np.stack([integral(f, ref, b)-integral(f, z, b)
                  for b in (-np.inf, t)], 1)
    frac = {DIRECT:1., MODEL:0., PREVIOUS:law.fraction, JOINT:law.fraction[:, :1]}[source]
    return np.average(h*frac+g*(1.-frac), axis=0, weights=w)


def cases():
    rng = np.random.default_rng(1982)
    for m, k, trial in product((3, 6, 11), (4, 22), range(4)):
        n = 17
        t = (-1.5, .23, .5, 5.)[trial]
        y = rng.standard_normal(n)
        y[:2] = [t, t+.1]
        q = rng.standard_normal((n, m))
        q[:, 1] = y+q[:, 1]*.3
        q[:3, 2] = y[:3]
        q[3:5, -1] = t
        x = rng.uniform(size=(n, k))
        x[::2, k//2:] = 0.
        f = UniformBins(x, -.5, 1./k)
        w = rng.uniform(.1, 1., n)
        group = np.arange(n)//2
        frac, old, _ = recover(f, q, y, t, group, w, split=group%3)
        law = Law(f, q, y, t, w, frac)
        tab = law.tables(old)
        for name, table in tab.items():
            errors = []
            margin = np.inf
            eye = np.eye(m)
            for i in range(m):
                for j in range(i+1):
                    p = .5*(eye[i]+eye[j])
                    value, plane = law.score(p, name, gradient=True)
                    check = independent_score(law, (q[:, i]+q[:, j])*.5, name)
                    errors.extend((np.abs(check-value).max(), np.abs(check-table[:, i, j]).max()))
                    other = rng.dirichlet(np.ones(m))
                    bound = np.einsum("ij,j->i", plane, other)
                    margin = min(margin, np.min(bound-law.score(other, name)))
            if max(errors) > 1.e-10 or margin < -1.e-10:
                raise ArithmeticError("Failure to reproduce a loss or supporting plane")
            z = Auction(table).optimize()
            result = continuous(law, z.p, z.scales, source=name, steps=160,
                                absolute=1.e-8, relative=1.e-6)
            lo, hi = np.nan, np.nan
            if name == DIRECT:
                spec = lp_support(q, y, t, w, z.scales)
                # Compare intervals. The iterative optimizer can stop with
                # a nonzero feasible gap, so compare upper and lower ends.
                lo, hi = bracket(spec)
                if result.lower > hi+1.e-7 or result.upper < lo-1.e-7:
                    raise ArithmeticError("LP and feasible interval do not meet")
                if hi-result.lower > 1.e-4:
                    raise ArithmeticError("Direct controls did not resolve the LP")
            if result.lower < z.lower-1.e-8:
                raise ArithmeticError("Continuous optimizer discarded its feasible start")
            yield dict(m=m, bins=k, trial=trial, source=name, error=max(errors), margin=margin,
                       initial=z.lower, lower=result.lower, upper=result.upper, gap=result.gap,
                       steps=result.calls, lp_lower=lo, lp_upper=hi)


def bracket(support):
    """Use the two best endpoints updated at a supporting price as a chord."""
    left, right = support(0.), support(1.)
    low, high = 0., 1.
    for _ in range(36):
        t = (low+high)/2.
        x, y = z = support(t)
        if (1.-t)*x > 2.*t*y:
            low, left = t, z
        else:
            high, right = t, z
    # Determine the best product on the final chord without a closed-form root.
    from scipy.optimize import minimize_scalar

    def obj(s):
        x, y = (1.-s)*left+s*right
        return -(max(0., x)**2*max(0., y))**(1./3.)
    v = min(obj(0.), obj(1.), minimize_scalar(obj, bounds=(0., 1.), method="bounded").fun)
    a, b = independent(support, -v)
    return max(-v, a), b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/cycle_checks"))
    opts = parser.parse_args()
    with threadpool_limits(1):
        df = pd.DataFrame(list(cases()))
    opts.dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(opts.dest/"integration.csv", index=False, float_format="%.16g")
    print(len(df), df.error.max(), df.gap.max())
