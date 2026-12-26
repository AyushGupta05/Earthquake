"""P261 independent optimization over eventwise label knots and residual signs."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.transport_fit import Design, Frontier, Risk, FEAS, GAP


def brute(risk, spec, cap=None):
    """LP with one epigraph per event and endpoint. Enumerate all optional subsets."""
    # Within every queried interval and fixed sign pattern the expression
    # is linear between reference point forecasts.
    events = np.unique(risk.event)
    n, d = len(events), spec.dim
    width = d+2*n+2
    ub, rhs = [], []
    bounds = [(None, None)]*width
    a, domain = spec.domain()
    for row in a:
        ub.append(np.r_[row, np.zeros(width-d)])
        rhs.append(1.)
    bounds[:d] = domain
    bounds[-2] = (None, 0. if cap is None else cap)
    bounds[-1] = (None, 0.)
    for j in range(2):
        optional, forced, prob = [], [], np.zeros(n)
        for i, event in enumerate(events):
            ix = risk.event == event
            y = risk.y[ix][0]
            l, u = y-risk.radius, y+risk.radius
            if j and risk.mode == "moving":
                if u < risk.t:
                    continue
                (optional if l < risk.t else forced).append(i)
                l = max(l, risk.t)
            elif j and y < risk.t:
                continue
            else:
                forced.append(i)
            b, w, x = risk.p[ix], risk.w[ix], risk.x[ix]
            prob[i] = w.sum()
            signs = np.asarray(list(product([-1., 1.], repeat=len(w))))
            for label in np.unique(np.r_[l, u, np.clip(b, l, u)]):
                base = float(w@abs(b-label))
                for s in signs:
                    plane = np.zeros(width)
                    plane[:d] = np.einsum("i,ij->j", w*s, x)
                    plane[d+j*n+i] = -1.
                    ub.append(plane)
                    rhs.append(base-float((w*s)@(b-label)))
        for select in product([False, True], repeat=len(optional)):
            subset = forced+[i for i, use in zip(optional, select, strict=True) if use]
            if subset:
                plane = np.zeros(width)
                plane[d+j*n+np.asarray(subset)] = 1.
                plane[-2+j] = -prob[subset].sum()
                ub.append(plane)
                rhs.append(0.)
    cost = np.zeros(width)
    cost[-2+int(cap is not None)] = 1.
    sol = linprog(cost, np.asarray(ub), np.asarray(rhs), bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance":1.e-9, "dual_feasibility_tolerance":1.e-9})
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.fun


def small(rng, k):
    mode = ("shared", "nominal", "separate", "fixed")[k % 4]
    n = int(rng.integers(1, 6))
    event = np.repeat(np.arange(n), rng.integers(1, 4, size=n))
    # Dyadic labels make interval boundary ties unambiguous.
    centers = rng.integers(-3, 4, size=n)/4.
    centers[0] = [0., .25, .5, .75][k//4 % 4]
    y = centers[event]
    radius = [0., .25, .5, 1.][k//16 % 4]
    weight = rng.integers(1, 7, size=len(event))
    spec = [Design(("mix",), False, False), Design((), False), Design(("mix", "high")),
            Design(("ordinary", "prior"), False)][k//64 % 4]
    pool = rng.integers(-4, 5, size=len(y))/4.
    x = rng.integers(-5, 6, size=(len(y), spec.dim))/4.
    risk = Risk(pool, x, y, event, weight, 0., radius, mode)
    first, second = Frontier(risk, spec).solve()
    sols = [brute(risk, spec), brute(risk, spec, first.values[0]*.5)]
    stats = dict(problem=k, mode=mode, events=n, rows=len(y), radius=risk.radius,
                 first=first.values[0], second=second.values[1])
    for j, point in enumerate([first, second]):
        v = point.values[j]
        err, gap = abs(v-sols[j]), v-point.lower
        violation = max(point.values[1], point.values[0]-(.5*first.values[0] if j else 0.))
        if not (err <= GAP+1.e-8 and -GAP <= gap <= GAP and violation <= FEAS+1.e-12):
            raise ArithmeticError((stats, j, err, gap, violation))
        stats.update({f"error_{j}":err, f"gap_{j}":gap,
                      f"violation_{j}":violation, f"iterations_{j}":point.iterations})
    return stats


def main(dest=Path("results/transport_fit")):
    rng = np.random.default_rng(261)
    df = pd.DataFrame([small(rng, k) for k in range(512)])
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest/"checks.csv", index=False, float_format="%.17g")
    print(df.groupby("mode").size())
    print(df.loc[:, "error_0":].max())


if __name__ == "__main__":
    main()
