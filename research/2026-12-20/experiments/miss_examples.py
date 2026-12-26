"""P102. A quadratic number of different greatest profiles can be necessary."""
import argparse
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.continuum_oracle import forecast, multipliers
from experiments.miss_budget import train


def example(m, multiplier=1):
    if not isinstance(m, int) or m < 2 or multiplier <= 0:
        raise ValueError("Use at least two moving rows and positive scaling")
    z = [Q(1, 4)+Q(i, 100*m*m) for i in range(m+1)]
    rows = [(0, Q(1, 2)+Q(i, 4*m), 0, 1, 1) for i in range(1, m+1)]
    zero = [m]+[1]*(m-1)+[1+Q(1, 2*m)]
    rows.extend((0, 0, t, v*multiplier, 1) for t, v in zip(z, zero))
    # These thresholds are distinct, including across different denominator cells.
    bounds = [(Q(k)/(multiplier*(m-j+Q(1, 2*m))), j, k)
              for j in range(m//2+1) for k in range((3*m+3)//4, m+1)]
    return rows, z, sorted(bounds)


def exact(rows, eta, cap=1, lipschitz=2, eps=Q(1, 20), kind="all"):
    """Exhaustive on weight vertices, threshold intervals and cuts at each violation."""
    rows = [tuple(map(Q, a)) for a in rows]
    cap, k, eps, eta = map(Q, (cap, lipschitz, eps, eta))
    if (not 0 <= eps < Q(1, 2) or cap <= 0 or k < 1 or eta < 0 or not rows or len(rows) > 48
            or any(not 0 <= u-r <= cap or w < 0 or n < 1 or n.denominator != 1
                   for r, u, y, w, n in rows)):
        raise ValueError("Invalid small example")
    s = (1-1/k)/cap
    profiles = list(multipliers([n for *_, n in rows], kind))
    cuts = []
    for _ in range(len(rows)+1):
        pred = [forecast(cuts, s, r, u) for r, u, *_ in rows]
        events = sorted(set(pred) | {v for a in rows for v in (a[0], a[2])})
        for l, h in zip(events, events[1:]):
            # Right of l, true state of each threshold comparison is constant through h.
            active = [a for a, x in zip(rows, pred) if a[3] and a[0] < h <= x]
            def valid(kept):
                for q in profiles:
                    credit = sum(w*q[n] for r, u, y, w, n in rows if r < h <= y)
                    charge = sum(w*q[n]*(1 if y < h else 2*eps-1)
                                 for r, u, y, w, n in kept)
                    if charge > (1-eps)*eta*credit:
                        return False
                return True
            if valid(active):
                continue
            # The candidate with exact equality at l stops there. Check the
            # surviving rows immediately to the right with the same credit.
            for c in sorted({(l-r)/(u-r) for r, u, *_ in active}, reverse=True):
                if valid([a for a in active if (l-a[0])/(a[1]-a[0]) < c]):
                    cuts.append((l, c))
                    break
            break
        else:
            return cuts, pred
    raise ArithmeticError("Failed to find a complete feasible rule")


def count(m):
    data, points, ratios = example(m)
    if len({q for q, _, _ in ratios}) != len(ratios):
        raise ArithmeticError("Repeated path threshold")
    r, u, y, w, n = np.array(data, dtype=float).T
    earlier = Q(1, 2)
    steps = 0
    before = r[:m]
    for threshold, j, k in ratios:
        i = m-k
        for eta, active in (((earlier+threshold)/2, False), (threshold, True)):
            op, _ = train(r, u, y, w, n, float(eta), lipschitz=1., eps=0.)
            report = op.predict(r[:m], u[:m])
            if (np.any(report < before-1.e-12) or
                    bool(report[i] > float(points[j])+1.e-12) != active):
                raise ArithmeticError("A predicted path change did not occur")
            before = report
        earlier = threshold
        steps += 1
    return dict(rows=len(data), movers=m, checks=2*steps, changes_lower_bound=steps,
                minimum=float(ratios[0][0]), maximum=float(ratios[-1][0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/miss_examples.csv"))
    args = parser.parse_args()
    result = pd.DataFrame(count(m) for m in (4, 8, 16, 32, 64, 128))
    print(result.to_string(index=False))
    result.to_csv(args.dest, index=False, float_format="%.16g")
