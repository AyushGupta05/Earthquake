"""Hindsight bounds on two fixed directions. No forecasting or model selection."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import decision_diagnostics as source


TREE = "catExpandedMAE"
BASELINES = (TREE, "mix", "pool")
CANDIDATES = ("P248", "P274")
DEST = Path("results/direction")


def slopes(y, baseline, change):
    """Right derivative of each absolute loss at step zero, including exact ties."""
    return np.where(baseline == y, np.abs(change), np.sign(baseline-y)*change)


class PathLoss:
    """Sample MAE change on [0,1], expressed as a convex polygon."""
    def __init__(self, y, b, a):
        if (not len(y) or y.ndim != 1 or b.shape != y.shape or a.shape != y.shape
                or not all(np.isfinite(z).all() for z in (y, b, a))):
            raise ValueError("Need matched finite vectors")
        y, b, a = [np.asarray(z, dtype=float) for z in (y, b, a)]
        d = a-b
        n = len(y)
        self.y, self.b, self.d = y, b, d
        self.start = math.fsum(np.abs(b-y))/n
        self.end = math.fsum(np.abs(a-y))/n
        self.rate = math.fsum(slopes(y, b, d))/n
        # Only a strict crossing makes an interior corner.
        cross = ((y > b) & (y < a)) | ((y < b) & (y > a))
        knots = (y[cross]-b[cross])/d[cross]
        knots, index = np.unique(knots, return_inverse=True)
        jumps = np.bincount(index, weights=2*np.abs(d[cross])/n)
        self.x = np.r_[0., knots, 1.]
        if not np.all(np.diff(self.x) > 0):
            raise ArithmeticError("Corner too close to an endpoint")
        # Integrate slopes interval by interval. Direct endpoint and optimum
        # checks below guard against cumulative floating point drift.
        rates = np.cumsum(np.r_[self.rate, jumps])
        self.cost = np.r_[0., np.cumsum(np.diff(self.x)*rates)]
        if not np.isfinite(self.cost).all():
            raise ArithmeticError("Nonfinite path")
        self.k = int(self.cost.argmin())
        self.error = max(abs(self.cost[-1] - (self.end-self.start)),
                         abs(self.cost[self.k] - self.direct(self.x[self.k])))
        if self.error > 2.e-10*max(self.start, self.end, 1.e-12):
            raise ArithmeticError("Integrated loss differs from direct calculation")

    def value(self, s):
        return float(np.interp(s, self.x, self.cost))

    def direct(self, s):
        return math.fsum(np.abs((self.b-self.y) + s*self.d)-np.abs(self.b-self.y))/len(self.y)

    def sublevel(self, cap):
        """Closed interval where MAE change is <= cap. Strictness checked separately."""
        ok = self.cost <= cap
        if not ok.any():
            return None
        i = int(ok.argmax())
        j = len(ok)-1-int(ok[::-1].argmax())

        def edge(p, q):
            x, y = self.x, self.cost
            return float(x[p]+(x[q]-x[p])*((cap-y[p])/(y[q]-y[p])))

        return (0. if i == 0 else edge(i, i-1),
                1. if j+1 == len(ok) else edge(j, j+1))


def envelope(all_curve, high_curve, cap, target):
    """Relative to tree, seek overall change <= cap and high change < target.

    Intervals are reported as closures. A zero-width intersection can qualify
    when the overall sublevel is a singleton and the high inequality is strict.
    """
    default = dict(feasible=False, positive=False, lo=None, hi=None, best=None,
                   best_high=None, improvement_pct=None, five_pct=False, headroom=None)
    space = all_curve.sublevel(cap)
    if space is None:
        return default
    x = float(np.clip(high_curve.x[high_curve.k], *space))
    dv = high_curve.direct(x)
    if (all_curve.direct(x)-cap > 2.e-10*max(all_curve.start, all_curve.end, 1.e-12)
            or abs(dv-high_curve.value(x)) > 2.e-10*max(high_curve.start, high_curve.end, 1.e-12)):
        raise ArithmeticError("Candidate fails direct check")
    limit = target + high_curve.start
    save = target - dv
    if limit <= 0:
        raise ValueError("Expected positive reference high MAE")
    result = dict(default, feasible=True, best=x, best_high=dv, improvement_pct=100*save/limit,
                  five_pct=save >= .05*limit, headroom=space[1]-space[0])
    if save <= 0:
        return result
    hs = high_curve.sublevel(target)
    if hs is None:
        raise ArithmeticError("High-loss boundary unresolved")
    l, h = max(space[0], hs[0]), min(space[1], hs[1])
    if h <= 0 or h < l:
        raise ArithmeticError("Improvement interval unresolved")
    mid = (h+l)/2
    if (all_curve.direct(mid)-cap > 2.e-10*max(all_curve.start, all_curve.end)
            or high_curve.direct(mid) >= target):
        raise ArithmeticError("No positive witness after direct check")
    return dict(result, positive=True, lo=l, hi=h)


def support(y, block, high, b, a):
    _, ix = np.unique(block, return_inverse=True)
    size = np.bincount(ix)
    mass = np.bincount(ix[high], minlength=len(size))
    if not 1 < (mass > 0).sum():
        raise ValueError("Deletion needs at least two high groups")
    v = slopes(y, b, a-b)

    def leave(w, count):
        return (math.fsum(w)-np.bincount(ix, weights=w))/(count.sum()-count)

    ordinary, rare = leave(v, size), leave(v*high, mass)
    paired = (ordinary <= 0.) & (rare < 0.)

    def effective(m):
        w = m/m.sum()
        return float(1./np.dot(w,w))

    return dict(n=len(y), high=int(high.sum()), blocks=len(size), high_blocks=int((mass > 0).sum()),
                eff_high=effective(mass), max_high_share=float(mass.max()/mass.sum()),
                eff_all=effective(size), ties=int((y == b).sum()), ties_high=int((y[high] == b[high]).sum()),
                worst_slope=float(ordinary.max()), worst_slope_high=float(rare.max()),
                omissions_pass=int(paired.sum()), omissions_fail=int((~paired).sum()))


def case(stage, task, seconds, y, group, t, points, method, prior):
    b, a = points[TREE], points[method]
    high = y >= t
    whole = PathLoss(y, b, a)
    tail = PathLoss(y[high], b[high], a[high])
    for name in BASELINES:
        row = prior.loc[seconds, method, name]
        avg = np.abs(y-points[name])
        np.testing.assert_allclose(
            [row.mae, row.mae_high, row.base, row.base_high, row.delta, row.delta_high],
            [whole.end, tail.end, avg.mean(), avg[high].mean(),
             whole.end-avg.mean(), tail.end-avg[high].mean()], atol=4.e-11, rtol=1.e-12)
    row = dict(stage=stage, task=task, seconds=seconds, method=method,
               base=whole.start, base_high=tail.start, delta=whole.end-whole.start,
               delta_high=tail.end-tail.start, slope=whole.rate, slope_high=tail.rate,
               curve_error=max(whole.error,tail.error), **support(y, group, high, b, a))
    for name, refs in (("tree", [TREE]), ("joint", BASELINES)):
        # Use the directly recomputed tree error in the tree comparison.
        if name == "tree":
            cap, target = 0., 0.
        else:
            cap = min(0., *(math.fsum(abs(y-points[r]))/len(y)-whole.start for r in refs[1:]))
            target = min(0., *(math.fsum(abs(y[high]-points[r][high]))/high.sum()-tail.start
                               for r in refs[1:]))
        result = envelope(whole, tail, cap, target)
        row.update({name+"_"+k:v for k, v in dict(result, cap=cap, target=target).items()})
    if row["tree_positive"] != (whole.rate <= 0 and tail.rate < 0):
        raise ArithmeticError("Right derivative disagrees with piecewise optimum")
    return row


def run():
    source.dv.check_seals()
    data = []
    for stage, tasks in source.TASKS.items():
        for task in tasks:
            path = source.dv.PUBLIC/stage/(task+"_pairs.csv")
            pairs = pd.read_csv(path, float_precision="round_trip").set_index(
                ["seconds","method","reference"], verify_integrity=True)
            for sec, y, g, cutoff, points, _ in source.load(stage,task):
                for method in CANDIDATES:
                    data.append(case(stage,task,sec,y,g,cutoff,points,method,pairs))
            print(stage, task, "reconciled", flush=True)
    rows = pd.DataFrame(data)
    if len(rows)!=58 or rows.duplicated(["stage","task","seconds","method"]).any():
        raise ArithmeticError("Expected two directions in each of 29 cells")
    DEST.mkdir(parents=True, exist_ok=True)
    rows.to_csv(DEST/"segments.csv", index=False, float_format="%.17g")
    print(rows.groupby(["stage","method"])[["tree_positive","tree_five_pct",
                                            "joint_positive","joint_five_pct"]].sum().to_string())


if __name__ == "__main__":
    run()
