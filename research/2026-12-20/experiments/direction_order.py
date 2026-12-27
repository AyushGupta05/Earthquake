"""Cost ordering and hindsight ceilings on the two fixed B score partitions."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import fsum

import numpy as np
import pandas as pd

from experiments import decision_diagnostics as source
from experiments.direction_floor import Market, _q
from experiments.direction_floor_prices import high_budget, reference_gaps
from experiments.direction_segments import DEST, TREE

ZERO, ONE = Fraction(), Fraction(1)


def violation(top, other):
    """Exact max of C_top - C_other. Only knots of other are needed.

    Between two such knots this is a convex function. Evaluate both first
    moments at the right endpoint using integer masses and a moving pointer.
    """
    j = 0
    best, denom = 0, 1
    scale = other.W * other._unit
    upper = top.W * top._unit
    for i, t in enumerate(other._x[1:]):
        while j+1 < len(top._left) and top._x[j+1] < t:
            j += 1
        n, d = t.numerator, t.denominator
        left = other._prefix[i]*d + n*(other.W-other._left[i])*other._unit
        right = top._prefix[j]*d + n*(top.W-top._left[j])*top._unit
        diff = left*upper - right*scale
        if diff*denom > best*d:
            best, denom = diff, d
    return Fraction(2*best, denom*scale*upper)


def high_units(m):
    # Full gap to the threshold. The residual atom at one is exactly high.
    return m.W - m._left[-1]


def extremes(m, price):
    """Smallest and largest minimizer of total cost minus price times gain."""
    target = (m.W + price*high_units(m))/2
    return m._x[bisect_left(m._left, target)], m._x[bisect_right(m._left, target)]


@dataclass(frozen=True)
class Solution:
    actions: tuple[Fraction, ...]
    cost: Fraction
    gain: Fraction


def evaluate(bands, actions):
    cost, gain = ZERO, ZERO
    for m, t in zip(bands, actions, strict=True):
        cost += _q(m.scale)*m._price(t)
        gain += _q(m.scale)*high_units(m)*t/m.W
    return Solution(tuple(actions), cost, gain)


def solve(bands, cap):
    """Maximize total high saving subject to an absolute, signed total MAE cap.

    Each group has a convex polygonal cost and linear gain. Binary search each
    list of slopes per unit gain for a price supporting the joint optimum.
    Equal-price segments can all be traversed in the same proportion.
    """
    cap = _q(cap)
    cheapest = tuple(extremes(m, ZERO)[1] for m in bands)
    low = evaluate(bands, cheapest)
    if low.cost > cap:
        return None
    full = evaluate(bands, tuple(ONE if high_units(m) else t
                                  for m, t in zip(bands, cheapest, strict=True)))
    if full.cost <= cap:
        return full
    if low.cost == cap:
        return low
    for m in bands:
        mass = high_units(m)
        if not mass:
            continue
        lo, hi = bisect_right(m._left, Fraction(m.W, 2)), len(m._left)
        while lo < hi:
            mid = (lo+hi)//2
            price = Fraction(2*m._left[mid]-m.W, mass)
            endpoints = [extremes(other, price) for other in bands]
            a = evaluate(bands, tuple(x for x, _ in endpoints))
            b = evaluate(bands, tuple(x for _, x in endpoints))
            if b.cost < cap:
                lo = mid+1
            elif a.cost > cap:
                hi = mid
            else:
                fraction = (cap-a.cost)/(b.cost-a.cost)
                out = evaluate(bands, tuple(x+(y-x)*fraction for x, y in endpoints))
                if out.cost != cap or price*(out.gain-a.gain) != cap-a.cost:
                    raise ArithmeticError("Inconsistent supporting price")
                return out
    raise ArithmeticError("No supporting segment despite a feasible finite cap")


def assignment(b, a, cut, k):
    if k not in (2, 4):
        raise ValueError("Only two predeclared partitions")
    label = np.full(b.size, -1, dtype=np.int8)
    active = b < cut
    v = np.clip((a[active]-b[active])/(cut-b[active]), 0., 1.)
    label[active] = np.minimum(k-1, np.floor(k*v)).astype(np.int8)
    return label


def partition(y, b, cut, label, k):
    bands = {}
    for i in range(k):
        take = label == i
        if np.any(take):
            weights = cut-b[take]
            z = np.clip((y[take]-b[take])/weights, 0., 1.)
            bands[i] = Market(z, weights, original=(y[take], b[take], cut))
    return bands


def verify(sol, chosen, label, y, b, cut):
    action = np.zeros(4)
    action[chosen] = [float(t) for t in sol.actions]
    step = np.where(label >= 0, action[label], 0.)*np.maximum(cut-b, 0.)
    delta = np.abs(y-(b+step))-np.abs(y-b)
    actual = fsum(delta)
    high = fsum(delta[y >= cut])
    scale = fsum(np.maximum(cut-b, 0.))
    error = max(abs(actual-float(sol.cost)), abs(high+float(sol.gain)))/scale
    if not np.isfinite(error) or error > 1.e-10:
        raise ArithmeticError("Direct loss disagrees with optimized values")
    return error


def cell(stage, task, seconds, y, group, cut, points):
    b, a = points[TREE], points["P274"]
    if (y.ndim != 1 or any(v.shape != y.shape for v in (group, b, a))
            or not np.isfinite(cut) or not all(np.isfinite(v).all() for v in (b, a, y))):
        raise ValueError("Expected paired finite observations and a finite cutoff")
    high = y >= cut
    base, potential = high_budget(y, b, high, b < cut, cut)
    if not base > 0. or not potential > 0.:
        raise ValueError("Expected archived cells with positive high movement")
    gaps = reference_gaps(y, b, high, points)
    prior = {}
    for k in (2, 4):
        label = assignment(b, a, cut, k)
        bands = partition(y, b, cut, label, k)
        top = bands.get(k-1)
        include = (label == k-1) & high
        differences = [] if top is None else [
            violation(top, m) for i, m in bands.items() if i != k-1]
        gap = max(differences, default=None)
        meta = dict(stage=stage, task=task, seconds=seconds, bands=k,
                    occupied=len(bands), active=int((label >= 0).sum()),
                    at_zero=int(((a <= b) & (label >= 0)).sum()),
                    top_records=int((label == k-1).sum()), top_high=int(include.sum()),
                    top_high_blocks=len(np.unique(group[include])),
                    max_reversal=None if gap is None else float(gap),
                    order=("violated" if gap else "holds" if len(bands) == k else "unknown"))
        for ref, refs in (("tree", gaps[:1]), ("joint", gaps)):
            cap = -max(_q(r[0]) for r in refs)
            target = max(_q(r[1]) for r in refs)
            reference = _q(base)-target
            if reference <= 0:
                raise ValueError("Expected positive high reference loss")
            for scope, chosen in (("top", [] if top is None else [k-1]), ("all", list(bands))):
                sol = solve([bands[i] for i in chosen], cap)
                saving = None if sol is None else sol.gain-target
                if scope == "all":
                    for other in (prior.get((ref, "top")), prior.get((ref, "all"))):
                        if other is not None and (sol is None or sol.gain < other.gain):
                            raise ArithmeticError("Finer partition lost a feasible action")
                prior[ref, scope] = sol
                error = None if sol is None else verify(sol, chosen, label, y, b, cut)
                yield dict(**meta, reference=ref, scope=scope, feasible=sol is not None,
                           positive=saving is not None and saving > 0,
                           five=saving is not None and 20*saving >= reference,
                           best_high_pct=None if saving is None else float(100*saving/reference),
                           direct_error=error)


def run():
    source.dv.check_seals()
    rows = []
    for stage, tasks in source.TASKS.items():
        for task in tasks:
            for sec, y, g, cut, points, _ in source.load(stage, task):
                rows.extend(cell(stage, task, sec, y, g, cut, points))
                print(stage, task, sec, "checked", flush=True)
    df = pd.DataFrame(rows)
    key = ["stage", "task", "seconds", "bands", "reference", "scope"]
    if len(df) != 232 or df.duplicated(key).any():
        raise ArithmeticError("Expected 29 cells by two partitions, two references and two scopes")
    DEST.mkdir(exist_ok=True, parents=True)
    df.to_csv(DEST/"order.csv", float_format="%.17g", index=False)
    print(df.groupby(["stage", "bands", "reference", "scope"])[["feasible", "positive", "five"]].sum())


if __name__ == "__main__":
    run()
