"""Apply the frozen hindsight and inverse-price tests to the reused pilot."""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
from math import fsum
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from experiments import decision_diagnostics as source
from experiments.correction_frontier import loss, paths, solve
from experiments.direction_segments import BASELINES, DEST, TREE


OUT = Path("results/correction")
EFFECT = Q(19, 20)
FAMILIES = ("common", "split")


def sums(y, pred, high):
    return loss(y, pred), loss(y[high], pred[high])


def issued(b, a, plus, minus):
    """Floating point rendering, kept separate from the exact optimum."""
    return b + np.where(a >= b, float(plus), float(minus)) * (a - b)


def witness(row, name, sol):
    """Keep exact numbers as fraction strings, never rounded CSV comparisons."""
    row[name + "_feasible"] = sol is not None
    for field in ("plus", "minus", "overall", "high", "multiplier"):
        if sol is None:
            value = ""
        elif field in ("plus", "minus"):
            value = sol.actions[0 if field == "plus" else -1]
        else:
            value = getattr(sol, field)
        row[name + "_" + field] = str(value)


def record(task, sec, family, curves, y, b, a, high, header, ref):
    n, h = len(y), int(high.sum())
    overall, tail = (min(col) for col in zip(*ref.values(), strict=True))
    if n <= h or h == 0 or overall <= 0 or tail <= 0:
        raise ValueError("Both strata and positive reference losses are required")
    best = solve(curves, overall)
    priced = solve(curves, EFFECT * tail, reverse=True)
    unconstrained = sum(c.value(c.knots[c.minima(1)[0]])[1] for c in curves)
    cheapest = sum(c.value(c.knots[c.minima(0)[0]])[0] for c in curves)
    if ((best is None) != (cheapest > overall)
            or (priced is None) != (unconstrained > EFFECT * tail)):
        raise ArithmeticError("Mismatch at a feasibility boundary")
    original = best is not None and best.high < tail
    material = original and best.high <= EFFECT * tail
    if material != (priced is not None and priced.overall <= overall):
        raise ArithmeticError("Primal and inverse problems disagree")
    row = dict(task=task, seconds=sec, family=family, **header,
               cap=float(overall / n), tail_ref=float(tail / h),
               goal=float(EFFECT * tail / h), least_overall=float(cheapest / n),
               least_tail=float(unconstrained / h), original=original, material=material,
               target_reachable=priced is not None,
               required_mae=float(priced.overall / n) if priced else None,
               extra_mae=float(max(priced.overall - overall, 0) / n) if priced else None,
               extra_pct=float(100 * max(priced.overall - overall, 0) / overall) if priced else None)
    cert = {k: row[k] for k in ("task", "seconds", "family")}
    cert.update(cap=str(overall), tail_ref=str(tail))
    witness(cert, "best", best)
    witness(cert, "price", priced)
    for mode, sol in [("best", best), ("price", priced)]:
        if sol is None:
            continue
        plus, minus = sol.actions[0], sol.actions[-1]
        p = issued(b, a, plus, minus)
        delta = np.abs(y - p)
        observed = np.array([fsum(delta), fsum(delta[high])])
        np.testing.assert_allclose(observed, [float(sol.overall), float(sol.high)],
                                   atol=2.e-10, rtol=3.e-13)
        if mode == "best":
            rounded = sums(y, p, high)
            row.update(plus=float(plus), minus=float(minus), mae=float(sol.overall / n),
                       mae_high=float(sol.high / h), delta_cap=float((sol.overall - overall) / n),
                       delta_high=float((sol.high - tail) / h),
                       gain_pct=float(100 * (tail - sol.high) / tail),
                       binary64_cap_change=float((rounded[0] - overall) / n),
                       binary64_original=rounded[0] <= overall and rounded[1] < tail,
                       binary64_material=rounded[0] <= overall and rounded[1] <= EFFECT * tail)
            for k, (v, w) in ref.items():
                row[k + "_delta"] = float((sol.overall - v) / n)
                row[k + "_delta_high"] = float((sol.high - w) / h)
    return row, cert


def case(task, sec, y, group, cutoff, points):
    b, a = points[TREE], points["P274"]
    high = y >= cutoff
    n, h = len(y), int(high.sum())
    if not 0 < h < n:
        raise ValueError("Insufficient support")
    ref = {key: sums(y, points[key], high) for key in BASELINES}
    header = dict(n=n, high=h, threshold=cutoff, groups=len(np.unique(group)),
                  high_groups=len(np.unique(group[high])))
    for name, (v, w) in ref.items():
        header[name + "_mae"] = float(v / n)
        header[name + "_high"] = float(w / h)
    for name, p in [("B", a), ("step", b + .05 * (a - b))]:
        v, w = sums(y, p, high)
        header[name + "_mae"] = float(v / n)
        header[name + "_high"] = float(w / h)
        header[name + "_tree"] = v <= ref[TREE][0] and w < ref[TREE][1]
        header[name + "_joint"] = all(v <= x and w < z for x, z in ref.values())
    common, split = paths(y, b, a, high)
    if common.value(0) != ref[TREE] or common.value(1) != sums(y, a, high):
        raise ArithmeticError("Common path endpoints changed")
    rows = [record(task, sec, family, cc, y, b, a, high, header, ref)
            for family, cc in zip(FAMILIES, [(common,), split], strict=True)]
    u, v = [cert for _, cert in rows]
    for name, field in [("best", "high"), ("price", "overall")]:
        if u[name + "_feasible"] and (not v[name + "_feasible"]
                                      or Q(v[name + "_" + field]) > Q(u[name + "_" + field])):
            raise ArithmeticError("Split family lost a nested common solution")
    return rows


def reconcile(df):
    """Reproduce the old common path before interpreting the expanded family."""
    baseline = pd.read_csv(DEST / "segments.csv", float_precision="round_trip")
    keys = ["task", "seconds"]
    old = baseline.query("stage == 'earthquake' and method == 'P274'").set_index(
        keys, verify_integrity=True).sort_index()
    common = df[df.family == "common"].set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(common.index, old.index)
    np.testing.assert_array_equal(common.original, old.joint_positive)
    np.testing.assert_array_equal(common.material, old.joint_five_pct)
    np.testing.assert_allclose(common.gain_pct, old.joint_improvement_pct, atol=3.e-9, rtol=1.e-10)
    expected = {(tag, t) for tag in source.dv.EARTH for t in (1, 3, 5)}
    if (set(common.index) != expected or len(df) != 30
            or (common.original.sum(), common.material.sum(), common.B_tree.sum(),
                common.B_joint.sum(), common.step_tree.sum(), common.step_joint.sum())
            != (15, 8, 4, 4, 15, 12)):
        raise ArithmeticError("Prior controls or task set did not reconcile")
    split = df[df.family == "split"].set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(common.index, split.index)
    return bool(split.original.all() and split.material.sum() >= 10)


def run(dest):
    source.dv.check_seals()
    rows, proof = [], []
    for task in source.dv.EARTH:
        for sec, y, group, cutoff, points, _ in source.load("earthquake", task):
            started = monotonic()
            for row, cert in case(task, sec, y, group, cutoff, points):
                rows.append(row)
                proof.append(cert)
            print(task, sec, "computed", round(monotonic() - started, 2), "seconds", flush=True)
    df = pd.DataFrame(rows)
    gate = reconcile(df)
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / "ceiling.csv", mode="x", index=False, float_format="%.17g")
    pd.DataFrame(proof).to_csv(dest / "certificates.csv", mode="x", index=False)
    print(df.groupby("family")[["original", "material", "target_reachable"]].sum())
    print("Ceiling gate:", gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=OUT)
    run(parser.parse_args().dest)
