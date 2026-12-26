"""P261. Fit the shared-target frontier and compare reporting policies on matched rows."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import transport_fit as tf
from experiments.event_audit import replay
from experiments.event_interval import Curves
from experiments.metrics import jackknife, event_avg
from experiments.paired_shortfall import Tail, worst
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.transport_inputs import NAMES, discrepancy, studies


FITTED = (*tf.TASKS, tf.FIRST)
CONTROLS = ("prior", "quarter", "ordinary", "high")
REFS = ("mix", "pool")
ROOT = Path("results/transport_fit")


def issue(task, scale, beta, threshold, points):
    result = tf.predict(task, points, threshold, scale, beta)
    ids = np.unique([0, len(result)//2, len(result)-1])
    for i in ids:
        one = tf.predict(task, {k:v[[i]] for k, v in points.items()}, threshold, scale, beta)
        discrepancy(result[[i]], one)
    return result


def estimate(cal, test, y, event, weights, threshold, grid):
    """The only label, event and weight arguments are from the calibration role."""
    out, rows = {}, []
    for name, task in tf.TASKS.items():
        scale, points = tf.fit(task, cal, y, event, weights, threshold, grid)
        for j, point in enumerate(points):
            bound = points[0].values[0]*.5 if j else 0.
            error = max(point.values[0]-bound, point.values[1], 0.)
            gap = point.values[j]-point.lower
            if abs(gap) > tf.GAP or error > tf.FEAS:
                raise ArithmeticError("Unverified training objective or constraint")
            rows.append(dict(method=name, stage=j+1, uncertainty=task.mode, grid=grid,
                             calibration=len(y), high_records=int((y >= threshold).sum()),
                             high_events=len(np.unique(event[y >= threshold])),
                             magnitude_scale=scale, all_cap=bound, attained=point.values[j],
                             lower=point.lower, gap=gap, violation=error, cuts=point.cuts,
                             iterations=point.iterations, all_change=point.values[0],
                             high_change=point.values[1], size=task.design.dim,
                             **{f"beta_{i}":v for i, v in enumerate(point.beta)}))
            if j or name == tf.PRIMARY:
                out[name if j else tf.FIRST] = issue(task, scale, point.beta, threshold, test)
    if set(out) != set(FITTED):
        raise ArithmeticError("Incomplete forecast set")
    return out, rows


def restore(row, test, threshold):
    task = tf.TASKS[row["method"]]
    if int(row["size"]) != task.design.dim:
        raise ValueError("Incorrect number of coefficients")
    beta = np.asarray([row[f"beta_{i}"] for i in range(task.design.dim)])
    return issue(task, float(row["magnitude_scale"]), beta, threshold, test)


def forecast(target, batches, previous=None):
    shape = (len(target.y), len(DURATIONS))
    acc = {k:np.full(shape, np.nan) for k in (*NAMES, *FITTED)}
    rows, grid, seen = [], set(), np.zeros(shape, int)
    start = monotonic()
    if previous is not None:
        keys = previous.set_index(["fold", "seconds", "method", "stage"],
                                  verify_integrity=True, drop=False)
    for k, j, ix, te, w, resolution, cal, test in batches:
        meta = dict(catalogue=target.tag, scale=target.scale, fold=k, seconds=DURATIONS[j])
        grid.add(resolution)
        if previous is None:
            out, log = estimate(cal, test, target.y[ix], target.event[ix], w,
                                target.threshold, resolution)
            rows.extend(dict(**meta, **v) for v in log)
        else:
            out = {}
            for name in FITTED:
                method, stage = (tf.PRIMARY, 1) if name == tf.FIRST else (name, 2)
                row = keys.loc[(k, DURATIONS[j], method, stage)]
                if (row["catalogue"] != target.tag or row["scale"] != target.scale
                        or row["grid"] != resolution):
                    raise ValueError("Mismatched calibration fit")
                out[name] = restore(row, test, target.threshold)
        for name, values in {**test, **out}.items():
            acc[name][te, j] = values
        np.add.at(seen[:, j], te, 1)
        if previous is None:
            print(target.tag, target.scale, k, DURATIONS[j], round(monotonic()-start, 2), flush=True)
    if len(grid) != 1 or np.any(seen != 1) or not all(np.isfinite(x).all() for x in acc.values()):
        raise ArithmeticError("Nonuniform calibration grid or incomplete estimates")
    return acc, pd.DataFrame(rows), grid.pop()


def score(target, a, b, tail_a, tail_b, radius):
    y, event, group, t = target.y, target.event, target.group, target.threshold
    if (a.shape != y.shape or b.shape != y.shape or not np.isfinite([a, b]).all()
            or not np.any(y >= t)):
        raise ValueError("Unmatched forecasts or empty evaluation class")
    hi = y >= t
    u, v = abs(a-y), abs(b-y)
    diff = u-v
    da, dh = float(diff.mean()), float(diff[hi].mean())
    main, heavy = jackknife(diff, group), jackknife(diff[hi], group[hi])
    band = worst([tail_a], [tail_b])
    if radius:
        c = Curves(a, b, y, event, t)
        rows = [replay(c, c.worst(radius, k), a, b, radius, k) for k in ("all", "moving")]
        ra, rh = [r["delta"] for r in rows]
        err = max(r["replay_error"] for r in rows)
        if ra < da-1.e-9 or rh < dh-1.e-9:
            raise ArithmeticError("Worst-case gap below nominal")
    else:
        ra, rh, err = da, dh, 0.
    # Include the observed assignment directly to avoid spurious gains at equality.
    ra, rh = max(ra, da), max(rh, dh)
    return dict(records=len(y), high_records=int(hi.sum()), high_events=len(np.unique(event[hi])),
                high_groups=heavy["groups"], mae=float(u.mean()), mae_high=float(u[hi].mean()),
                base=float(v.mean()), base_high=float(v[hi].mean()), delta=da, delta_high=dh,
                passed=(da <= 0. and dh < 0.), worst=ra, worst_high=rh, radius=radius,
                stress=(ra <= 0. and rh < 0.), replay_error=err,
                worst_band=band.value, mass=band.fraction,
                worst_one=float(tail_a.mean(.01)-tail_b.mean(.01)),
                worst_five=float(tail_a.mean(.05)-tail_b.mean(.05)),
                event_delta=event_avg(diff, event), event_high=event_avg(diff[hi], event[hi]),
                family_upper=main["upper_family"], family_high_upper=heavy["upper_family"],
                leave_max=main["leave_max"], leave_high_max=heavy["leave_max"],
                changed=int((abs(a-b) > 1.e-9).sum()), changed_high=int((abs(a[hi]-b[hi]) > 1.e-9).sum()),
                tail_improved=int((diff[hi] < -1.e-9).sum()), tail_harmed=int((diff[hi] > 1.e-9).sum()),
                detected=int((a[hi] >= t).sum()), false_alarm=int((a[~hi] >= t).sum()))


def comparisons(target, estimates, grid):
    rows = []
    # Each method versus both baselines and direct comparisons with P248.
    # Retain a small working set of sorted residuals at each deadline.
    for j, sec in enumerate(DURATIONS):
        def residual(name):
            return Tail.fit(abs(estimates[name][:, j]-target.y), np.ones(len(target.y)))
        references = (*REFS, "prior")
        tails = {ref:residual(ref) for ref in references}
        for name in (*FITTED, *CONTROLS):
            loss = tails[name] if name in tails else residual(name)
            for ref in references:
                if ref == name:
                    continue
                row = score(target, estimates[name][:, j], estimates[ref][:, j],
                            loss, tails[ref], .5/grid if grid else 0.)
                rows.append(dict(catalogue=target.tag, scale=target.scale, seconds=sec,
                                 method=name, reference=ref, threshold=target.threshold, **row))
        print(target.tag, target.scale, sec, "all comparisons checked", flush=True)
    return pd.DataFrame(rows)


def run(root, tag, scale, dest=ROOT):
    folder = dest/scale
    folder.mkdir(exist_ok=True, parents=True)
    target, batches = studies(root, tag, scale)
    forecasts, params, grid = forecast(target, batches)
    plan = folder/f"{tag}_decisions.csv"
    params.to_csv(plan, index=False, float_format="%.17g")
    # Replay from serialized coefficients before looking at any new scores.
    table = pd.read_csv(plan, float_precision="round_trip")
    _, batches = studies(root, tag, scale)
    again, _, check = forecast(target, batches, table)
    if check != grid:
        raise ArithmeticError("Different grid in replay")
    for name in forecasts:
        np.testing.assert_array_equal(again[name], forecasts[name])
    del again, batches, _
    scores = comparisons(target, forecasts, grid)
    scores.to_csv(folder/f"{tag}_scores.csv", index=False, float_format="%.17g")
    use = scores[(scores.method == tf.PRIMARY) & (scores.reference != "prior")]
    print(use[["seconds", "reference", "delta", "delta_high", "worst", "worst_high"]].to_string(index=False))


def issued(root, tag, scale, dest=ROOT):
    target, batches = studies(root, tag, scale)
    table = pd.read_csv(dest/scale/f"{tag}_decisions.csv", float_precision="round_trip")
    data, _, grid = forecast(target, batches, table)
    return target, data, grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for catalogue in args.tags:
            run(args.root, catalogue, args.scale)
