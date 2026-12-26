"""P264. Fit and score the radial uncertainty rules without revealing test labels at fit."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import radial_fit as rf, transport_audit as ta
from experiments.paired_shortfall import Tail
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.transport_inputs import discrepancy, studies


OLD = "P261_no_offset"
REFS = ("mix", "pool")
SECONDARY = ("quarter", "prior", OLD)
ROOT = Path("results/radial_fit")


def prior_weights(tag, scale):
    path = ta.ROOT/scale/f"{tag}_decisions.csv"
    data = pd.read_csv(path, float_precision="round_trip")
    keep = data[(data.method == OLD) & (data.stage == 2)]
    if len(keep) != 15 or not ((keep.catalogue == tag) & (keep.scale == scale)).all():
        raise ValueError("Mismatched no-offset comparator")
    return keep.set_index(["fold", "seconds"], verify_integrity=True)


def issue(task, test, threshold, beta):
    value = task.design.apply(test, threshold, beta)
    for i in np.unique([0, len(value)//2, len(value)-1]):
        one = task.design.apply({k:x[[i]] for k, x in test.items()}, threshold, beta)
        discrepancy(value[[i]], one)
    return value


def forecast(target, batches, prior, previous=None):
    start = monotonic()
    shape = (len(target.y), len(DURATIONS))
    out = {k:np.full(shape, np.nan) for k in (*rf.TASKS, *REFS, *SECONDARY)}
    logs, grid, seen = [], set(), np.zeros(shape, int)
    if previous is not None:
        old = previous.set_index(["fold", "seconds", "method"], verify_integrity=True)
    for k, j, ix, te, w, resolution, cal, test in batches:
        sec, t = DURATIONS[j], target.threshold
        info = dict(catalogue=target.tag, scale=target.scale, seconds=sec, fold=k, grid=resolution)
        grid.add(resolution)
        for name in (*REFS, "quarter", "prior"):
            out[name][te, j] = test[name]
        prev = prior.loc[k, sec]
        if (prev["method"] != OLD or prev["grid"] != resolution or prev["catalogue"] != target.tag
                or prev["scale"] != target.scale):
            raise ValueError("Unmatched earlier forecast")
        out[OLD][te, j] = ta.restore(prev, test, t)
        for name, task in rf.TASKS.items():
            if previous is None:
                beta, log = rf.fit(task, cal, target.y[ix], target.event[ix], target.group[ix],
                                   w, t, resolution)
                logs.append(dict(**info, method=name, calibration=len(ix),
                                 calibration_high=int((target.y[ix] >= t).sum()), **log,
                                 **{f"beta_{i}":v for i, v in enumerate(beta)}))
            else:
                row = old.loc[k, sec, name]
                if (row["catalogue"] != target.tag or row["scale"] != target.scale
                        or row["grid"] != resolution or row["anchor"] != task.design.anchor
                        or row["size"] != task.design.dim):
                    raise ValueError("Different calibration assignment or weights")
                beta = np.array([row[f"beta_{i}"] for i in range(task.design.dim)])
            out[name][te, j] = issue(task, test, t, beta)
        np.add.at(seen[:, j], te, 1)
        if previous is None:
            print(target.tag, target.scale, k, sec, round(monotonic()-start, 2), flush=True)
    if len(grid) != 1 or np.any(seen != 1) or any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Incomplete assignment or inconsistent rounding grid")
    return out, pd.DataFrame(logs), grid.pop()


def compare(target, points, grid):
    log = []
    for j, sec in enumerate(DURATIONS):
        def residual(name):
            return Tail.fit(abs(points[name][:, j]-target.y), np.ones(len(target.y)))
        saved = {name:residual(name) for name in (*REFS, *SECONDARY)}
        for name in (*rf.TASKS, *SECONDARY):
            refs = REFS if name in SECONDARY else (*REFS, "quarter", "prior")
            if name == rf.PRIMARY:
                refs = (*refs, OLD)
            tail = saved[name] if name in saved else residual(name)
            for ref in refs:
                row = ta.score(target, points[name][:, j], points[ref][:, j], tail, saved[ref],
                               .5/grid if grid else 0.)
                log.append(dict(catalogue=target.tag, scale=target.scale, seconds=sec,
                                threshold=target.threshold, method=name, reference=ref, **row))
        print(target.tag, target.scale, sec, "scored", flush=True)
    return pd.DataFrame(log)


def check_prior(scores, tag, scale):
    old = pd.read_csv(ta.ROOT/scale/f"{tag}_scores.csv", float_precision="round_trip")
    def controls(frame):
        subset = frame[frame.method.isin(SECONDARY) & frame.reference.isin(REFS)]
        return subset.set_index(["seconds", "method", "reference"], verify_integrity=True).sort_index()
    a, b = controls(old), controls(scores)
    if not a.index.equals(b.index) or len(a) != len(DURATIONS)*len(SECONDARY)*len(REFS):
        raise ArithmeticError("Missing control scores")
    for field in ("delta", "delta_high", "worst", "worst_high", "worst_band"):
        discrepancy(a[field], b[field])


def run(root, tag, scale, dest=ROOT, *, fit_only=False, resume=False):
    folder = dest/scale
    folder.mkdir(parents=True, exist_ok=True)
    decisions = folder/f"{tag}_decisions.csv"
    prior = prior_weights(tag, scale)
    target, batches = studies(root, tag, scale)
    if not resume:
        out, rows, grid = forecast(target, batches, prior)
        if len(rows) != 15*len(rf.TASKS):
            raise ArithmeticError("Incomplete calibration")
        rows.to_csv(decisions, index=False, float_format="%.17g")
        moved, batches = studies(root, tag, scale)
        np.testing.assert_array_equal(moved.y, target.y)
        del moved
    table = pd.read_csv(decisions, float_precision="round_trip")
    verified, _, verified_grid = forecast(target, batches, prior, table)
    if not resume:
        for name, v in verified.items():
            np.testing.assert_array_equal(out[name], v)
        if grid != verified_grid:
            raise ArithmeticError("Calibration resolution changed")
        del out
    print(tag, scale, "issued", flush=True)
    if fit_only:
        return
    results = compare(target, verified, verified_grid)
    check_prior(results, tag, scale)
    results.to_csv(folder/f"{tag}_scores.csv", index=False, float_format="%.17g")
    data = results[(results.method == rf.PRIMARY) & results.reference.isin(REFS)]
    print(data[["seconds", "reference", "delta", "delta_high", "worst", "worst_high"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fit-only", action="store_true")
    group.add_argument("--resume", action="store_true", help="Use previously verified coefficients")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for catalogue in args.tags:
            run(args.root, catalogue, args.scale, fit_only=args.fit_only, resume=args.resume)
