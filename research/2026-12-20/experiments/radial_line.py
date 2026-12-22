"""P265. Evaluate scalar adjustments on the original paired records."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import radial_audit as ra, step_policy as sp
from experiments.paired_shortfall import Tail
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.transport_audit import score
from experiments.transport_inputs import discrepancy, studies


ROOT = Path("results/radial_line")
REFS = ("mix", "pool")


def direct(tag, scale):
    data = pd.read_csv(ra.ROOT/scale/f"{tag}_decisions.csv", float_precision="round_trip")
    df = data[data.method == sp.DIRECT]
    if len(df) != 15 or not ((df.catalogue == tag) & (df.scale == scale)).all():
        raise ValueError("Incomplete original line fits")
    return df.set_index(["fold", "seconds"], verify_integrity=True)


def reconstruct(row, test, grid, t):
    if row["grid"] != grid or row["size"] != 1:
        raise ValueError("Different fitted rule or rounding")
    return ra.issue(sp.rf.TASKS[sp.DIRECT], test, t, np.array([row["beta_0"]]))


def forecast(target, batches, controls, previous=None):
    shape = (len(target.y), len(DURATIONS))
    acc = {k:np.full(shape, np.nan) for k in (*REFS, *sp.RULES)}
    logs, grid, seen = [], set(), np.zeros(shape, int)
    start = monotonic()
    if previous is not None:
        table = previous.set_index(["fold", "seconds", "method"], verify_integrity=True)
    for k, j, ix, te, w, step, cal, test in batches:
        sec, t = DURATIONS[j], target.threshold
        prev = controls.loc[k, sec]
        if prev["catalogue"] != target.tag or prev["scale"] != target.scale:
            raise ValueError("Different P264 source")
        expected = reconstruct(prev, test, step, t)
        grid.add(step)
        for ref in REFS:
            acc[ref][te, j] = test[ref]
        for name, setting in sp.RULES.items():
            if previous is None:
                alpha, log = sp.estimate(setting, cal, target.y[ix], target.event[ix],
                                        target.group[ix], w, t, step)
                logs.append(dict(catalogue=target.tag, scale=target.scale, fold=k, seconds=sec,
                                 method=name, grid=step, direct_alpha=prev["beta_0"], **log))
            else:
                row = table.loc[k, sec, name]
                if (row["catalogue"] != target.tag or row["scale"] != target.scale
                        or row["grid"] != step or row["anchor"] != setting.start):
                    raise ValueError("Mismatched scalar decision")
                alpha = row["alpha"]
            a = sp.issue(setting, test, step, alpha)
            if name == sp.DIRECT:
                if alpha != prev["beta_0"]:
                    raise ArithmeticError("Changed one-step fit")
                np.testing.assert_array_equal(a, expected)
            acc[name][te, j] = a
        np.add.at(seen[:, j], te, 1)
        if previous is None:
            print(target.tag, target.scale, k, sec, round(monotonic()-start, 1), flush=True)
    if len(grid) != 1 or np.any(seen != 1) or any(not np.isfinite(v).all() for v in acc.values()):
        raise ValueError("Inconsistent precision or incomplete evaluation rows")
    return acc, pd.DataFrame(logs), grid.pop()


def compare(target, acc, grid):
    rows = []
    y, t = target.y, target.threshold
    for j, sec in enumerate(DURATIONS):
        def tail(name):
            return Tail.fit(abs(acc[name][:, j]-y), np.ones(len(y)))
        stored = {ref:tail(ref) for ref in (*REFS, sp.DIRECT)}
        for name in sp.RULES:
            loss = stored[name] if name == sp.DIRECT else tail(name)
            for ref, other in stored.items():
                if name == ref:
                    continue
                a, b = acc[name][:, j], acc[ref][:, j]
                value = score(target, a, b, loss, other, .5/grid if grid else 0.)
                rows.append(dict(catalogue=target.tag, scale=target.scale, seconds=sec,
                                 method=name, reference=ref, threshold=t, **value,
                                 low_change=(abs(a-y)-abs(b-y))[y < t].mean(),
                                 mean_move=abs(a-b).mean(), max_move=abs(a-b).max()))
        print(target.tag, target.scale, sec, "checked", flush=True)
    return pd.DataFrame(rows)


def verify(df, tag, scale):
    prev = pd.read_csv(ra.ROOT/scale/f"{tag}_scores.csv", float_precision="round_trip")
    def subset(frame):
        mask = (frame.method == sp.DIRECT) & frame.reference.isin(REFS)
        return frame[mask].set_index(["seconds", "reference"], verify_integrity=True).sort_index()
    x, y = subset(df), subset(prev)
    if len(x) != 6 or not x.index.equals(y.index):
        raise ValueError("Missing earlier comparisons")
    for field in ("delta", "delta_high", "worst", "worst_high", "worst_band"):
        discrepancy(x[field], y[field])


def run(root, tag, scale, dest=ROOT, mode="all"):
    folder = dest/scale
    folder.mkdir(exist_ok=True, parents=True)
    path = folder/f"{tag}_decisions.csv"
    prev = direct(tag, scale)
    target, batches = studies(root, tag, scale)
    if mode != "score":
        out, decisions, grid = forecast(target, batches, prev)
        if len(decisions) != 15*len(sp.RULES):
            raise ArithmeticError("Missing decisions")
        decisions.to_csv(path, index=False, float_format="%.17g")
        _, batches = studies(root, tag, scale)
    table = pd.read_csv(path, float_precision="round_trip")
    estimates, _, res = forecast(target, batches, prev, table)
    if mode != "score":
        if res != grid:
            raise ArithmeticError("Precision changed")
        for key in estimates:
            np.testing.assert_array_equal(estimates[key], out[key])
        del out
    print(tag, scale, "reproduced", flush=True)
    if mode == "fit":
        return
    df = compare(target, estimates, res)
    verify(df, tag, scale)
    df.to_csv(folder/f"{tag}_scores.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    parser.add_argument("--mode", choices=("all", "fit", "score"), default="all")
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for catalogue in args.tags:
            run(args.root, catalogue, args.scale, mode=args.mode)
