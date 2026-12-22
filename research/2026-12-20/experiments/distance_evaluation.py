"""P274. Compare the twelve training losses with identical MAE decision policies."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import distance_fit as fit, distance_score as ds
from experiments import mean_benchmark as mb, mean_evaluation as ev, mean_stack as ms
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.tree_comparison import compare


MAIN = "P274"
REFS = (*mb.REFERENCES, "P268", "up16")


def name(mode):
    return MAIN if mode == ds.PRIMARY else MAIN+"_"+mode


def fixed(mode):
    return {name(mode)+"_fixed"+str(int(ds.RATIO[j])):j for j in ev.FIXED}


def methods(mode):
    return (name(mode), name(mode)+"_only", *fixed(mode))


def select(mode, cal, pred, y, t, w):
    reports = ev.mapping(pred)
    plans, rows = {}, []
    for keys, label in zip((ev.POINTS, ms.REPORTS), methods(mode)[:2], strict=True):
        candidates = {**{k:cal[k] for k in keys}, **reports}
        part, log = ms.select(candidates, y, t, w, {label:.5})
        plan = part[label]
        share = (1.-plan.beta)*(plan.first in reports)+plan.beta*(plan.second in reports)
        plans[label] = plan
        rows.append(dict(mode=mode, price_share=share, **log[0]))
    return plans, rows


def issued(mode, plans, held, pred):
    opts = {**{k:held[k] for k in ev.POINTS}, **ev.mapping(pred)}
    out = {label:plan.issue(opts) for label, plan in plans.items()}
    out.update({label:pred[:, j] for label, j in fixed(mode).items()})
    if tuple(out) != methods(mode):
        raise ArithmeticError("Different policy menu")
    return out


def blocks(root, tag):
    target, data = mb.panels(root, tag)
    grid = ds.Grid(target.threshold)
    pins = pd.read_csv(fit.DEST/f"{tag}_forecasts.csv").set_index(
        ["fold", "seconds", "mode"], verify_integrity=True)
    def iterate():
        for k, j, ix, te, w, _, train, held, c, h in data:
            for mode, cal, pred in fit.read(root, tag, grid, k, j, ix, te, w, train, held, pins):
                yield k, j, mode, ix, te, w, c, h, cal, pred
    return target, iterate()


def calibrate(root, tag):
    target, data = blocks(root, tag)
    rows = []
    for k, j, mode, ix, _, w, c, _, cal, _ in data:
        _, logs = select(mode, c, cal, target.y[ix], target.threshold, w)
        rows.extend(dict(catalogue=tag, fold=k, seconds=DURATIONS[j], **v) for v in logs)
    if len(rows) != 30*len(ds.MODES):
        raise ArithmeticError("Missing calibration choices")
    pd.DataFrame(rows).to_csv(fit.DEST/f"{tag}_decisions.csv", index=False, float_format="%.17g")


def replay(log, k, j, mode, tag):
    ans = {}
    for label in methods(mode)[:2]:
        row = log.loc[k, DURATIONS[j], label]
        if row["catalogue"] != tag or row["mode"] != mode:
            raise ValueError("Wrong decision source")
        ans[label] = ms.Mix(row["first"], row["second"], row["beta"])
    return ans


def score(root, tag):
    target, data = blocks(root, tag)
    table = pd.read_csv(fit.DEST/f"{tag}_decisions.csv", float_precision="round_trip").set_index(
        ["fold", "seconds", "method"], verify_integrity=True)
    candidates = [k for mode in ds.MODES for k in methods(mode)]
    out = {v:np.full((len(target.y), 3), np.nan) for v in (*candidates, "P268", "up16")}
    seen = np.zeros_like(out["P268"], dtype=int)
    for k, j, mode, ix, te, w, c, h, cal, pred in data:
        plans = replay(table, k, j, mode, tag)
        if plans != select(mode, c, cal, target.y[ix], target.threshold, w)[0]:
            raise ArithmeticError("Different distance choices on replay")
        for label, x in issued(mode, plans, h, pred).items():
            out[label][te, j] = x
        if mode == ds.PRIMARY:
            out["P268"][te, j] = h["P268"]
            out["up16"][te, j] = h["up16"]
            np.add.at(seen[:, j], te, 1)
            print(tag, k, DURATIONS[j], "issued", flush=True)
    if np.any(seen != 1):
        raise ArithmeticError("Repeated or missing assignments")
    pairs = mb.evaluate(root, tag, out, candidates, REFS)
    contrasts = []
    for i, primary in enumerate(methods(ds.PRIMARY)):
        refs = [methods(mode)[i] for mode in ds.MODES if mode != ds.PRIMARY]
        contrasts.append(compare(target, out, [primary], refs))
    for key, df in (("paired", pairs), ("contrasts", pd.concat(contrasts, ignore_index=True))):
        df.to_csv(fit.DEST/f"{tag}_{key}.csv", index=False, float_format="%.17g")
    print(tag, pairs.groupby("method").paired.sum().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name_tag in args.tags:
            calibrate(args.root, name_tag)
            score(args.root, name_tag)
