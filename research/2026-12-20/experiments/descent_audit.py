"""P262. Directional upper bounds for calibration and pooled hindsight assignments."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.replay import DURATIONS, THRESHOLDS
from experiments.transport_audit import ROOT as FIT
from experiments.transport_descent import Block, Directions, Program, MARGIN, critical
from experiments.transport_fit import Design
from experiments.transport_inputs import BETA, studies, discrepancy


ROOT = Path("results/transport_descent")
MODES = {"nominal":"P261_nominal", "shared":"P261", "separate":"P261_separate"}


def solve(blocks, resolution, prev=None):
    rows, opt = [], []
    for mode, method in MODES.items():
        radius = .5/resolution if resolution and mode != "nominal" else 0.
        oracle = Directions(blocks, radius, separate=mode == "separate")
        ans = Program(oracle).solve()
        stats = dict(mode=mode, radius=radius, status=ans.status(), all_slope=ans.all_slope,
                     gain=ans.gain, upper=ans.upper, gap=ans.upper-ans.gain,
                     cuts=ans.cuts, active=ans.active, active_high=ans.active_high,
                     multiplier=ans.multiplier, dimension=len(ans.direction))
        if prev is not None:
            point = prev.loc[method]
            observed = point[["all_change", "high_change"]].to_numpy(float)
            derivative = oracle.evaluate(point[BETA].to_numpy(float)).values
            if np.max(derivative-observed) > 1.e-9:
                raise ArithmeticError("The supporting plane exceeds the finite excess")
            stats.update(issued_all=observed[0], issued_gain=-observed[1],
                         issued_slope=derivative[0], issued_gain_slope=-derivative[1])
            if observed[0] <= 0. and -observed[1] > ans.upper+1.e-8:
                raise ArithmeticError("A feasible forecast exceeded the directional upper bound")
        rows.append(stats)
        opt.append(ans)
    if any(b.gain > a.upper+1.e-8 for a, b in zip(opt[:-1], opt[1:], strict=True)):
        raise ArithmeticError("Larger uncertainty improved the optimum")
    if any(v.all_slope > 1.e-12 or v.upper-v.gain > MARGIN+1.e-8 for v in opt):
        raise ArithmeticError("Inconsistent objective or feasibility")
    return rows


def audit(root, tag, scale):
    start = monotonic()
    target, batches = studies(root, tag, scale)
    t = target.threshold
    df = pd.read_csv(FIT/scale/f"{tag}_decisions.csv", float_precision="round_trip")
    log = df[(df.stage == 2) & df.method.isin(MODES.values())]
    if len(log) != 45 or not ((log.catalogue == tag) & (log.scale == scale)).all():
        raise ValueError("Mismatched finite forecasts")
    view = log.set_index(["fold", "seconds", "method"], verify_integrity=True).sort_index()
    held = [[] for _ in DURATIONS]
    rows, limits, grid = [], [], set()
    for k, j, ix, te, w, resolution, cal, test in batches:
        grid.add(resolution)
        sec = DURATIONS[j]
        meta = dict(catalogue=tag, scale=scale, fold=k, seconds=sec)
        loss = max(.0001, float(np.average(abs(cal["pool"]-target.y[ix]), weights=w)))
        prev = view.loc[(k, sec)]
        for field, value in (("magnitude_scale", loss), ("grid", resolution), ("calibration", len(ix))):
            discrepancy(prev[field].to_numpy(float), np.full(len(prev), value))
        def block(p, i, weights):
            features = Design().columns(p, t, loss)
            return Block(p["pool"], features, target.y[i], target.event[i], weights, t)
        calibration = block(cal, ix, w)
        results = solve([calibration], resolution, prev)
        rows.extend(dict(**meta, rows=len(ix), **r) for r in results)
        if tag == "instance" and scale == "archive":
            limits.append(dict(**meta, **critical(calibration)))
        held[j].append(block(test, te, np.ones(len(te))))
        print(tag, scale, k, sec, [r["status"] for r in results], round(monotonic()-start, 1),
              flush=True)
    if len(grid) != 1 or len(rows) != 45:
        raise ValueError("Inconsistent calibration grids or missing folds")
    dest = ROOT/scale
    dest.mkdir(parents=True, exist_ok=True)
    def save(values, key):
        pd.DataFrame(values).to_csv(dest/f"{tag}_{key}.csv", index=False, float_format="%.17g")
    save(rows, "calibration")
    if limits:
        save(limits, "critical")
    # These optimizations see all test outcomes. Do not save any coefficients.
    resolution, hindsight = grid.pop(), []
    for sec, blocks in zip(DURATIONS, held, strict=True):
        if len(blocks) != 5 or sum(len(b.y) for b in blocks) != len(target.y):
            raise ValueError("Incomplete hindsight comparison")
        results = solve(blocks, resolution)
        hindsight.extend(dict(catalogue=tag, scale=scale, seconds=sec, rows=len(target.y), **r)
                         for r in results)
        print(tag, scale, "hindsight", sec, [r["status"] for r in results],
              round(monotonic()-start, 1), flush=True)
        blocks.clear()
    save(hindsight, "hindsight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.tags:
            audit(args.root, name, args.scale)
