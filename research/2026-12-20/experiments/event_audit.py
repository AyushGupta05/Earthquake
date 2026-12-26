"""P257. Replay worst losses and measure label sensitivity on the issued forecasts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.event_interval import Curves, MODES
from experiments.label_panels import read_panel, TAGS, SCALES


RADII = (0., .005, .01, .02, .05, .1)
TOLERANCE = 1.e-7


def replay(c, outcome, a, b, radius, mode, *, right=False):
    """Evaluate the adversarial labels directly on the original forecast pairs."""
    included = outcome.included
    labels = outcome.labels
    if (not included.any() or np.max(abs(labels-c.centers)) > radius+2.e-12
            or not np.isfinite(labels).all()):
        raise ValueError("Invalid event witness")
    if mode == "all":
        if not included.all():
            raise ValueError("Missing events for overall MAE")
    elif mode == "fixed":
        np.testing.assert_array_equal(included, c.high)
    else:
        np.testing.assert_array_equal(included, labels >= c.threshold)
        forced = c.dist > radius if right else c.dist >= radius
        if np.any(~included & forced) or np.any(included & (c.dist < -radius)):
            raise ValueError("Infeasible threshold decision")
    use = np.flatnonzero(included[c.inv])
    y = labels[c.inv[use]]
    new, old = abs(a[use]-y).mean(), abs(b[use]-y).mean()
    err = abs(outcome.delta-(new-old))
    if not err <= 2.e-10:
        raise ArithmeticError("Witness failed to replay")
    return dict(candidate=new, baseline=old, events=int(included.sum()), records=len(use),
                forced=outcome.forced, possible=outcome.possible, delta=outcome.delta,
                replay_error=err, entered=int(np.sum(included & ~c.high)) if mode == "moving" else 0,
                left=int(np.sum(c.high & ~included)) if mode == "moving" else 0)


def measure(panel, info, a, b, decimal, k, changes, bands):
    c = Curves(a, b, panel.y, panel.event, panel.threshold, decimal=decimal)
    half = .5/k if k else 0.
    cap = min(.25, float(c.dist.max()))
    if cap < TOLERANCE:
        raise ValueError("Need an event strictly above threshold for this radius study")
    meta = dict(**info, precision=k, centers="decimal" if decimal else "stored")
    for mode in MODES:
        previous = -np.inf
        for r in sorted({*RADII, half}):
            v = c.worst(r, mode)
            obs = replay(c, v, a, b, r, mode)
            if r == 0. and not decimal:
                ix = np.ones(len(a), bool) if mode == "all" else panel.y >= panel.threshold
                old = (abs(a[ix]-panel.y[ix])-abs(b[ix]-panel.y[ix])).mean()
                if abs(old-v.delta) > 2.e-10:
                    raise ArithmeticError("Inconsistent original score")
            if v.delta < previous-2.e-10:
                raise ArithmeticError("Uncertainty sets are nested")
            previous = v.delta
            passed = v.delta <= 0. if mode == "all" else v.delta < 0.
            changes.append(dict(**meta, mode=mode, radius=r, half_grid=r == half, **obs,
                                passed=passed))
        band = c.radius(mode, cap, TOLERANCE)
        errors = []
        for key, criterion in (("left", "low"), ("right", "high")):
            right = key == "right" and band["status"] == "immediate"
            r = band[key]
            worst = c.worst(r, mode, right=right)
            if abs(worst.delta-band[criterion]) > 2.e-10:
                raise ArithmeticError("Changed radius endpoint")
            errors.append(replay(c, worst, a, b, r, mode, right=right)["replay_error"])
        if band["status"] == "bracketed" and band["right"]-band["left"] > TOLERANCE:
            raise ArithmeticError("Insufficient precision")
        bands.append(dict(**meta, mode=mode, cap=cap, **band, replay_error=max(errors)))


def audit(panel):
    k = panel.precision
    changes, bands = [], []
    for info, a, b in panel.rows():
        for decimal in ((0, k) if k else (0,)):
            measure(panel, info, a, b, decimal, k, changes, bands)
        print(panel.tag, panel.scale, info["reference"], info["seconds"],
              [round(x["left"], 6) for x in bands[-3:]], flush=True)
    d, h = pd.DataFrame(changes), pd.DataFrame(bands)
    keys = ["centers", "reference", "seconds", "mode"]
    if (d.duplicated(keys+["radius"]).any() or h.duplicated(keys).any()
            or len(h) != (54 if k else 27) or len(d) != len(h)*len(set(RADII) | {(.5/k if k else 0.)})):
        raise ValueError("Incomplete panel")
    return d, h


def run(tag, scale, root, dest):
    panel = read_panel(tag, scale, root)
    folder = dest/scale
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("changes", "radius"), audit(panel), strict=True):
        table.to_csv(folder/(tag+"_"+name+".csv"), index=False, float_format="%.17g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=SCALES, required=True)
    p.add_argument("tags", nargs="+", choices=TAGS)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results/event_interval"))
    args = p.parse_args()
    for name in args.tags:
        run(name, args.scale, args.root, args.dest)
