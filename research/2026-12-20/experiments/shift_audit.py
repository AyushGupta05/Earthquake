"""P110. Assess the loss envelope of a frozen P108 chain on new earthquakes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.fresh_fit import read
from experiments.movement_audit import restore
from experiments.ordered_movement import GRID
from experiments.priority_shift import envelope
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.scale_audit import forecasts, panels
from experiments.scale_fit import upper


def diagnose(table, a, b, weights, r, v, y):
    """The label-dependent targets are evaluated after the fitted path is fixed."""
    t = table.threshold
    cap = upper(a, b, t)
    end = upper(r, v, t)
    k = len(table.ends)+1
    source, target = table.groups(a, cap, b), table.groups(r, end, v)
    w = np.asarray(weights, float)
    if (w.shape != a.shape or y.shape != r.shape or w.min() < 0. or
            not np.isfinite(w).all() or not np.isfinite(y).all() or w.sum() <= 0.):
        raise ValueError("Invalid outcomes or weights")
    mass = np.bincount(source, weights=w*(cap-a), minlength=k)
    high = y >= t
    h = np.bincount(target, weights=(end-r)*high, minlength=k)
    moved = np.bincount(target, weights=end-r, minlength=k)
    if not mass.sum():
        if k != 1 or not np.array_equal(table.fractions[:, 0], GRID):
            raise ValueError("No calibration movement and no flat fallback")
        mass = np.ones(1)
    if mass.min() <= 0.:
        raise ValueError("Target group missing in design")
    mass /= mass.sum()
    dev = table.fractions-GRID[:, None]
    checks = np.cumsum(dev*mass, axis=1)
    if np.min(checks) < -1.e-9 or np.max(abs(checks[:, -1])) > 1.e-9:
        raise ArithmeticError("Order no longer holds for the design")
    bound = envelope(mass, h, GRID)
    total = envelope(mass, moved, GRID)
    extra = np.sum(h*dev, axis=1)
    if (np.min(extra+bound.worst) < -1.e-8*max(1., np.sum(h)) or
            np.min(np.sum(dev*moved, axis=1)+total.worst) < -1.e-8*max(1., moved.sum())):
        raise ArithmeticError("An observed loss exceeds its bound")
    gain = np.sum((table.predict(r, end, v)-table.predict(r, end, v, kind="flat"))[high])
    if abs(gain-extra[16]) > 1.e-10*max(1., high.sum()):
        raise ArithmeticError("Incorrect high-label accounting")
    # Maximum deficit relative to flat among all ordered target probabilities.
    worst_ordered = -np.minimum(0., np.cumsum(dev*moved, axis=1).min(axis=1))
    if np.max(worst_ordered-total.worst) > 1.e-8*max(1., moved.sum()):
        raise ArithmeticError("Mass-only bound too small")
    facts = dict(records=len(y), high=int(high.sum()), total=moved.sum(), high_mass=h.sum(),
                 missing_groups=int((moved == 0.).sum()), area=bound.area,
                 total_area=total.area, norm_error=np.sqrt(bound.energy))
    return [dict(**facts, alpha=alpha, extra=extra[j], worst=bound.worst[j],
                 norm=bound.norm[j], ordered_deficit=worst_ordered[j], mass_limit=total.worst[j])
            for j, alpha in enumerate(GRID)]


def run(root, original, dest, tag, scale, n):
    if n not in (5, 15):
        raise ValueError("Use the matched five or fifteen member P108 design")
    ctx, refs, r, v = forecasts(root, tag, scale, n)
    y, t = ctx["y"], CUTOFF[tag]
    folder = root/tag/f"movement_{n}_{scale}"
    base = original/"movement"/str(n)/scale
    manifest = pd.read_csv(base/f"{tag}_design.csv")
    facts = dict(catalogue=tag, scale=scale, models=n)
    lines = []
    used = np.zeros(len(y), int)
    for role, old, other, owner in panels(root, original, tag, scale, n, ctx, refs):
        k, te = role.testfold, role.test
        used[te] += 1
        for j, d in enumerate(DURATIONS):
            identity = dict(**facts, seconds=d, fold=k, source=owner)
            fit = folder/f"f{k}_{d}.json"
            key = (manifest.fold == k) & (manifest.seconds == d) & (manifest.method == "P108")
            if manifest[key].sha256.tolist() != [file_id(fit)]:
                raise ValueError("Trained table has changed")
            table = restore(read(fit), identity, t)["P108"]
            rows = diagnose(table, old[:, j], other[:, j], role.weights, r[te, j], v[te, j], y[te])
            lines.extend({**facts, "fold": k, "seconds": d, **row} for row in rows)
    if not np.all(used == 1):
        raise ArithmeticError("Incomplete test coverage")
    totals = pd.DataFrame(lines)
    # Sum over folds before dividing by the held-out high count.
    group = ["catalogue", "scale", "models", "seconds", "alpha"]
    table = totals.drop(columns=["fold", "norm_error"]).groupby(group, as_index=False).sum()
    prev = pd.read_csv(base/f"{tag}_curve.csv")
    for col, name in (("extra", "transfer"), ("high", "high"), ("records", "n")):
        np.testing.assert_allclose(table[table.alpha == .5][col].values,
                                   prev[prev.level == .5][name].values, atol=1.e-8, rtol=1.e-10)
    if (table.high <= 0).any():
        raise ValueError("Cannot form a high-label error")
    for col in ("extra", "worst", "norm", "area", "high_mass"):
        table[col+"_per_high"] = table[col]/table.high
    path = dest/str(n)/scale
    path.mkdir(exist_ok=True, parents=True)
    for key, values in (("folds", totals), ("curve", table)):
        values.to_csv(path/f"{tag}_{key}.csv", index=False, float_format="%.16g")
    print(tag, n, scale, table[table.alpha == .5][
        ["seconds", "extra_per_high", "worst_per_high", "norm_per_high"]].to_string(index=False),
        flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", choices=(*THRESHOLDS, "ceed_local"), nargs="+")
    parser.add_argument("--scale", required=True, choices=("archive", "pilot", "full"))
    parser.add_argument("--models", type=int, required=True, choices=(5, 15))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("results/shift"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.original, args.dest, catalogue, args.scale, args.models)
