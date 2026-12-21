"""P103. Select an allowance and compare the same forecasts under changes of scale."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.continuum_check import diagnose
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fresh_fit import read, write
from experiments.miss_policy import GRID, MODES, constant, fit, restore
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.scale_audit import forecasts, panels
from experiments.scale_fit import upper


MAIN = (*MODES, "constant")


def member(eta):
    return "level_"+str(int(round(10000*eta)))


def evaluate(first, second, y, w, size, t, r, v, folder, ident):
    picked, levels, training, design, preds = {}, {}, [], [], {}
    u = upper(r, v, t)
    for key in MODES:
        path, facts, rows = fit(first, second, y, w, size, t, key)
        training.extend({**ident, **entry} for entry in rows)
        levels[key] = facts["eta"]
        picked[key] = path[facts["eta"]].export()
        design.append({**ident, **facts})
        if key == "P103":
            previous = r
            for eta in GRID:
                x = path[eta].predict(r, u)
                if (x < previous-1.e-9).any():
                    raise ArithmeticError("Held-out results violate nesting")
                preds[member(eta)] = x
                previous = x
    scalar = constant(first, second, y, w, size, t)
    file = folder/("f"+str(ident["fold"])+"_"+str(ident["seconds"])+".json")
    write(file, dict(id=ident, levels=levels, selections=picked, constant=scalar))
    digest = file_id(file)
    rules, frac = restore(read(file), ident)
    for row in design:
        row.update(constant=frac, sha256=digest)
    for key, op in rules.items():
        end = upper(r, v, t, MODES[key][0])
        x = op.predict(r, end)
        ids = np.linspace(0, len(r)-1, min(7, len(r)), dtype=int)
        singles = [op.predict(r[i:i+1], end[i:i+1])[0] for i in ids]
        np.testing.assert_array_equal(x[ids], singles)
        preds[key] = x
    np.testing.assert_array_equal(preds["P103"], preds[member(levels["P103"])])
    preds.update(constant=np.clip(r+frac*(u-r), r, u), half=r+.5*(u-r), full=u)
    return preds, design, training


def run(root, original, dest, tag, scale, n):
    if n not in (5, 15):
        raise ValueError("Choose a matching mixture reference")
    ctx, refs, r, v = forecasts(root, tag, scale, n)
    t, y, size = CUTOFF[tag], ctx["y"], ctx["n"]
    directory = root/tag
    folder = directory/f"allowance_{n}_{scale}"
    folder.mkdir(exist_ok=True)
    facts = dict(catalogue=tag, scale=scale, models=n)
    for stem, key in (("scales", "P95"), ("scale_coverage", "P98"), ("continuum", "P101")):
        with np.load(directory/f"{stem}_{n}_{scale}"/"predictions.npz") as z:
            refs[key] = z[key]
    out, designs, path_rows = {}, [], []
    used = np.zeros(r.shape, int)
    for role, old, other, owner in panels(root, original, tag, scale, n, ctx, refs):
        ix, te = role.panel, role.test
        for j, seconds in enumerate(DURATIONS):
            ident = dict(**facts, fold=role.testfold, seconds=seconds, source=owner)
            points, rows, logs = evaluate(old[:, j], other[:, j], y[ix], role.weights, size[ix], t,
                                          r[te, j], v[te, j], folder, ident)
            gap = float(np.max(abs(points[member(0.)]-refs["P101"][te, j])))
            if not np.isfinite(gap) or gap > 1.e-8:
                raise ArithmeticError("Independent zero-allowance check failed, gap "+str(gap))
            for key, x in points.items():
                if key not in out:
                    out[key] = np.full_like(r, np.nan, dtype=float)
                out[key][te, j] = x
            designs.extend(dict(**row, zero_gap=gap) for row in rows)
            path_rows.extend(logs)
            used[te, j] += 1
        print(tag, scale, n, role.testfold, "checked", flush=True)
    if (used != 1).any():
        raise ArithmeticError("Incorrect number of applications")
    for key, values in out.items():
        if (not np.isfinite(values).all() or (values < r).any()
                or (values > np.maximum(r, t)).any()):
            raise ArithmeticError("Upper-label protection failed")
        if key == "locked" and any(((values >= z) != (r >= z)).any() for z in (3.95, 4., t-.05, t)):
            raise ArithmeticError("A locked comparison changed")
    costs = []
    for j, d in enumerate(DURATIONS):
        for name in MAIN:
            c = diagnose(r[:, j], out[name][:, j], y, np.ones(len(y)), size)
            costs.append(dict(**facts, method=name, seconds=d, **c))
    save(folder, "predictions", P103=out["P103"], locked=out["locked"])
    path = dest/str(n)/scale
    # Keep the principal larger-budget and equal-pool comparators alongside
    # the two- and three-endpoint references. Do not re-label other budgets.
    report(tag, scale, ctx, refs, out, dict.fromkeys(out, n), path, MAIN)
    for name, rows in (("design", designs), ("path", path_rows), ("costs", costs)):
        pd.DataFrame(rows).to_csv(path/f"{tag}_{name}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", choices=(5, 15), type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("results/allowance"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.original, args.dest, catalogue, args.scale, args.models)
