"""P98. Fit scale and event-weight constraints jointly at two model budgets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.exposure_policy import support
from experiments.fresh_fit import read, write
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.scale_audit import forecasts, panels
from experiments.scale_coverage import train
from experiments.scale_fit import CONFIG, fixed, forecast, restore, upper
from experiments.scale_joint import cells, check


MODES = {"P98": ("P95", "all"), "P95": ("P95", "row"), "ends": ("P95", "endpoints"),
         **{key: (key, "all") for key in ("locked", "fine", "no_charge", "charge10", "charge20")}}
MAIN = ("P98", "locked", "ends", "P95")


def fit_cell(r, v, y, w, size, t, name):
    key, protection = MODES[name]
    cfg = CONFIG[key]
    knots, eps = cfg.knots(t), cfg.contamination
    u = upper(r, v, t, cfg.locked)
    op, logs = train(r, u, y, w, size, knots, 1., cfg.sensitivity, eps, protection)
    x = op.predict(r, u)
    unique, mass, charges = cells(r, x, y, w, size, knots, eps)
    risk, _ = support(unique, charges, protection)
    if np.any(risk > 3.e-11*mass.sum()):
        raise ArithmeticError("Direct check of a calibration cell failed")
    measured = np.array([row["sample"] for row in logs])
    gap = float(np.max(abs(charges.sum(1)-measured)))/mass.sum()
    if gap > 1.e-11:
        raise ArithmeticError("Inconsistent per-interval loss computation")
    queries = [row["queries"] for row in logs]
    facts = dict(charged=float(risk.max())/mass.sum(), discrepancy=gap, eps=eps,
                 moved=int((x > r).sum()), distance=float(np.sum(w*(x-r))/mass.sum()),
                 total=sum(queries), maximum=max(queries), active=sum(q > 0 for q in queries),
                 sizes_max=max(row["sizes"] for row in logs))
    return op, facts, logs


def restore_fit(path, label, t):
    data = read(path)
    if (data["identity"] != label or data["threshold"] != t
            or set(data["profiles"]) != set(MODES)):
        raise ValueError("Wrong event-scale configuration")
    ops = {name: restore(data["profiles"][name], key, t)
           for name, (key, _) in MODES.items()}
    if (np.any(ops["P98"].offsets > ops["ends"].offsets+1.e-9)
            or np.any(ops["ends"].offsets > ops["P95"].offsets+1.e-9)):
        raise ArithmeticError("The nesting of the three feasible families is broken")
    return ops


def run(root, original, dest, tag, scale, n):
    if n not in (5, 15):
        raise ValueError("Coverage tests require the original mixture as incumbent")
    ctx, refs, r, v = forecasts(root, tag, scale, n)
    t, y, size = CUTOFF[tag], ctx["y"], ctx["n"]
    folder = root/tag/f"scale_coverage_{n}_{scale}"
    folder.mkdir(exist_ok=True)
    out = {key: np.full_like(r, np.nan, dtype=float) for key in (*MODES, "half", "full")}
    seen = np.zeros(r.shape, int)
    design, train_rows = [], []
    facts = dict(catalogue=tag, scale=scale, models=n)
    for role, a, b, source in panels(root, original, tag, scale, n, ctx, refs):
        ix, te, k = role.panel, role.test, role.testfold
        for j, d in enumerate(DURATIONS):
            ident = dict(**facts, fold=k, seconds=d, owner=source)
            learned, records = {}, {}
            for name in MODES:
                op, records[name], logs = fit_cell(a[:, j], b[:, j], y[ix], role.weights,
                                                    size[ix], t, name)
                learned[name] = op.export()
                if name == "P98":
                    train_rows.extend(dict(**facts, fold=k, seconds=d, **row) for row in logs)
            file = folder/f"profile{k}_{d}.json"
            write(file, dict(identity=ident, threshold=t, profiles=learned))
            sha = file_id(file)
            ops = restore_fit(file, ident, t)
            old, target = r[te, j], v[te, j]
            for name, op in ops.items():
                key = MODES[name][0]
                prediction = forecast(op, old, target, t, key)
                sample = np.linspace(0, len(te)-1, min(8, len(te)), dtype=int)
                one = [forecast(op, old[i:i+1], target[i:i+1], t, key)[0] for i in sample]
                gap = float(np.max(abs(prediction[sample]-one)))
                if not np.isfinite(gap) or gap > 1.e-11:
                    raise ArithmeticError("Individual report mismatch")
                out[name][te, j] = prediction
                design.append(dict(**ident, **records[name], method=name, digest=sha, single=gap))
            for name, values in fixed(old, target, t).items():
                if name in out:
                    out[name][te, j] = values
            seen[te, j] += 1
        print(tag, n, scale, k, "checked", flush=True)
    if (seen != 1).any():
        raise ArithmeticError("Missing or duplicate predictions")
    with np.load(root/tag/f"scales_{n}_{scale}"/"predictions.npz") as z:
        np.testing.assert_allclose(out["P95"], z["P95"], rtol=0., atol=1.e-9)
    for name, x in out.items():
        if not np.isfinite(x).all() or (x < r).any() or (x > np.maximum(t, r)).any():
            raise ArithmeticError("Decision falls outside the protected interval")
        if name == "locked" and any(((x >= z) != (r >= z)).any() for z in (3.95, 4., t-.05, t)):
            raise ArithmeticError("A locked decision changed")
    summary, intervals = [], []
    for j, d in enumerate(DURATIONS):
        for name in MAIN:
            stats, rows = check(r[:, j], out[name][:, j], y, size, CONFIG["P95"].knots(t))
            label = dict(**facts, method=name, seconds=d)
            summary.append(dict(**label, **stats))
            intervals.extend(dict(**label, **z) for z in rows)
    save(folder, "predictions", P98=out["P98"], locked=out["locked"])
    path = dest/str(n)/scale
    report(tag, scale, ctx, refs, out, dict.fromkeys(out, n), path, MAIN)
    for name, rows in (("design", design), ("train", train_rows), ("intervals", intervals),
                       ("joint", summary)):
        pd.DataFrame(rows).to_csv(path/f"{tag}_{name}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", choices=(5, 15), type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("results/scale_coverage"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.original, args.dest, catalogue, args.scale, args.models)
