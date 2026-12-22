"""P251. Fit from P67 model outputs, export one station rule and measure paired errors."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import grid_model as grid, grid_projection as method
from experiments.compact import write as export
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.fresh_fit import read, write
from experiments.fresh_score import check, masses
from experiments.fresh_split import BUDGETS, prepare
from experiments.ledger import context, record
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.station_example import examples
from experiments.station_export import raw_features


def feed(bank, j, sl, t, static, spec, rows):
    raw = {k:bank[k][sl, j] for k in HEADS}
    return grid.inputs(raw, t, static[rows], spec[rows, j])


def station_check(info, fold, one, selected, directory, folder, key, points):
    op = grid.GridStation(directory, folder, key, info["tag"], info["scale"], fold, info["run"])
    for j, d in enumerate(DURATIONS):
        op.forecast(*one(selected[0], d))
        for i in selected:
            fields = one(i, d)
            start = perf_counter_ns()
            here = op.forecast(*fields)
            elapsed = (perf_counter_ns()-start)*1.e-6
            errors = {k:abs(v-points[k][i, j]) for k, v in here.items()}
            if not np.isfinite(list(errors.values())).all():
                raise ArithmeticError("Nonfinite single-station error")
            yield dict(catalogue=info["tag"], scale=info["scale"], fold=fold, seconds=d,
                       ms=elapsed, **errors)


def issue(bank, role, t, static, spec, y, group, j, points, batch=8192):
    """The only labels and sequence IDs available here are from calibration."""
    n = len(role.panel)
    if (y.shape != (n,) or group.shape != (n,) or not len(role.test) or batch < 1
            or np.intersect1d(role.panel, role.test).size):
        raise ValueError("Require separate calibration and test rows")
    f, r, p, x = feed(bank, j, slice(n), t, static, spec, role.panel)
    fit = method.fit(f, r, p, y, t, role.weights, group, x)
    small = grid.Decision.from_fit(fit)
    code = small.encode()
    restored = grid.Decision.decode(code, t)
    largest = 0.
    for i in range(0, len(role.test), batch):
        ix = role.test[i:i+batch]
        sl = slice(n+i, n+i+len(ix))
        args = feed(bank, j, sl, t, static, spec, ix)
        values = small.predict(*args)
        for key in ("eqdgr", "free15"):
            if key in bank:
                values[key] = median(bank[key][sl, j])
        if set(values) != set(points):
            raise ArithmeticError("Incomplete estimates")
        for key, v in values.items():
            points[key][ix, j] = v
        # Compare at least one example in each inference batch to both the
        # compact trees and the original multi-control evaluation code.
        one = feed(bank, j, slice(n+i, n+i+1), t, static, spec, ix[:1])
        scalar, complete = restored.predict(*one), fit.apply(*one)
        for k, v in scalar.items():
            largest = max(largest, abs(float(v[0]-values[k][0])))
            if k in complete:
                largest = max(largest, abs(float(complete[k][0]-values[k][0])))
            if not np.isfinite(v[0]) or (k in complete and not np.isfinite(complete[k][0])):
                raise ArithmeticError("Nonfinite compact estimate")
        if largest > 1.e-9:
            raise ArithmeticError("Inconsistent scalar or exported rule")
    diag = next(row for row in fit.checks if row["method"] == method.PRIMARY)
    return code, dict(fold=role.testfold, seconds=DURATIONS[j], grid=fit.scale,
                      first=fit.plan[0], second=fit.plan[1], share=fit.plan[2],
                      calibration=n, high=int((y >= t).sum()), scalar=largest, **diag)


def verify(points, path):
    rows = []
    with np.load(path) as previous:
        for name in (method.PRIMARY, method.CHECK):
            a, b = points[name], previous[name]
            if not np.isfinite(a).all() or not np.isfinite(b).all() or a.shape != b.shape:
                raise ValueError("Missing estimates")
            np.testing.assert_allclose(a, b, atol=1.e-9, rtol=0.)
            for j, d in enumerate(DURATIONS):
                rows.append(dict(method=name, seconds=d, count=len(a),
                                 maximum=np.max(abs(a[:, j]-b[:, j]))))
    return rows


def results(tag, scale, ctx, points):
    if scale == "smoke":
        raise ValueError("No scoring on a smoke test")
    for name in grid.TARGETS:
        for base in points:
            if name == base or (name != method.PRIMARY and base in grid.TARGETS):
                continue
            for j, d in enumerate(DURATIONS):
                row = record(tag, name, d, points[name][:, j], points[base][:, j], ctx)
                yield dict(row, reference=base, historical=False, scale=scale)


def compute(a, directory, dest):
    tag, scale, free = a.tag, a.scale, not a.primary_only
    t = THRESHOLDS[tag]
    status = dict(complete=False, tag=tag, scale=scale, matched=free, outputs={})
    write(dest/"status.json", status)
    roles, _, good = prepare(a.root, tag, scale)
    run = check(directory, tag, scale, roles, a.root/tag)
    cfg = read(directory/"run.json")
    if any(file_id(a.study/k) != cfg["base_files"][k] for k in grid.FILES):
        raise ValueError("Wrong network implementation")
    ctx = context(tag, a.root)
    ctx["keep"] = good
    spec, static = study_sample(tag, a.root, ctx)
    feature = raw_features(a.root/tag)
    fold, one = examples(tag, a.study, a.root)
    np.testing.assert_array_equal(fold, ctx["fold"])
    n = len(fold)
    names = (*grid.TARGETS, *grid.BASES) + (("free15",) if free else ())
    points = {k:np.full((n, 3), np.nan) for k in names}
    seen = np.zeros(n, int)
    diagnostics, stations = [], []
    for role in roles:
        k = role.testfold
        folder = directory/f"fold{k}"
        bank, items = masses(folder, run, BUDGETS[scale], role, free)
        weights = {f"{x['head']}_{x['seed']}.pt":x["sha256"] for x in items
                   if x["ensemble"] != "free15"}
        ix, te = role.panel, role.test
        if (np.any(fold[te] != k) or not len(te) or not 1 <= a.samples <= len(te)
                or np.intersect1d(ctx["seq"][ix], ctx["seq"][te]).size):
            raise ValueError("Bad test assignment or station count")
        np.add.at(seen, te, 1)
        tr = feature[role.train]
        info = dict(tag=tag, scale=scale, fold=k, version=251, run=run, weights=weights,
                    distance=cfg["distance"], study=cfg["base_files"], rules={},
                    mean=tr.mean(0), std=tr.std(0).clamp_min(.001))
        for key in ("mean", "std"):
            info[key] = info[key].tolist()
        for j, d in enumerate(DURATIONS):
            rule, diag = issue(bank, role, t, static, spec, ctx["y"][ix], ctx["seq"][ix],
                               j, points)
            info["rules"][str(d)] = rule
            diagnostics.append(diag)
            print(tag, scale, k, d, "s", "scalar", diag["scalar"], flush=True)
        key = dest/f"rule_{k}.json.gz"
        export(key, info)
        status["outputs"][key.name] = file_id(key)
        ids = np.random.default_rng(2251+k).choice(te, a.samples, replace=False)
        stations.extend(station_check(info, k, one, ids, a.study, folder, key, points))
    mask = seen > 0
    if (np.any(seen > 1) or (not mask.all() and scale != "smoke")
            or any(not np.isfinite(v[mask]).all() or not np.isnan(v[~mask]).all()
                   for v in points.values())):
        raise ArithmeticError("Incomplete test predictions")
    save(dest, "points", **points)
    tables = dict(station=stations, checks=diagnostics)
    if scale != "smoke":
        if a.verify_from:
            tables["agreement"] = verify(points, a.verify_from/scale/tag/"predictions.npz")
        tables["scores"] = list(results(tag, scale, ctx, points))
    elif a.verify_from:
        raise ValueError("Smoke mode cannot validate benchmark arrays")
    for name, rows in tables.items():
        path = dest/f"{name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False, float_format="%.17g")
        status["outputs"][path.name] = file_id(path)
    status.update(run=run, device=cfg["device"], rows=int(mask.sum()),
                  predictions=file_id(dest/"points.npz"), complete=True)
    write(dest/"status.json", status)


def run(a):
    directory = a.checkpoints/a.scale/a.tag
    dest = a.dest/a.tag
    dest.mkdir(exist_ok=True, parents=True)
    with (directory/".writing").open("r") as src, (dest/".lock").open("a") as lock:
        fcntl.flock(src, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        with threadpool_limits(1):
            compute(a, directory, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(THRESHOLDS))
    p.add_argument("--scale", choices=tuple(BUDGETS), required=True)
    for name in ("root", "study", "checkpoints", "dest"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--verify-from", type=Path)
    p.add_argument("--samples", type=int, default=16)
    run(p.parse_args())
