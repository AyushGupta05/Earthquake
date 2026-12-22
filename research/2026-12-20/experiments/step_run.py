"""P270. Fit and verify the single fitted step from P67 checkpoints and a P251 run."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import grid_eval as ge, grid_model as gm, grid_projection as gp
from experiments import pool_projection as pp, refit_grid as gr, regret_replay as rr
from experiments import shortfall_replay as sr, step_policy as sp, step_station as st
from experiments.coverage_audit import study_sample
from experiments.fresh_fit import read, write
from experiments.fresh_score import check, masses
from experiments.fresh_split import BUDGETS, prepare
from experiments.label_panels import Panel
from experiments.landmark import block_split
from experiments.ledger import context
from experiments.local_direction import scale_grid
from experiments.ordered_pool import readout
from experiments.paired_shortfall import Tail
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.station_example import examples
from experiments.station_trees import pack
from experiments.transport_audit import score
from experiments.transport_inputs import discrepancy


def train(args, header, y, event, group, w, t):
    """Only supplied calibration records can enter an update."""
    f, ref, pool, inputs = args
    if (y.shape != (f.n,) or event.shape != y.shape or group.shape != y.shape
            or w.shape != y.shape or not np.isfinite([y, event, group, w]).all() or (w <= 0.).any()):
        raise ValueError("Different calibration records")
    split = block_split(group)
    tree, change = sr.calibration(f, inputs["P15"], y, t, w, split)
    law, raw = sr.menu(f, ref, pool, t, change, "plain")
    menu = pp.swap(raw)
    plan = rr.select(gr.gains(law, menu, y, t, w, group, split)["main"])
    grid = scale_grid(y)
    if (tuple(header["plan"]) != tuple(plan) or header["grid"] != grid
            or header["t"] != t or pack(tree) != header["tree"]):
        raise ArithmeticError("Calibration no longer produces the supplied station endpoints")
    h = readout(menu, pool, plan)
    b = gp.points(pool, menu[:, 2], h, .25, grid)[0]
    given = dict(pool=pool, high=h, quarter=b)
    params, logs = {}, []
    for name in st.RULES:
        a, log = sp.estimate(sp.RULES[name], given, y, event, group, w, t, grid)
        params[name] = a
        logs.append(dict(method=name, grid=grid, n=len(y), n_high=int((y >= t).sum()), **log))
    return params, logs


def load_points(src, tag, scale, uid, n):
    info = read(src/"status.json")
    path = src/"points.npz"
    if (not info["complete"] or info["tag"] != tag or info["scale"] != scale
            or info["run"] != uid or info["rows"] != n or info["predictions"] != file_id(path)):
        raise ValueError("Unverified P251 source or models")
    keys = (*gm.TARGETS, *gm.BASES, *(("free15",) if info["matched"] else ()))
    with np.load(path) as z:
        points = {name:z[name] for name in keys}
    if any(v.shape != (n, len(DURATIONS)) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Inconsistent station outputs")
    return info, points


def compare(panel, points, grid):
    rows = []
    for j, sec in enumerate(DURATIONS):
        tail = {k:Tail.fit(abs(a[:, j]-panel.y), np.ones(len(a))) for k, a in points.items()}
        for name in st.RULES:
            for ref in points:
                if (ref in st.RULES and (ref == name or name == "nominal")):
                    continue
                r = score(panel, points[name][:, j], points[ref][:, j],
                          tail[name], tail[ref], .5/grid if grid else 0.)
                rows.append(dict(catalogue=panel.tag, scale=panel.scale, method=name,
                                 reference=ref, seconds=sec, **r))
    return pd.DataFrame(rows)


def verify_earlier(dest, panel, points, logs, earlier):
    """Optional check using saved prior coefficients. It cannot affect the forecasts."""
    data = pd.read_csv(earlier/panel.scale/f"{panel.tag}_decisions.csv",
                       float_precision="round_trip").set_index(
                           ["fold", "seconds", "method"], verify_integrity=True)
    scores = pd.read_csv(earlier/panel.scale/f"{panel.tag}_scores.csv",
                         float_precision="round_trip")
    lut = scores.set_index(["method", "seconds", "reference"], verify_integrity=True)
    rows = []
    for v in logs:
        row = data.loc[v["fold"], v["seconds"], v["method"]]
        if (row["catalogue"] != panel.tag or row["scale"] != panel.scale
                or row["alpha"] != v["alpha"] or row["grid"] != v["grid"]):
            raise ArithmeticError("Different P265 coefficient")
    for name in st.RULES:
        for j, sec in enumerate(DURATIONS):
            loss = abs(points[name][:, j]-panel.y)
            for ref in ("mix", "pool"):
                v = lut.loc[name, sec, ref]
                diff = loss-abs(points[ref][:, j]-panel.y)
                high = panel.y >= panel.threshold
                err = discrepancy([loss.mean(), loss[high].mean(), diff.mean(), diff[high].mean()],
                                  [v["mae"], v["mae_high"], v["delta"], v["delta_high"]])
                rows.append(dict(method=name, seconds=sec, reference=ref, error=err))
    pd.DataFrame(rows).to_csv(dest/"agreement.csv", index=False, float_format="%.17g")


def run(a):
    tag, scale, t = a.tag, a.scale, THRESHOLDS[a.tag]
    source, directory = a.grid/tag, a.trained/scale/tag
    dest = a.work/scale/tag
    dest.mkdir(parents=True, exist_ok=True)
    status = dict(protocol=270, complete=False, tag=tag, scale=scale)
    write(dest/"status.json", status)
    roles, _, _ = prepare(a.root, tag, scale)
    uid = check(directory, tag, scale, roles, a.root/tag)
    ctx = context(tag, a.root)
    spec, station = study_sample(tag, a.root, ctx)
    fold, one = examples(tag, a.study, a.root)
    np.testing.assert_array_equal(ctx["fold"], fold)
    n = len(fold)
    info, points = load_points(source, tag, scale, uid, n)
    for name in st.RULES:
        points[name] = np.full((n, len(DURATIONS)), np.nan)
    seen, logs, raw, steps = np.zeros(n, int), [], [], {}
    for role in roles:
        k, ix, te = role.testfold, role.panel, role.test
        if (not np.array_equal(te, np.flatnonzero(fold == k))
                or not 1 <= a.samples <= len(te)
                or any(np.intersect1d(ctx[v][ix], ctx[v][te]).size for v in ("ev", "seq"))):
            raise ValueError("Different test records, calibration overlap or invalid sample size")
        seen[te] += 1
        key = source/f"rule_{k}.json.gz"
        digest = file_id(key)
        if digest != info["outputs"][key.name]:
            raise ValueError("Missing station rule")
        with gzip.open(key, "rt") as handle:
            header = json.load(handle)
        gm.validate(header, tag, scale, k, uid)
        bank, _ = masses(directory/f"fold{k}", uid, BUDGETS[scale], role, False)
        values = {}
        for j, sec in enumerate(DURATIONS):
            inp = ge.feed(bank, j, slice(len(ix)), t, station, spec, ix)
            values[sec], local = train(inp, header["rules"][str(sec)], ctx["y"][ix],
                                       ctx["ev"][ix], ctx["seq"][ix], role.weights, t)
            logs.extend(dict(catalogue=tag, scale=scale, fold=k, seconds=sec, **r) for r in local)
        del bank
        path = dest/f"step_{k}.json"
        write(path, st.Steps(values).encode(tag, scale, k, uid, digest))
        steps[path.name] = file_id(path)
        model = st.StepStation(a.study, directory/f"fold{k}", key, path, tag, scale, k, uid)
        ids = np.random.default_rng(2270+k).choice(te, a.samples, replace=False)
        for j, sec in enumerate(DURATIONS):
            part = {v:points[v][te, j] for v in (st.START, st.PROPOSAL)}
            for name, out in model.steps.apply(part, sec).items():
                points[name][te, j] = out
            model.forecast(*one(ids[0], sec))
            for index in ids:
                station_data = one(index, sec)
                start = perf_counter_ns()
                prediction = model.forecast(*station_data)
                elapsed = (perf_counter_ns()-start)*1.e-6
                diff = {key:abs(value-points[key][index, j]) for key, value in prediction.items()}
                if not np.isfinite(list(diff.values())).all():
                    raise ValueError("Nonfinite single-station check")
                raw.append(dict(fold=k, seconds=sec, ms=elapsed, **diff))
        print(tag, scale, k, "fitted and verified", flush=True)
    if np.any(seen != 1) or len(logs) != 30 or len({r["grid"] for r in logs}) != 1:
        raise ValueError("Missing coverage or inconsistent label precision")
    panel = Panel(tag, scale, ctx["y"], ctx["ev"], ctx["seq"], t,
                  {v:points[v] for v in ("mix", "pool", st.START, gp.PRIMARY)})
    panel.validate()
    if a.earlier is not None:
        verify_earlier(dest, panel, points, logs, a.earlier)
    scores = compare(panel, points, logs[0]["grid"])
    outputs = {}
    for name, table in (("station", pd.DataFrame(raw)), ("decisions", pd.DataFrame(logs)),
                        ("scores", scores)):
        path = dest/f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.17g")
        outputs[path.name] = file_id(path)
    if a.earlier is not None:
        outputs["agreement.csv"] = file_id(dest/"agreement.csv")
    status.update(complete=True, source=file_id(source/"status.json"), run=uid, rows=n,
                  matched=info["matched"], outputs=outputs, steps=steps, samples=a.samples)
    write(dest/"status.json", status)
    print(scores[scores.reference.isin(("mix", "pool"))][
        ["method", "seconds", "reference", "delta", "delta_high", "passed"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("pilot", "full"), required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--work", type=Path, default=Path(".cache/step_run"))
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(args)
