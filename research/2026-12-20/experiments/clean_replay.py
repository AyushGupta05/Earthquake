"""P276. Separate the cal-vs-test platform effect from changing one cutoff feature."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import survival_tree as sv
from experiments import clean_step as cs, grid_model as gm, solo_prefix as solo
from experiments import step_run as sr, step_station as ss, station_trees as trees
from experiments import tree_comparison as tc, tree_reference as tr
from experiments.compact import write as pack
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.fresh_fit import read, write
from experiments.fresh_score import check, masses
from experiments.fresh_split import BUDGETS, prepare
from experiments.label_panels import Panel
from experiments.ledger import context
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.screen import HEADS


DEST = Path("results/clean_step")
NAMES = ("mix", "pool", *cs.METHODS)


def single(folder, role, sec):
    n = len(role.output())
    heads = {v:np.empty((n, 101), dtype="f4") for v in HEADS}
    spec = np.empty((n, 32), dtype="f4")
    sta = None
    count = 0
    for a, b, block, station, spectral in solo.retrieve(folder, role, sec):
        if count != a:
            raise ValueError("Incomplete station stream")
        if sta is None:
            sta = np.empty((n, station.shape[1]), dtype="f4")
        for v in HEADS:
            heads[v][a:b] = block[v]
        sta[a:b], spec[a:b], count = station, spectral, b
    if count != n:
        raise ValueError("Missing CPU rows")
    return heads, sta, spec


def inputs(data, t, sl):
    heads, station, spectral = data
    return gm.inputs({k:v[sl] for k, v in heads.items()}, t, station[sl], spectral[sl])


def exported(folder, k, sec, source, t):
    path = folder/f"f{k}_s{sec}.json.gz"
    with gzip.open(path, "rt") as stream:
        obj = json.load(stream)
    if (obj["version"] != 276 or obj["run"] != source or obj["seconds"] != sec or obj["fold"] != k):
        raise ValueError("Different action or station bank")
    return cs.Bundle.decode(obj["codes"], t, fast=True)


def fitted(folder, role, sec, source, x, target):
    k = role.testfold
    ids = role.panel
    t = target.threshold
    values, logs = cs.fit(x, target.y[ids], target.event[ids], target.group[ids], role.weights, t)
    obj = dict(version=276, run=source, seconds=sec, fold=k, codes=values)
    path = folder/f"f{k}_s{sec}.json.gz"
    pack(path, obj)
    return exported(folder, k, sec, source, t), logs, file_id(path)


def issue(data, rule, n, te, j, out):
    """Issue in batches on independent per-record sufficient inputs, checking scalar replay."""
    maximum = 0.
    for start in range(0, len(te), 8192):
        stop = min(start+8192, len(te))
        part = inputs(data, rule.t, slice(n+start, n+stop))
        pred = rule.predict(*part)
        one = inputs(data, rule.t, slice(n+start, n+start+1))
        first = rule.predict(*one)
        for key, value in pred.items():
            out[key][te[start:stop], j] = value
            maximum = max(maximum, abs(first[key][0]-value[0]))
    if not maximum <= 1.e-9:
        raise ArithmeticError("Batching the decision changed its prediction")
    return maximum


def step_source(args, uid, k, status):
    path = args.steps/f"step_{k}.json"
    info = read(args.steps/"status.json")
    if (not info["complete"] or info["source"] != file_id(args.grid/args.tag/"status.json")
            or info["steps"][path.name] != file_id(path)):
        raise ValueError("Different P270 source")
    return ss.Steps.decode(read(path), args.tag, args.scale, k, uid,
                           status["outputs"][f"rule_{k}.json.gz"])


def branches(tree, a, b):
    """Count the first split that changes per record per tree, stopping at that split."""
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need matched, finite feature matrices")
    switches = np.zeros(len(a), dtype=int)
    tail = np.zeros_like(switches)
    if tree is None:
        return switches, tail
    table = tree.nodes
    for root in tree.root:
        nodes = np.full(len(a), root, dtype=int)
        active = np.arange(len(a))
        while len(active):
            feat = table[nodes, 0].astype(int)
            use = feat >= 0
            active, nodes, feat = active[use], nodes[use], feat[use]
            cut = table[nodes, 1]
            left = a[active, feat] <= cut
            diff = left != (b[active, feat] <= cut)
            switches[active[diff]] += 1
            tail[active[diff & (feat == sv.COL)]] += 1
            nodes = table[nodes[~diff], np.where(left[~diff], 2, 3)].astype(int)
            active = active[~diff]
    return switches, tail


def sensitivity(before, after, rule):
    """Use the same fitted MPS decision in both paths. No test outcomes enter."""
    for mode in cs.MODES:
        x, y = (cs.modified(z, mode, rule.t)[-1]["P15"] for z in (before, after))
        a, b = x[:, sv.COL], y[:, sv.COL]
        change, threshold = branches(rule.models[mode].tree, x, y)
        yield mode, np.column_stack([a, b, abs(a-b), change, threshold])


def summary(data):
    a, b, diff, switches, cutoff = data.T
    return dict(n=len(a), mean=diff.mean(), q99=np.quantile(diff, .99), maximum=diff.max(),
                different=int(np.sum(diff > 0.)), over_eps=int(np.sum(diff > sv.EPS)),
                below_batch=int(np.sum(a < 0.)), below_cpu=int(np.sum(b < 0.)),
                records_any=int(np.sum(switches > 0.)), records_cut=int(np.sum(cutoff > 0.)),
                trees_any=int(switches.sum()), trees_cut=int(cutoff.sum()))


def diagnostic(before, after, rule, start, end):
    values = {name:[] for name in cs.MODES}
    for i in range(start, end, 8192):
        sl = slice(i, min(end, i+8192))
        for key, entry in sensitivity(inputs(before, rule.t, sl), inputs(after, rule.t, sl), rule):
            values[key].append(entry)
    return [dict(feature=key, **summary(np.vstack(rows))) for key, rows in values.items()]


def run(a):
    tag, scale = a.tag, a.scale
    directory, grid = a.trained/scale/tag, a.grid/tag
    roots = a.work/scale/tag
    roles, _, _ = prepare(a.root, tag, scale)
    uid = check(directory, tag, scale, roles, a.root/tag)
    ctx = context(tag, a.root)
    spec, static = study_sample(tag, a.root, ctx)
    target = Panel(tag, scale, ctx["y"], ctx["ev"], ctx["seq"], THRESHOLDS[tag], {})
    shape = (len(target.y), len(DURATIONS))
    status, earlier = sr.load_points(grid, tag, scale, uid, shape[0])
    identity = dict(uid=uid, grid=file_id(grid/"status.json"))
    if a.cpu:
        bank = a.cpu/scale/tag
        cfg = read(bank/"run.json")
        if (cfg["source"] != uid or cfg["grid"] != identity["grid"] or cfg["tag"] != tag
                or cfg["scale"] != scale or cfg["implementation"] != file_id(Path(solo.__file__))):
            raise ValueError("Mismatched CPU bank")
        batch = verified(roots/"batch", identity)
        identity["cpu"] = file_id(bank/"run.json")
    worlds = ("cross", "cpu") if a.cpu else ("batch",)
    out = {name:{k:np.full(shape, np.nan) for k in NAMES} for name in worlds}
    logs, checks, hashes, features = [], [], {}, []
    folder = roots/worlds[-1]
    folder.mkdir(parents=True, exist_ok=True)
    write(folder/"status.json", dict(complete=False, **identity))
    for role in roles:
        k, te, n = role.testfold, role.test, len(role.panel)
        raw, _ = masses(directory/f"fold{k}", uid, BUDGETS[scale], role, False)
        if not a.cpu:
            old = step_source(a, uid, k, status)
        for j, sec in enumerate(DURATIONS):
            key = f"f{k}_s{sec}.json.gz"
            original = ({v:raw[v][:, j] for v in HEADS}, static[role.output()], spec[role.output(), j])
            if a.cpu:
                data = single(bank, role, sec)
                if file_id(roots/"batch"/key) != batch["rules"][key]:
                    raise ValueError("Changed MPS decision")
                rule = exported(roots/"batch", k, sec, uid, target.threshold)
                err = issue(data, rule, n, te, j, out["cross"])
                for role_name, a0, b0 in (("calibration", 0, n), ("test", n, n+len(te))):
                    reports = diagnostic(original, data, rule, a0, b0)
                    features.extend(dict(catalogue=tag, scale=scale, fold=k, seconds=sec,
                                         role=role_name, **v) for v in reports)
            else:
                data = original
                err = 0.
            x = inputs(data, target.threshold, slice(n))
            rule, records, digest = fitted(folder, role, sec, uid, x, target)
            hashes[key] = digest
            err = max(err, issue(data, rule, n, te, j, out[worlds[-1]]))
            if not a.cpu:
                if rule.steps["old"] != old.values[sec]:
                    raise ArithmeticError("P270 changed in the original feature fit")
                for v in (*gm.TARGETS, "mix", "pool"):
                    actual = out["batch"]["old_"+v if v in gm.TARGETS else v][te, j]
                    err = max(err, abs(actual-earlier[v][te, j]).max())
                    if not err <= 1.e-9:
                        raise ArithmeticError("P251 did not reproduce")
            meta = dict(catalogue=tag, scale=scale, train=worlds[-1], fold=k, seconds=sec)
            logs.extend(dict(**meta, **item) for item in records)
            checks.append(dict(**meta, cal=n, test=len(te), error=err, sha256=digest))
            print(tag, scale, worlds, k, sec, err, flush=True)
    for world, points in out.items():
        if set(points) != set(NAMES) or not all(np.isfinite(a).all() for a in points.values()):
            raise ArithmeticError("Incomplete held-out results")
        dest = roots/world
        dest.mkdir(parents=True, exist_ok=True)
        save(dest, "answers", **points)
        if world == "cross":
            pd.DataFrame(features).to_csv(dest/"features.csv", index=False, float_format="%.17g")
        if world == worlds[-1]:
            for name, rows in (("fits", logs), ("checks", checks)):
                pd.DataFrame(rows).to_csv(dest/f"{name}.csv", index=False, float_format="%.17g")
        write(dest/"status.json", dict(**identity, complete=True, world=world,
                                        rules=hashes if world != "cross" else batch["rules"],
                                        answers=file_id(dest/"answers.npz")))


def verified(folder, identity):
    info = read(folder/"status.json")
    if (not info["complete"] or info["world"] != folder.name
            or file_id(folder/"answers.npz") != info["answers"]
            or any(info[k] != v for k, v in identity.items())):
        raise ValueError("Inconsistent decision or forecast")
    return info


def differences(answers, batch, target):
    high = target.y >= target.threshold
    for name in NAMES:
        for j, sec in enumerate(DURATIONS):
            a, b = answers[name][:, j], batch[name][:, j]
            error = abs(a-b)
            loss = abs(a-target.y)-abs(b-target.y)
            yield dict(method=name, seconds=sec, n=len(a), mean=error.mean(),
                       q99=np.quantile(error, .99), maximum=error.max(),
                       over_micro=int((error > 1.e-6).sum()), over_tick=int((error > .001).sum()),
                       delta=loss.mean(), high_delta=loss[high].mean())


def score(a):
    tag, scale = a.tag, a.scale
    folder = a.work/scale/tag
    ctx = context(tag, a.root)
    target = Panel(tag, scale, ctx["y"], ctx["ev"], ctx["seq"], THRESHOLDS[tag], {})
    refs = ("mix", "pool", *(tr.MODELS if scale == "pilot" else ()))
    controls = {}
    if scale == "pilot":
        _, panel = tc.forecasts(a.root, tag)
        controls = {name:panel[name] for name in tr.MODELS}
    batch = None
    for world in (("batch", "cross", "cpu") if a.cpu else ("batch",)):
        path = folder/world
        identity = dict(grid=file_id(a.grid/tag/"status.json"))
        if world != "batch":
            identity["cpu"] = file_id(a.cpu/scale/tag/"run.json")
        verified(path, identity)
        with np.load(path/"answers.npz") as z:
            points = {v:z[v] for v in NAMES}
        if world == "batch":
            batch = points
            if a.cpu:
                continue
        dest = DEST/scale/tag/world
        dest.mkdir(exist_ok=True, parents=True)
        if world == "cross":
            (dest/"features.csv").write_bytes((path/"features.csv").read_bytes())
        else:
            for key in ("fits", "checks"):
                (dest/(key+".csv")).write_bytes((path/(key+".csv")).read_bytes())
        pairs = tc.compare(target, {**points, **controls}, cs.METHODS, refs)
        pairs.to_csv(dest/"paired.csv", index=False, float_format="%.17g")
        if world != "batch":
            df = pd.DataFrame(differences(points, batch, target))
            df.to_csv(dest/"changes.csv", index=False, float_format="%.17g")
        print(world, pairs[pairs.method == cs.PRIMARY][
            ["seconds", "reference", "delta", "delta_high", "paired"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", required=True, choices=("full", "pilot"))
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--work", type=Path, default=Path(".cache/clean_step"))
    parser.add_argument("--cpu", type=Path, help="P275 parent. Run only after the matching batch fit.")
    parser.add_argument("--mode", choices=("all", "fit", "score"), default="all")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.mode != "score":
            if not trees.LIB.exists() or trees.LIB.stat().st_mtime_ns < trees.SOURCE.stat().st_mtime_ns:
                trees.build()
            run(args)
        if args.mode != "fit":
            score(args)
