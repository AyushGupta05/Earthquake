"""P111. Exchange two ordinary seeds and a specialist, keeping the P99 fit."""
import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import keys, write as dump
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.five_panel import check_run
from experiments.fresh_fit import read, write
from experiments.ledger import context
from experiments.matched_replay import SOURCES, extra_weights, label, validate, verify_original
from experiments.matched_rule import Rule, fit
from experiments.mixture_audit import verify_split
from experiments.peer import motion
from experiments.prefix_check import provider
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.replay_identity import file_id
from experiments.station_export import raw_features
from experiments.three_station import checkout
from experiments.triplet import ORDERS
from experiments.triplet_run import fold_checks, predict, verify


def layout(order):
    if order not in ORDERS:
        raise ValueError("Expect three distinct seed positions")
    return dict(zip("ABE", zip(("mix", "mix", "eqdgr"), map(int, order))))


def names(order):
    layout(order)
    return tuple("S"+order+x for x in ("", "_pool", "_mean"))


def deadlines(points):
    """All steps depart from the pool of the same three members."""
    result = dict(points)
    for order in ORDERS:
        key, pool, _ = names(order)
        a, b = points[pool], points[key]
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not np.isfinite([a, b]).all():
            raise ValueError("All three deadlines required")
        result[key+"_half"] = a+.5*(b-a)
        result[key+"_time"] = a+np.sqrt(np.asarray(DURATIONS)/5.)*(b-a)
    return result


def verify_pairs(points, previous):
    for order in ORDERS:
        swapped = order[1]+order[0]+order[2]
        for a, b in zip(names(order)[1:], names(swapped)[1:]):
            np.testing.assert_array_equal(points[a], points[b])
    np.testing.assert_array_equal(points["S012"], previous["ABE"])
    np.testing.assert_array_equal(points["S012_pool"], previous["ABE_pool"])


def parent(a, role, uid, rid):
    folder = a.root/"matched"/a.scale/a.tag/f"fold{role.testfold}"
    prior = label(a.tag, a.scale, role, rid, extra_weights(a, role, uid))
    points, meta = validate(folder, prior, role)
    info = dict(protocol=111, prior=prior, code=file_id(Path(__file__)),
                points=meta["hash"], policy=meta["models"]["ABE"]["sha256"])
    return info, {k: points[k] for k in ("ABE", "ABE_pool")}


def existing(folder, role, info, previous):
    state = read(folder/"summary.json")
    if (state["identity"] != info or state["hash"] != file_id(folder/"points.npz")
            or set(state["models"]) != set(ORDERS)
            or state["models"]["012"]["sha256"] != info["policy"]
            or any(file_id(folder/(s+".json.gz")) != state["models"][s]["sha256"] for s in ORDERS)):
        raise ValueError("Seed comparison or primary policy has changed")
    expected = {k for s in ORDERS for k in names(s)}
    with np.load(folder/"points.npz") as z:
        np.testing.assert_array_equal(z["rows"], role.test)
        if set(z.files) != expected | {"rows"}:
            raise ValueError("Missing permutation or control")
        points = {k: z[k] for k in expected}
    if any(v.shape != (len(role.test), 3) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Incomplete seed forecasts")
    verify_pairs(points, previous)
    return points, state


def submit(tag, role, bank, ctx, features, folder, info, previous):
    k, ix, test = role.testfold, role.panel, role.test
    site, station, spec, wave = features
    data = (ctx["y"][ix], role.weights, ctx["seq"][ix], ctx["ev"][ix], site[ix],
            station[ix], spec[ix], wave[ix])
    results, profiles = {}, {}
    n = len(ix)
    for order in ORDERS:
        source = {letter: bank[key] for letter, key in layout(order).items()}
        file = folder/(order+".json.gz")
        dump(file, fit(tag, k, "ABE", {a: v[:n] for a, v in source.items()}, *data))
        digest = file_id(file)
        if order == "012" and digest != info["policy"]:
            raise ArithmeticError("P99 fit changed")
        with gzip.open(file, "rt") as fp:
            rule = Rule(json.load(fp), tag, k, "ABE", True)
        profiles[order] = dict(g=rule.g, sha256=digest)
        keys = names(order)
        results.update({a: np.full((len(test), 3), np.nan) for a in keys})
        for start in range(0, len(test), 8192):
            sl, block = slice(start, start+8192), slice(n+start, n+start+8192)
            ids = test[sl]
            for j, seconds in enumerate(DURATIONS):
                mass = {a: v[block, j] for a, v in source.items()}
                value = rule.predict(mass, seconds, station[ids], spec[ids, j], wave[ids, j], site[ids])
                avg = np.mean([median(mass[a]) for a in "ABE"], axis=0, dtype=float)
                for name, z in zip(keys, (value["ABE"], value["ABE_pool"], avg)):
                    results[name][sl, j] = z
    if any(not np.isfinite(z).all() for z in results.values()):
        raise ArithmeticError("Missing predictions")
    verify_pairs(results, previous)
    save(folder, "points", rows=test, **results)
    write(folder/"summary.json", dict(identity=info, models=profiles, hash=file_id(folder/"points.npz")))


def run(a):
    base = a.root/a.tag
    original = a.out/a.scale/a.tag
    cfg = read(original/"run.json")
    a.batch, a.device = cfg["batch"], cfg["device"]
    checkout(a.study, a.tag, a.scale, cfg["network_files"])
    ctx = context(a.tag, a.root)
    roles, uid, rid = check_run(a, ctx, cfg)
    spec, station = study_sample(a.tag, a.root, ctx)
    wave, _ = motion(base, len(station))
    raw = raw_features(base)
    load = provider(base, a.tag, a.study.resolve(), False)
    with np.load(base/"meta.npz") as z:
        site = keys(ctx["station"], z["family"])
        factor = torch.from_numpy(z["phys_factor"].astype("f4"))
    saved = None
    if a.scale == "archive":
        with np.load(base/"check_prefix_extended.npz") as z:
            saved = z["mix"]
    start = monotonic()
    for role in roles:
        k = role.testfold
        if k not in a.folds:
            continue
        verify_split(ctx, role)
        earlier = verify(original/f"fold{k}", rid, k)
        info, previous = parent(a, role, uid, rid)
        folder = a.root/"seeds"/a.scale/a.tag/f"fold{k}"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder/"summary.json").exists():
            print(a.tag, a.scale, k, "replaying", flush=True)
            with TemporaryDirectory(dir=folder) as tmp:
                bank, means = predict(a, role, uid, raw, load, factor, Path(tmp))
                if fold_checks(role, bank, means, saved) != earlier["checks"]:
                    raise ValueError("Different P69 member averages")
                verify_original(a, role, rid, {letter: bank[key] for letter, key in SOURCES.items()})
                submit(a.tag, role, bank, ctx, (site, station, spec, wave), folder, info, previous)
                del bank, means
        existing(folder, role, info, previous)
        print(a.tag, a.scale, k, "verified", len(role.test), round(monotonic()-start, 2), flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("tag", choices=tuple(THRESHOLDS))
    p.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path(".cache/three"))
    p.add_argument("--fresh", type=Path, default=Path(".cache/fresh"))
    p.add_argument("--original", type=Path, default=Path("results"))
    p.add_argument("--weights", type=Path, default=os.getenv("EEW_WEIGHTS", "checkpoints_backup"))
    return p


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(parser.parse_args())
