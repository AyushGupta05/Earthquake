"""Replay the two finalists and train matched CPU controls on the same earthquake roles."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import decision_controls as controls, decision_risk as risk, decision_store as store
from experiments import distance_evaluation as evaluation, distance_fit as fit, distance_score as ds
from experiments import fresh_score as fresh, fresh_split, mean_benchmark as mb
from experiments import transport_inputs as transport, tree_reference as tr
from experiments.local_fit import digest_array
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS, median
from experiments.replay_identity import file_id
from experiments.screen import HEADS


STAGE = "earthquake"
SCALE = "pilot"
METHODS = {"P248":"prior", "quarter":"quarter", "ordinary":"ordinary", "unprojected":"high"}


def label(tag, k, sec):
    return f"{tag}_f{k}_s{sec}"


def identity(tag, role, sec, uid):
    return dict(task=tag, stage=STAGE, seconds=int(sec), uid=uid, fold=int(role.testfold),
                fit=digest_array(role.train), cal=digest_array(role.panel), test=digest_array(role.test),
                weights=digest_array(role.weights), threshold=float(THRESHOLDS[tag]))


def read_wave(folder, tag, k, n):
    """Fold-wise test predictions. Aggregate scores are cross-checked by the evaluator."""
    points, hashes = {}, {}
    for name in store.WAVE:
        paths = list(folder.glob(f"{tag}_{name}_219_8_mps_*_{k}.npy"))
        if len(paths) != 1:
            raise ValueError("Missing or ambiguous waveform control")
        x = np.load(paths[0], allow_pickle=False)
        if x.shape != (n, 3) or not np.isfinite(x).all():
            raise ValueError("Invalid waveform control")
        points[name], hashes[name] = x.astype(float), file_id(paths[0])
    return points, hashes


def tilts(raw, j, t, mix, pool):
    n = len(pool)
    if mix.shape != (n,) or any(raw[k].shape != (n, 3, 101) for k in HEADS):
        raise ValueError("Unmatched posterior arrays")
    out = {k:np.empty(n) for k in risk.TILTS}
    for start in range(0, n, 8192):
        sl = slice(start, start+8192)
        mean = np.mean([raw[k][sl, j] for k in HEADS], axis=0, dtype=float)
        np.testing.assert_array_equal(median(mean), pool[sl])
        np.testing.assert_array_equal(median(raw["mix"][sl, j]), mix[sl])
        for k, v in risk.tilts(UniformBins(mean), t).items():
            out[k][sl] = v
    return out


def records(tag):
    def frame(name, index):
        return pd.read_csv(fit.DEST/f"{tag}_{name}.csv", float_precision="round_trip").set_index(
            ["fold", "seconds", index], verify_integrity=True)
    return frame("forecasts", "mode"), frame("decisions", "method")


def replay(root, tag, target, saved, pins, table, block):
    k, j, ix, te, w, _, train, held, c, h = block
    t = target.threshold
    out = {key:h[key] for key in (*controls.REPORTS, "P268", "up16", "anchor")}
    for key in ("mix", "pool"):
        np.testing.assert_array_equal(out[key], saved[key][te, j])
    out.update({key:saved[v][te, j] for key, v in METHODS.items()})
    logs = []
    for mode, cal, pred in fit.read(root, tag, ds.Grid(t), k, j, ix, te, w, train, held, pins):
        if mode in controls.SCORES:
            plans, log = evaluation.select(mode, c, cal, target.y[ix], t, w)
            if plans != evaluation.replay(table, k, j, mode, tag):
                raise ArithmeticError("Calibration choice changed during replay")
            name = evaluation.name(mode)
            out[name] = evaluation.issued(mode, plans, h, pred)[name]
            logs.append(log[0])
    if set(out) != set(controls.POINTS) or len(logs) != len(controls.SCORES):
        raise ValueError("Incomplete pilot methods")
    return out, logs


def panel(raw, x, target, role, block):
    k, j, ix, te, w, _, train, held, c, h = block
    if k != role.testfold:
        raise ValueError("Unexpected test fold")
    for a, b in ((ix, role.panel), (te, role.test), (w, role.weights)):
        np.testing.assert_array_equal(a, b)
    def combine(name):
        return np.r_[c[name], h[name]]
    options = tilts(raw, j, target.threshold, combine("mix"), combine("pool"))
    cal = {k:c[k] for k in controls.REPORTS}
    test = {k:h[k] for k in controls.REPORTS}
    cal.update({k:v[:len(ix)] for k, v in options.items()})
    test.update({k:v[len(ix):] for k, v in options.items()})
    return controls.Panel(x[role.train], target.y[role.train], x[ix], target.y[ix], x[te],
                          w, target.group[ix], target.threshold, train, held, cal, test)


def run(root, tag):
    start = monotonic()
    roles, _, _ = fresh_split.prepare(root, tag, SCALE)
    source = root/"fresh"/SCALE/tag
    uid = fresh.check(source, tag, SCALE, roles, root/tag)
    target, blocks = mb.panels(root, tag)
    ref, saved = transport.reference(root, tag, SCALE)
    for key in ("y", "group", "event"):
        np.testing.assert_array_equal(getattr(target, key), getattr(ref, key))
    pins, table = records(tag)
    seen = np.zeros((len(target.y), 3), np.uint8)
    for role in roles:
        k, te = role.testfold, role.test
        raw, _ = fresh.masses(source/f"fold{k}", uid, fresh_split.BUDGETS[SCALE], role, False)
        other, hashes = read_wave(root/"literature-side", tag, k, len(te))
        for j, sec, x in tr.features(root/tag, len(target.y)):
            block = next(blocks)
            if block[:2] != (k, j) or not np.array_equal(block[3], te):
                raise ValueError("Unexpected fold or deadline")
            np.add.at(seen[:, j], te, 1)
            key, info = label(tag, k, sec), identity(tag, role, sec, uid)
            if store.locations(STAGE, key)[1].is_file():
                previous = store.manifest(STAGE, key, te, info)
                if previous["wave"] != hashes:
                    raise ValueError("Waveform controls changed")
                print(key, "verified", flush=True)
                continue
            points, decisions = replay(root, tag, target, saved, pins, table, block)
            points.update({name:a[:, j] for name, a in other.items()})
            batch = panel(raw, x, target, role, block)
            extra, logs = controls.fit(batch)
            store.record(STAGE, key, te, {**points, **extra}, info,
                         dict(**logs, wave=hashes, selection=decisions, features=digest_array(x)))
            print(key, "all predictions recorded", round(monotonic()-start, 2), flush=True)
            del batch, points, extra, x
        del raw, other
    if next(blocks, None) is not None or np.any(seen != 1):
        raise ArithmeticError("Missed or repeated records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for task in args.tasks:
            run(args.root, task)
