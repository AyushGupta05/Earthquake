"""P275. Recover independent station forecasts for every calibration and test prefix."""
from __future__ import annotations

import argparse
import fcntl
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import grid_model as gm
from experiments.cost_audit import save
from experiments.fresh_fit import read, write, pin, token
from experiments.fresh_score import check
from experiments.fresh_split import prepare, BUDGETS
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS, THRESHOLDS, pmf
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.station import check_input
from experiments.station_example import examples


CHUNK = 2048


@torch.inference_mode()
def one(model, wave, factors, station, seconds):
    x, f, s = check_input(wave, factors, station, len(model.mean), seconds)
    z = ((s-model.mean)/model.std).clamp(-10., 10.)[None]
    amp = model.amplitude(((x-x.mean(-1, keepdim=True))*f[:, None])[None])
    duration = torch.tensor([DURATIONS.index(seconds)], dtype=torch.long)
    heads = []
    for name in HEADS:
        values = [pmf([net], *amp, z, duration, model.edges).numpy() for net in model.bank[name]]
        heads.append(np.mean(values, axis=0, dtype=np.float32)[0])
    signal = x.numpy()[None].astype(float)*f.numpy()[None, :, None]
    spectrum = descriptors(signal, seconds).astype("f4")[0]
    return np.stack(heads), spectrum, s.numpy()


def verify(model, sample, banks, spec, sta):
    seconds = sample[-1]
    rule = model.rules[seconds]
    heads = {key:banks[i:i+1] for i, key in enumerate(HEADS)}
    x = gm.inputs(heads, rule.t, sta[None], spec[None])
    out = rule.predict(*x)
    answer = model.forecast(*sample)
    if set(out) != set(answer):
        raise ValueError("Mismatched station outputs")
    err = max(abs(v[0]-answer[k]) for k, v in out.items())
    if not err <= 1.e-12:
        raise ArithmeticError("Different single-station prediction")
    return float(err)


def parts(length):
    for a in range(0, length, CHUNK):
        yield a, min(length, a+CHUNK)


def names(folder, fold, seconds, start):
    key = f"f{fold}_s{seconds}_i{start}"
    return folder/(key+".npz"), folder/(key+".json")


def segment(model, fetch, ids, sec):
    mass = np.empty((len(ids), len(HEADS), 101), dtype="f4")
    spec = np.empty((len(ids), 32), dtype="f4")
    sta = np.empty((len(ids), len(model.mean)), dtype="f4")
    if not len(ids):
        raise ValueError("No prefixes")
    for i, row in enumerate(ids):
        sample = fetch(row, sec)
        mass[i], spec[i], sta[i] = one(model, *sample)
        if i == 0:
            err = verify(model, sample, mass[i], spec[i], sta[i])
    if (not np.isfinite(mass).all() or (mass < 0.).any() or (mass.sum(2) <= 0.).any()
            or not np.isfinite(spec).all() or not np.isfinite(sta).all()):
        raise ArithmeticError("Invalid single-record result")
    return dict(mass=mass, spec=spec, sta=sta), err


def identity(uid, ids, k, sec, a):
    return dict(run=uid, fold=k, seconds=sec, start=a, n=len(ids), roles=digest_array(ids))


def validate(path, marker, item):
    info = read(marker)
    if (any(info[key] != value for key, value in item.items())
            or info["sha256"] != file_id(path) or not 0. <= info["check"] <= 1.e-12):
        raise ValueError("Invalid chunk or replay source")
    return info


def produce(model, fetch, ids, folder, item):
    path, marker = names(folder, item["fold"], item["seconds"], item["start"])
    if marker.exists():
        return validate(path, marker, item)
    start = monotonic()
    out, err = segment(model, fetch, ids, item["seconds"])
    save(folder, path.stem, **out)
    record = dict(**item, elapsed=monotonic()-start, check=err, sha256=file_id(path))
    write(marker, record)
    return record


def run(a, folder):
    tag = a.tag
    base = a.trained/a.scale/tag
    source = a.grid/tag
    summary = read(source/"status.json")
    roles, _, _ = prepare(a.root, tag, a.scale)
    uid = check(base, tag, a.scale, roles, a.root/tag)
    if (not summary["complete"] or summary["tag"] != tag or summary["scale"] != a.scale
            or summary["run"] != uid or len(a.folds) != len(set(a.folds))):
        raise ValueError("Mismatched grid source or repeated fold")
    fold, fetch = examples(tag, a.study, a.root)
    config = dict(protocol=275, tag=tag, scale=a.scale, source=uid, grid=file_id(source/"status.json"),
                  cpu=platform.machine(), torch=torch.__version__, numpy=np.__version__,
                  implementation=file_id(Path(__file__)), heads=list(HEADS), chunk=CHUNK)
    stamp = pin(folder, config)
    for k in a.folds:
        role = roles[k]
        key = source/f"rule_{k}.json.gz"
        if (k != role.testfold or file_id(key) != summary["outputs"][key.name]
                or not np.array_equal(role.test, np.flatnonzero(fold == k))):
            raise ValueError("Station source or evaluation slice changed")
        model = gm.GridStation(a.study, base/f"fold{k}", key, tag, a.scale, k, uid)
        ids = role.output()
        rows = []
        for sec in DURATIONS:
            for first, last in parts(len(ids)):
                series = ids[first:last]
                item = identity(stamp, series, k, sec, first)
                log = produce(model, fetch, series, folder, item)
                rows.append(dict(catalogue=tag, scale=a.scale, **log))
                print(tag, k, sec, last, len(ids), round(log["elapsed"], 2), flush=True)
        if sum(v["n"] for v in rows) != len(ids)*len(DURATIONS):
            raise ArithmeticError("Missing chunks")
        pd.DataFrame(rows).to_csv(folder/f"fold{k}.csv", index=False, float_format="%.17g")


def retrieve(folder, role, seconds):
    config = read(folder/"run.json")
    if (config["protocol"] != 275 or config["heads"] != list(HEADS)
            or config["chunk"] != CHUNK or seconds not in DURATIONS):
        raise ValueError("Unrecognized CPU bank")
    stamp = token(config)
    ids = role.output()
    for a, b in parts(len(ids)):
        k = role.testfold
        path, marker = names(folder, k, seconds, a)
        validate(path, marker, identity(stamp, ids[a:b], k, seconds, a))
        with np.load(path) as z:
            m, sta, spec = z["mass"], z["sta"], z["spec"]
        if (m.shape != (b-a, len(HEADS), 101) or sta.ndim != 2 or len(sta) != b-a
                or spec.shape != (b-a, 32)):
            raise ValueError("Incomplete station replay")
        yield a, b, {name:m[:, i] for i, name in enumerate(HEADS)}, sta, spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", required=True, choices=tuple(k for k in BUDGETS if k != "smoke"))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--work", type=Path, default=Path(".cache/solo_prefix"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    destination = args.work/args.scale/args.tag
    destination.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), (destination/".running").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, destination)
