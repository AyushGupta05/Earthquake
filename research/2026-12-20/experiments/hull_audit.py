"""P255. Hindsight weights, offsets and label-aware intervals of median reports."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.fresh_fit import read
from experiments.fresh_score import check, masses
from experiments.fresh_split import BUDGETS, prepare
from experiments.hull_replay import checked_output, head_features
from experiments.metrics import metadata
from experiments.oracle_replay import bounds
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.stratified_audit import compare
from experiments.stratified_oracle import populations


BASE = (*HEADS, "pool")
EXTRA = (*BASE, "free15", "ordinary")
TABLES = ("interval", "ledger", "blends", "support", "verification")


def radius(error, target):
    """Smallest uniform interval expansion reducing average distance to target."""
    a = np.asarray(error, float)
    if (a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.any(a < 0.)
            or not 0. <= target < np.inf):
        raise ValueError("Invalid interval distances")
    total = np.cumsum(np.sort(a)[::-1])
    delta = float(max(0., np.max((total-target*len(a))/np.arange(1, len(a)+1))))
    achieved = np.maximum(a-delta, 0.).mean()
    if abs(achieved-min(target, a.mean())) > 1.e-9:
        raise ArithmeticError("Incorrect expansion")
    return delta


def individual(x, y, high, target):
    if (x.ndim != 2 or not x.shape[1] or y.ndim != 1 or x.shape[0] != len(y)
            or high.shape != y.shape or high.dtype.kind != "b" or not high.any()
            or target.shape != y.shape or not np.isfinite(x).all()
            or not np.isfinite([y, target]).all()):
        raise ValueError("Bad median interval inputs")
    a, b = x.min(1), x.max(1)
    impossible = abs(np.clip(y, a, b)-y)
    baseline = abs(target-y)
    clip = abs(np.clip(target, a, b)-y)-baseline
    first = radius(impossible, baseline.mean())
    second = radius(impossible[high], baseline[high].mean())
    d = impossible-baseline
    return dict(mae=baseline.mean(), high=baseline[high].mean(),
                best=impossible.mean(), best_high=impossible[high].mean(),
                delta=d.mean(), delta_high=d[high].mean(), required=max(first, second),
                all_shift=first, high_shift=second, above=np.mean(target > b),
                below=np.mean(target < a), high_above=np.mean(target[high] > b[high]),
                high_below=np.mean(target[high] < a[high]),
                clipped=clip.mean(), clipped_high=clip[high].mean())


def fresh(root, tag, scale, n):
    """Use all stored PMFs to distinguish float interpolation from rounded reports."""
    roles, _, _ = prepare(root, tag, scale)
    path = root/"fresh"/scale/tag
    uid = check(path, tag, scale, roles, root/tag)
    keys = (*HEADS, "free15")
    with np.load(path/"forecasts_matched.npz") as z:
        bank = {key:z[key].astype(float) for key in EXTRA}
    heads = {k:np.full((n, 3), np.nan) for k in keys}
    for role in roles:
        raw, _ = masses(path/f"fold{role.testfold}", uid, BUDGETS[scale], role, True)
        for start in range(0, len(role.test), 8192):
            te = role.test[start:start+8192]
            ix = slice(len(role.panel)+start, len(role.panel)+start+len(te))
            for j in range(3):
                for k in keys:
                    heads[k][te, j] = head_features(raw[k][ix, j], THRESHOLDS[tag])[0]
                mass = np.mean([raw[k][ix, j] for k in HEADS], axis=0, dtype=float)
                np.testing.assert_array_equal(median(mass), bank["pool"][te, j])
    for k in keys:
        np.testing.assert_array_equal(heads[k].astype("f4"), bank[k])
    return bank, heads


def archive(root, tag):
    medians, _ = checked_output(root, tag)
    heads = {k:medians[:, :, j] for j, k in enumerate(HEADS)}
    bank = {k:heads[k].astype("f4").astype(float) for k in HEADS}
    path = root/tag/"check_pool_prefix.npy"
    if file_id(path) != read(root/"hull"/tag/"run.json")["inputs"]["files"][path.name]:
        raise ValueError("Changed pool")
    bank["pool"] = median(np.load(path, mmap_mode="r")).astype(float)
    return bank, heads


def data(root, tag, scale):
    y, fold, _, _ = metadata(root/tag, tag)
    if file_id(root/tag/"meta.npz") != read(Path("results/fresh/inputs.json"))[tag+"/meta.npz"]["sha256"]:
        raise ValueError("Unrecognized evaluation population")
    with np.load(root/"grid_projection"/scale/tag/"predictions.npz") as z:
        target = z["P248"].astype(float)
    bank, heads = (archive(root, tag) if scale == "archive"
                   else fresh(root, tag, scale, len(y)))
    if any(z.shape != (len(y), len(DURATIONS)) or not np.isfinite(z).all()
           for z in (*bank.values(), *heads.values(), target)):
        raise ValueError("Invalid issued predictions")
    facts = pd.read_csv(Path("results/grid_projection")/scale/(tag+"_ledger.csv"))
    led = facts[facts.method == "P248"].set_index("seconds")
    if len(led) != 3:
        raise ValueError("Missing candidate comparison")
    hi = y >= THRESHOLDS[tag]
    for j, d in enumerate(DURATIONS):
        err = abs(target[:, j]-y)
        old = abs(bank["mix"][:, j]-y)
        obs = led.loc[d, ["MAE", "tail_MAE", "d_MAE", "d_tail"]].to_numpy(float)
        np.testing.assert_allclose([err.mean(), err[hi].mean(), (err-old).mean(),
                                    (err-old)[hi].mean()], obs, atol=1.e-10, rtol=0.)
    return bank, heads, y, fold, target


def menus(bank):
    yield "base", BASE, False
    yield "shift", BASE, True
    all_keys = BASE
    if "free15" in bank:
        all_keys = EXTRA
        yield "extra", EXTRA, True
    yield "identity", (*all_keys, "P248"), True


def matrix(bank, keys, j):
    return np.column_stack([bank[k][:, j] for k in keys])


def intervals(heads, y, high, target, j):
    for kind, keys in (("five", HEADS), ("plus15", (*HEADS, "free15"))):
        if keys[-1] not in heads:
            continue
        x = matrix(heads, keys, j)
        for precision, forecasts in (("continuous", x), ("stored", x.astype("f4").astype(float))):
            yield dict(kind=kind, precision=precision, **individual(forecasts, y, high, target))


def run(tag, root, dest, scale):
    bank, heads, y, fold, target = data(root, tag, scale)
    bank["P248"] = target
    t = THRESHOLDS[tag]
    w = populations(y, t, np.ones(len(y)))
    tables = {k:[] for k in TABLES}
    for j, d in enumerate(DURATIONS):
        facts = dict(catalogue=tag, scale=scale, seconds=d)
        q = target[:, j]
        for row in intervals(heads, y, y >= t, q, j):
            tables["interval"].append(dict(**facts, **row))
        for name, keys, offset in menus(bank):
            a = matrix(bank, keys, j)
            initial = None
            if name == "identity":
                initial = np.zeros((len(np.unique(fold)), len(keys)))
                initial[:, -1] = 1.
            ledger, blends, atoms = compare(a, q, y, w, fold, offset, initial, keys,
                                             dict(**facts, family=name))
            tables["ledger"].append(ledger)
            tables["blends"].extend(blends)
            tables["support"].extend(atoms)
            print(tag, scale, d, name, ledger["lower"], ledger["upper"], flush=True)
    out = dest/scale
    out.mkdir(parents=True, exist_ok=True)
    def file(k):
        return out/(tag+"_"+k+".csv")
    for key in TABLES[:-1]:
        pd.DataFrame(tables[key]).to_csv(file(key), index=False, float_format="%.17g")
    # Reconstruct both sides from the newly serialized blends and sign witnesses.
    ledger, blends, atoms = (pd.read_csv(file(k), float_precision="round_trip")
                             for k in ("ledger", "blends", "support"))
    count = n_lower = n_upper = 0
    for j, d in enumerate(DURATIONS):
        for name, keys, offset in menus(bank):
            def select(z):
                return z[(z.seconds == d) & (z.family == name)]
            line, solutions, cuts = map(select, (ledger, blends, atoms))
            if len(line) != 1:
                raise ValueError("Duplicate or missing comparison")
            saved = next(line.itertuples())
            lo, hi = bounds(saved, solutions, cuts, matrix(bank, keys, j), y,
                            target[:, j], w, fold, offset, keys)
            count += 1
            n_upper += len(solutions)
            n_lower += len(cuts)
            tables["verification"].append(dict(catalogue=tag, scale=scale, seconds=d, family=name,
                                               lower=lo, upper=hi, blends=len(solutions),
                                               supports=len(cuts),
                                               error=max(abs(lo-saved.lower), abs(hi-saved.upper))))
    if (count, n_upper, n_lower) != tuple(map(len, (ledger, blends, atoms))):
        raise ValueError("Incomplete verification")
    pd.DataFrame(tables["verification"]).to_csv(file("verification"), index=False,
                                               float_format="%.17g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=THRESHOLDS)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results/hull"))
    p.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        for tag in a.tags:
            run(tag, a.root, a.dest, a.scale)
