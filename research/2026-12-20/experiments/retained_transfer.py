"""P123. Transfer the retained-fraction profiles with their verified source fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import filename
from experiments.forward_predict import PERIODS, info, load_base, verify_npz
from experiments.forward_stats import impacts, masks, summary, table
from experiments.fresh_fit import read
from experiments.protected_transfer import check_parent
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id
from experiments.retained_policy import CONFIG, apply, restore
from experiments.transport_data import signature
from experiments.transport_predict import TAG
from experiments.transport_stats import BASES


def source(cache, results, k, d):
    owner = file_id(filename(results, TAG, k))
    identity = dict(catalogue=TAG, scale="archive", models=15, fold=k, seconds=d, source=owner)
    path = cache/TAG/"retained_15_archive"/f"f{k}_{d}.json"
    digest = file_id(path)
    rows = pd.read_csv(results/"retained/15/archive"/(TAG+"_design.csv"))
    rows = rows[(rows.fold == k) & (rows.seconds == d)]
    if (set(rows.sha256) != {digest} or set(rows.source) != {owner} or
            sorted(rows.method) != sorted(CONFIG)):
        raise ValueError("Unverified retained profile")
    profiles = restore(read(path), identity, 5.)
    floor = profiles["P122"].floor
    if abs(rows.loc[rows.method == "P122", "guaranteed"].item()-floor) > 1.e-12:
        raise ValueError("Mismatched movement guarantee")
    return profiles, dict(**identity, sha256=digest, guaranteed=floor)


def issue(ops, old, v):
    if (old.shape != (len(old), len(DURATIONS)) or old.shape != v.shape or not len(old)):
        raise ValueError("Invalid inputs")
    out, checks = {}, []
    for j, d in enumerate(DURATIONS):
        a, b = old[:, j], v[:, j]
        points = apply(ops[d], a, b, 5.)
        ids = np.linspace(0, len(a)-1, min(10, len(a)), dtype=int)
        singles = [apply(ops[d], a[i:i+1], b[i:i+1], 5.) for i in ids]
        for key, z in points.items():
            gap = max(abs(z[i]-s[key][0]) for i, s in zip(ids, singles))
            if gap > 1.e-12:
                raise ArithmeticError("Inconsistent single-station prediction")
            if key not in out:
                out[key] = np.empty_like(old, dtype=float)
            out[key][:, j] = z
            checks.append(dict(seconds=d, method=key, single=gap))
    return out, pd.DataFrame(checks)


def direct(meta, old, out, floors):
    y, w = meta["mag"].astype(float), meta["weight"]
    high = y >= 5.
    scopes = masks(meta)
    if any(np.any(abs(v[high]-y[high, None]) > abs(old[high]-y[high, None])) for v in out.values()):
        raise ArithmeticError("Protected high-label error rose")
    for j, d in enumerate(DURATIONS):
        f = out["P122"][:, j]
        cap = out["whole"][:, j]-old[:, j]
        gain = abs(old[:, j]-y)-abs(f-y)
        if np.any(gain[high]+2.e-12 < floors[d]*cap[high]):
            raise ArithmeticError("The high-label retention bound failed")
        for ref in ("half", "whole", "cap25", "flat"):
            diff = abs(f-y)-abs(out[ref][:, j]-y)
            for scope in ("all", "clean"):
                use = scopes[scope]
                for t in (4, 5):
                    sub = use & (y >= t)
                    a = float(np.average(diff[use], weights=w[use])) if use.any() else np.nan
                    b = float(np.average(diff[sub], weights=w[sub])) if sub.any() else np.nan
                    yield dict(method="P122", reference=ref, seconds=d, population=scope, threshold=t,
                               all_d=a, high_d=b, point_pass=(a <= 0. and b < 0.) if sub.any() else None,
                               high_count=int(sub.sum()), floor=floors[d] if t == 5 else np.nan,
                               available=float(np.sum(w[sub]*cap[sub])) if t == 5 else np.nan,
                               achieved=float(np.sum(w[sub]*gain[sub])) if t == 5 else np.nan)


def run(a, k, region, period):
    data = a.root/PERIODS[period]/region
    cache, frozen = data/"chronological", a.root/"verified"/".cache"
    dest = a.dest/"retained_transfer"/period
    dest.mkdir(exist_ok=True, parents=True)
    sig = signature(data)
    index = pd.read_csv(a.dest/f"{period}_inputs.csv")
    if set(index.loc[index.region == region, "sha256"]) != {sig}:
        raise ValueError("Unrecognized destination")
    stem = f"{period}_{region}_fold{k}"
    _, primary = info(frozen, load_base(a.study, frozen, k, False), k, False)
    x = verify_npz(cache, stem+"_values", sig, primary)
    check_parent(cache, a.dest/"deadline"/period, sig, primary, stem, x, region, k)
    ops, receipts = {}, []
    for d in DURATIONS:
        ops[d], row = source(frozen, a.dest/"verified", k, d)
        receipts.append(row)
    manifest = pd.read_csv(a.dest/"verified"/f"compact_{TAG}_manifest.csv")
    rows = manifest[manifest.fold == k]
    if (sorted(rows.seconds) != list(DURATIONS) or set(rows.sha256) != {receipts[0]["source"]}
            or rows.g.nunique() != 1):
        raise ValueError("Unrecognized P58 model")
    v = x["P58"].astype(float)
    anchor = x["P58_anchor"]
    np.testing.assert_allclose(anchor+rows.g.iloc[0]*(x["P58_tilt"]-anchor), v,
                               rtol=0., atol=1.e-10)
    old = x["mix"].astype(float)
    out, checks = issue(ops, old, v)
    points = {**{key: x[key] for key in (*BASES, "P58")}, **out}
    if a.free:
        _, token = info(frozen, load_base(a.study, frozen, k, True), k, True)
        points["free15"] = verify_npz(cache, stem+"_free", sig, token)["free15"]
    with np.load(data/"meta.npz") as z:
        meta = dict(z)
    floors = {d: ops[d]["P122"].floor for d in DURATIONS}
    pairs = pd.DataFrame(direct(meta, old, out, floors))
    scores = summary(region, k, meta, points)
    both = pd.concat([table(scores, t) for t in (4, 5)], ignore_index=True)
    focus = both[both.method.isin(out) & both.population.isin(["all", "clean"])]
    if a.free:
        focus = focus[focus.reference == "free15"]
        suffix = "free"
    else:
        suffix = "comparison"
        events, alarms = impacts(region, k, meta, points)
        for key, df in (("checks", checks.assign(data=sig, model=primary)),
                        ("models", pd.DataFrame(receipts)), ("events", events),
                        ("alerts", alarms), ("direct", pairs)):
            df.assign(region=region, fold=k).to_csv(dest/f"{stem}_{key}.csv", index=False)
    focus.to_csv(dest/f"{stem}_{suffix}.csv", index=False)
    sel = focus[(focus.population == "all") & (focus.threshold == 5) &
                (focus.reference == ("free15" if a.free else "mix"))]
    print(period, region, k, sel.groupby("method").point_pass.sum(min_count=3).to_dict(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--free", action="store_true")
    p.add_argument("--folds", nargs="+", type=int, choices=range(5), default=[0])
    p.add_argument("--periods", nargs="+", choices=tuple(PERIODS), default=tuple(PERIODS))
    p.add_argument("--regions", nargs="+", choices=("nc", "sc"), default=["nc", "sc"])
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for fold in args.folds:
            for group in args.periods:
                for place in args.regions:
                    run(args, fold, place, group)
