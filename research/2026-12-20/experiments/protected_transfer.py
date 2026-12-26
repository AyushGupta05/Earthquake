"""P115. Replay saved 2019–23 protected policies on four frozen station panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import continuum_audit, coverage_scale_audit, miss_policy, movement_audit
from experiments.compact import filename
from experiments.forward_predict import PERIODS, info, load_base, verify_npz
from experiments.forward_stats import impacts, masks, summary, table
from experiments.fresh_fit import read
from experiments.ray_policy import act, direction
from experiments.replay import DURATIONS, median
from experiments.replay_identity import file_id
from experiments.scale_audit import restore_profiles
from experiments.scale_fit import fixed, upper
from experiments.transport_data import signature
from experiments.transport_predict import TAG
from experiments.transport_stats import BASES


FILES = {"scales": "P95", "scale_coverage": "P98", "continuum": "P101",
         "allowance": "P103", "movement": "P108"}
CUTS = (3.95, 4., 4.95, 5.)


def source(root, results, k, d):
    owner = file_id(filename(results, TAG, k))
    ident = dict(fold=k, catalogue=TAG, seconds=d, scale="archive", models=15)
    operators, receipts = {}, []
    for name, method in FILES.items():
        special = name == "scale_coverage"
        prefix = "profile" if special else "f"
        field = "owner" if special else "source"
        digest = "digest" if special else "sha256"
        path = root/TAG/(name+"_15_archive")/f"{prefix}{k}_{d}.json"
        rows = pd.read_csv(results/name/"15/archive"/f"{TAG}_design.csv")
        rows = rows.loc[(rows.fold == k) & (rows.seconds == d)]
        stamp = file_id(path)
        if (not {method, "locked"} <= set(rows.method) or set(rows[digest]) != {stamp}
                or set(rows[field]) != {owner}):
            raise ValueError("Unexpected fitted policy or parent")
        meta = {**ident, field: owner}
        if name == "scales":
            bundle = restore_profiles(path, meta, 5.)
        elif name == "scale_coverage":
            bundle = coverage_scale_audit.restore_fit(path, meta, 5.)
        elif name == "continuum":
            bundle = continuum_audit.restore(path, meta)
        elif name == "allowance":
            bundle, operators["constant"] = miss_policy.restore(read(path), meta)
        else:
            bundle = movement_audit.restore(read(path), meta, 5.)
        operators[method] = bundle[method]
        operators[method+"_locked"] = bundle["locked"]
        receipts.append(dict(**ident, method=method, digest=stamp, parent=owner))
    return operators, receipts


def actions(ops, r, v):
    u, locked = upper(r, v, 5.), upper(r, v, 5., True)
    out = fixed(r, v, 5.)
    out["constant"] = np.clip(r+ops["constant"]*(u-r), r, u)
    for method in FILES.values():
        for suffix, end in (("", u), ("_locked", locked)):
            key = method+suffix
            rule = ops[key]
            out[key] = rule.predict(r, end, v) if method == "P108" else rule.predict(r, end)
    rank = ops["P108"]
    out["adaptive"] = rank.predict(r, u, v, rank.adaptive)
    out["adaptive_flat"] = rank.predict(r, u, v, rank.adaptive, "flat")
    for key, s, cuts in (("cap25", 1., ()), ("cap25_half", .5, ()), ("cap25_locked", 1., CUTS)):
        out[key] = np.minimum(u, act(r, direction(r, v, 5., .25, cuts), s, 5., cuts))
    for key, q in out.items():
        if (not np.isfinite(q).all() or (q < r).any() or (q > u).any()):
            raise ArithmeticError("Action outside the correction interval")
        if key.endswith("_locked") and any(np.any((q >= t) != (r >= t)) for t in CUTS):
            raise ArithmeticError("Locked threshold changed")
    return out


def issue(operators, r, v):
    if r.shape != v.shape or r.shape != (len(r), len(DURATIONS)) or not len(r):
        raise ValueError("Need one pair of endpoints at each deadline")
    out, checks = {}, []
    for j, d in enumerate(DURATIONS):
        ops = operators[d]
        a, b = r[:, j], v[:, j]
        x = actions(ops, a, b)
        samples = np.linspace(0, len(a)-1, min(9, len(a)), dtype=int)
        singles = [actions(ops, a[i:i+1], b[i:i+1]) for i in samples]
        for key, q in x.items():
            discrepancy = max(abs(q[i]-one[key][0]) for i, one in zip(samples, singles))
            if discrepancy > 1.e-11:
                raise ArithmeticError("Single-station mismatch")
            if key not in out:
                out[key] = np.full_like(r, np.nan, dtype=float)
            out[key][:, j] = q
            checks.append(dict(seconds=d, method=key, single=discrepancy))
    return out, pd.DataFrame(checks)


def check_parent(cache, path, sig, primary, stem, x, region, k):
    """P84 replays raw waveforms and P58 on the same stored histograms."""
    rows = pd.read_csv(path/f"{stem}_checks.csv")
    if (sorted(rows.seconds) != list(DURATIONS) or set(rows.region) != {region}
            or set(rows.fold) != {k} or set(rows.data) != {sig} or set(rows.model) != {primary}
            or set(rows.n) != {len(x["mix"])} or not (rows.max_replay <= 1.e-10).all()):
        raise ValueError("Incomplete P84 verification")
    with np.load(cache/f"{stem}_heads.npz") as z:
        if str(z["data"]) != sig or str(z["model"]) != primary:
            raise ValueError("Wrong test histograms")
        np.testing.assert_array_equal(median(z["mix"]), x["mix"])


def contrasts(meta, out):
    y = meta["mag"].astype(float)
    w = meta["weight"]
    for key, ref in (("P108", "half"), ("adaptive", "adaptive_flat")):
        for j, d in enumerate(DURATIONS):
            diff = abs(y-out[key][:, j])-abs(y-out[ref][:, j])
            for pop in ("all", "clean"):
                use = masks(meta)[pop]
                for t in (4, 5):
                    high = use & (y >= t)
                    a = float(np.average(diff[use], weights=w[use])) if use.any() else np.nan
                    b = float(np.average(diff[high], weights=w[high])) if high.any() else np.nan
                    yield dict(seconds=d, method=key, reference=ref, population=pop, threshold=t,
                               all_d=a, high_d=b, point_pass=(a <= 0. and b < 0.) if high.any() else None)


def run(a, k, region, period):
    data = a.root/PERIODS[period]/region
    cache, frozen = data/"chronological", a.root/"verified"/".cache"
    dest = a.dest/"protected"/period
    dest.mkdir(exist_ok=True, parents=True)
    sig = signature(data)
    index = pd.read_csv(a.dest/f"{period}_inputs.csv")
    if set(index.loc[index.region == region, "sha256"]) != {sig}:
        raise ValueError("Unknown input sample")
    stem = f"{period}_{region}_fold{k}"
    _, primary = info(frozen, load_base(a.study, frozen, k, False), k, False)
    x = verify_npz(cache, stem+"_values", sig, primary)
    check_parent(cache, a.dest/"deadline"/period, sig, primary, stem, x, region, k)
    ops, receipts = {}, []
    for d in DURATIONS:
        ops[d], rows = source(frozen, a.dest/"verified", k, d)
        receipts.extend(rows)
    a0, q = x["P58_anchor"], x["P58_tilt"]
    manifest = pd.read_csv(a.dest/"verified"/f"compact_{TAG}_manifest.csv")
    rows = manifest[manifest.fold == k]
    if (sorted(rows.seconds) != list(DURATIONS) or set(rows.sha256) != {receipts[0]["parent"]}
            or rows.g.nunique() != 1):
        raise ValueError("Unrecognized P58 parent")
    np.testing.assert_allclose(a0+rows.g.iloc[0]*(q-a0), x["P58"], rtol=0., atol=1.e-10)
    out, checks = issue(ops, x["mix"].astype(float), x["P58"].astype(float))
    points = {**{key: x[key] for key in (*BASES, "P58")}, **out}
    if a.free:
        _, token = info(frozen, load_base(a.study, frozen, k, True), k, True)
        points["free15"] = verify_npz(cache, stem+"_free", sig, token)["free15"]
    with np.load(data/"meta.npz") as z:
        meta = dict(z)
    scores = summary(region, k, meta, points)
    both = pd.concat([table(scores, t) for t in (4, 5)], ignore_index=True)
    focus = both[both.method.isin(out) & both.population.isin(["all", "clean"])]
    if a.free:
        focus = focus[focus.reference == "free15"]
        suffix = "free"
    else:
        suffix = "comparison"
        events, alarms = impacts(region, k, meta, points)
        if alarms[alarms.method.isin(out) & (alarms.threshold == 5)].harmed.sum():
            raise AssertionError("A protected high-label forecast was harmed")
        for key, df in (("checks", checks.assign(data=sig, model=primary)),
                        ("models", pd.DataFrame(receipts)), ("events", events),
                        ("alerts", alarms), ("direct", pd.DataFrame(contrasts(meta, out)))):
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
    p.add_argument("--regions", nargs="+", choices=("nc", "sc"), default=("nc", "sc"))
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for fold in args.folds:
            for group in args.periods:
                for place in args.regions:
                    run(args, fold, place, group)
