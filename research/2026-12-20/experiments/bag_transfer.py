"""P128. Frozen six- and fifteen-model corrections on earlier and later California."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bag_audit import restore
from experiments.bag_policy import ALL, FIT, predict
from experiments.compact import filename
from experiments.forward_predict import PERIODS, info, load_base, verify_npz
from experiments.forward_stats import impacts, masks, summary, table
from experiments.protected_transfer import check_parent
from experiments.replay import DURATIONS, median
from experiments.replay_identity import file_id
from experiments.transport_data import signature
from experiments.transport_predict import TAG
from experiments.transport_stats import BASES


def policies(frozen, dest, k, n, source):
    design = pd.read_csv(dest/"bags"/str(n)/"archive"/f"{TAG}_design.csv")
    ops, rows = {}, []
    for d in DURATIONS:
        ident = dict(catalogue=TAG, scale="archive", models=n, fold=k, seconds=d, source=source)
        path = frozen/TAG/"bags_archive"/f"n{n}_f{k}_{d}.json"
        digest = file_id(path)
        sel = design[(design.fold == k) & (design.seconds == d)]
        if (sorted(sel.method) != sorted(FIT) or set(sel.sha256) != {digest}
                or set(sel.source) != {source} or set(sel.models) != {n}):
            raise ValueError("Unverified P127 rule")
        ops[d] = restore(path, ident, 5.)
        rows.append(dict(**ident, sha256=digest))
    return ops, rows


def issue(ops, old, v):
    if old.shape != v.shape or old.shape != (len(old), 3) or len(old) == 0:
        raise ValueError("Need the three matched deadlines")
    out = {name: np.empty_like(old, dtype=float) for name in ALL}
    for j, d in enumerate(DURATIONS):
        r, b = old[:, j], v[:, j]
        test = predict(r, b, 5., ops[d])
        for i in np.linspace(0, len(r)-1, min(16, len(r)), dtype=int):
            single = predict(r[i:i+1], b[i:i+1], 5., ops[d])
            if any(single[name][0] != test[name][i] for name in ALL):
                raise ArithmeticError("Single-station disagreement")
        for key in out:
            out[key][:, j] = test[key]
    np.testing.assert_array_equal(out["current"][:, -1], out["P127"][:, -1])
    return out


def direct(meta, values):
    y, w = meta["mag"].astype(float), meta["weight"].astype(float)
    keep = masks(meta)
    for j, d in enumerate(DURATIONS):
        x = values["P127"][:, j]
        for name in ("current", "paired", "ungrouped", "constant", "half", "whole", "P58"):
            delta = abs(x-y)-abs(values[name][:, j]-y)
            for scope in ("all", "clean"):
                ix = keep[scope]
                a = np.average(delta[ix], weights=w[ix]) if ix.any() else np.nan
                for t in (4, 5):
                    high = ix & (y >= t)
                    h = np.average(delta[high], weights=w[high]) if high.any() else np.nan
                    yield dict(seconds=d, reference=name, population=scope, threshold=t,
                               high_n=int(high.sum()), all_d=a, high_d=h,
                               point_pass=(a <= 0. and h < 0.) if high.any() else None)


def verify(data, results, frozen, study, k, period, region):
    sig = signature(data)
    index = pd.read_csv(results/f"{period}_inputs.csv")
    if set(index.loc[index.region == region, "sha256"]) != {sig}:
        raise ValueError("Unrecognized evaluation population")
    folder = data/"chronological"
    stem = f"{period}_{region}_fold{k}"
    _, primary = info(frozen, load_base(study, frozen, k, False), k, False)
    x = verify_npz(folder, stem+"_values", sig, primary)
    check_parent(folder, results/"deadline"/period, sig, primary, stem, x, region, k)
    with np.load(folder/f"{stem}_heads.npz") as z:
        np.testing.assert_array_equal(median(z["eqdgr"]), x["eqdgr"])
    owner = file_id(filename(results/"verified", TAG, k))
    manifest = pd.read_csv(results/"verified"/f"compact_{TAG}_manifest.csv")
    rows = manifest[manifest.fold == k]
    if (sorted(rows.seconds) != list(DURATIONS) or set(rows.sha256) != {owner}
            or rows.g.nunique() != 1):
        raise ValueError("Unrecognized P58 model")
    anchor = x["P58_anchor"]
    np.testing.assert_allclose(anchor+rows.g.iloc[0]*(x["P58_tilt"]-anchor), x["P58"],
                               rtol=0., atol=1.e-10)
    return stem, sig, primary, x, owner


def changes(region, k, meta, values):
    events, alerts = [], []
    scopes = masks(meta)
    for name in ("all", "clean"):
        keep = scopes[name]
        if not keep.any():
            continue
        fields = {key: meta[key][keep] for key in ("year", "mag", "weight", "cluster", "event", "source")
                  if key in meta}
        points = {key: z[keep] for key, z in values.items()}
        e, a = impacts(region, k, fields, points)
        alerts.append(a.assign(population=name, records=int(keep.sum())))
        if not e.empty:
            events.append(e[e.method == "P127"].assign(population=name))
    return (pd.concat(events, ignore_index=True) if events else pd.DataFrame(),
            pd.concat(alerts, ignore_index=True))


def run(a, k, period, region):
    data = a.root/PERIODS[period]/region
    frozen = a.root/"verified"/".cache"
    stem, sig, parent, x, owner = verify(data, a.dest, frozen, a.study, k, period, region)
    references = {key: x[key] for key in (*BASES, "P58")}
    if a.free:
        _, token = info(frozen, load_base(a.study, frozen, k, True), k, True)
        references["free15"] = verify_npz(data/"chronological", stem+"_free", sig, token)["free15"]
    with np.load(data/"meta.npz") as z:
        meta = dict(z)
    high = meta["mag"] >= 5.
    old = x["mix"].astype(float)
    for n, key in ((6, "eqdgr"), (15, "P58")):
        dest = a.dest/"bag_transfer"/str(n)/period
        dest.mkdir(exist_ok=True, parents=True)
        ops, receipts = policies(frozen, a.dest/"verified", k, n, owner)
        output = issue(ops, old, x[key].astype(float))
        labels = meta["mag"][high, None].astype(float)
        if any(np.any(abs(z[high]-labels) > abs(old[high]-labels)) for z in output.values()):
            raise ArithmeticError("Individual protection failed")
        values = {**references, **output}
        scores = summary(region, k, meta, values)
        both = pd.concat([table(scores, t) for t in (4, 5)], ignore_index=True)
        focus = both[both.method.isin(output) & both.population.isin(["all", "clean"])]
        if a.free:
            focus = focus.loc[focus.reference == "free15"]
        else:
            focus = focus[(focus.reference == "mix") | (focus.method == "P127")]
            events, alerts = changes(region, k, meta, values)
            for name, frame in (("direct", pd.DataFrame(direct(meta, values))),
                                ("alerts", alerts), ("events", events),
                                ("models", pd.DataFrame(receipts).assign(parent=parent, data=sig))):
                frame.assign(region=region, fold=k).to_csv(dest/f"{stem}_{name}.csv", index=False)
        suffix = "free" if a.free else "comparison"
        focus.to_csv(dest/f"{stem}_{suffix}.csv", index=False)
        test = focus[(focus.reference == ("free15" if a.free else "mix")) &
                     (focus.population == "all") & (focus.threshold == 5)]
        print(period, region, k, n, test.groupby("method").point_pass.sum(min_count=3).to_dict(),
              flush=True)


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
            for window in args.periods:
                for destination in args.regions:
                    run(args, fold, window, destination)
