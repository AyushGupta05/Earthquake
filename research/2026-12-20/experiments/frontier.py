"""Hindsight trade-off curves, including an intentionally advantaged matched-bulk oracle.

Nothing in this file defines or selects a deployed decision. Ratios chosen here
use test outcomes. Convex interpolation represents randomization between fixed
procedures, not a claim about an attainable deterministic network.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.metrics import metadata
from experiments.pricing import guarded_cap
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.screen import read, HEADS

RATIOS = np.unique(np.r_[np.round(np.geomspace(.03, 100, 57), 4), 1., 1.05, 1.1, 1.2,
                         1.4, 1.5, 2., 3., 4., 8., 16., 32., 64., 128., 257., 512., 1024.])


def wmed(f, threshold, ratios):
    """Conventional ratio-weighted absolute loss. Same mass grid as P1 and P2."""
    ratio = np.asarray(ratios, float)[None, :]
    if not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("Bad ratio")
    cut = f.prob(threshold).clip(0., 1.)[:, None]
    half = (cut+ratio*(1-cut))*.5
    q = np.where(half <= cut, half, cut+(half-cut)/ratio).clip(1.e-9, 1.-1.e-9)
    ends = torch.from_numpy(f.cdf)
    k = torch.searchsorted(ends, torch.from_numpy(q)).numpy().clip(1, f.k)
    i = f.rows[:, None]
    frac = ((q-f.cdf[i,k-1])/np.maximum(f.p[i,k-1], 1.e-15)).clip(0, 1)
    return f.lower + f.width*(k-1+frac)


def lower_hull(x, y):
    """Indices of the decreasing lower convex envelope for loss minimization."""
    hull = []
    for j in np.lexsort((y, x)):
        if hull and (x[j] == x[hull[-1]] or y[j] >= y[hull[-1]]):
            continue
        while len(hull) > 1:
            a, b = hull[-2:]
            if (y[b]-y[a])*(x[j]-x[b]) < (y[j]-y[b])*(x[b]-x[a]):
                break
            hull.pop()
        hull.append(j)
    return np.array(hull, dtype=int)


def best(rows, budget):
    """Best deterministic setting and relaxed optimum under a fixed mean constraint."""
    x, y = rows.d_MAE.to_numpy(), rows.d_tail.to_numpy()
    ii = lower_hull(x, y)
    good = np.flatnonzero(x <= budget)
    if not len(good):
        return dict(deterministic=np.nan, relaxed=np.nan, ratio=np.nan)
    j = good[np.argmin(y[good])]
    return dict(deterministic=y[j], relaxed=np.interp(budget, x[ii], y[ii]),
                achieved=x[j], family=rows.family.iloc[j], ratio=rows.ratio.iloc[j])


def curves(p, y, r, t, deadline, n_batch=8192):
    ratios = RATIOS
    sums = {}
    high = y >= t
    def add(name, v, target, rr, ie, hi):
        if name not in sums:
            sums[name] = np.zeros((6, len(ratios)))
        diff = abs(v-target)-ie
        crossed = ((v >= 3.95) != (rr >= 3.95)).sum(0)
        sums[name] += np.stack([diff.sum(0), diff[hi].sum(0), (diff[hi]>1.e-7).sum(0), crossed,
                                (diff[hi]<-1.e-7).sum(0), (abs(v-rr) > 1.e-7).sum(0)])
    j = DURATIONS.index(deadline)
    for k in range(0, len(y), n_batch):
        s = slice(k, k+n_batch)
        rr, target = r[s, j, None], y[s, None]
        ie = abs(rr-target)
        hi = high[s]
        caps = np.minimum(np.maximum(rr, 2*t-rr), guarded_cap(rr))
        members = {name: q[s, j] for name, q in p.items()}
        members["pool"] = np.mean([members[h] for h in HEADS], axis=0, dtype=float)
        def record(name, output):
            add(name, output, target, rr, ie, hi)
        for name, v in members.items():
            f = UniformBins(v)
            for group, cut in (("M4", 3.95), ("bin", t-.05), ("T", t)):
                a = wmed(f, cut, ratios)
                if name != "pool":
                    # Single-head reference and archive store points in float32.
                    a = a.astype(np.float32).astype(float)
                record(name+"_"+group, a)
                if name=="pool" and group in ("bin", "T"):
                    for shrink in [.25, .5, .75, 1.]:
                        z = (rr+shrink*(a-rr)).clip(rr, caps)
                        record(f"protected_{group}_{shrink:g}", z)
                        if group=="T":
                            record(f"blend_{shrink:g}", rr+shrink*(a-rr))
        # Shape-preserving fixed shifts are a strong low-complexity rival.
        shift = np.log(ratios)[None, :]*.05
        record("constant", rr+shift)
        record("protected_constant", np.clip(rr+shift, rr, caps))
    outputs = []
    for name, val in sums.items():
        for i, ratio in enumerate(ratios):
            overall, large, hurt, flips, helped, changed = val[:, i]
            outputs.append(dict(seconds=deadline, family=name, ratio=ratio,
                                d_MAE=overall/len(y), d_tail=large/high.sum(),
                                tail_harmed=int(hurt), alert_flips=int(flips),
                                tail_improved=int(helped), change_rate=changed/len(y)))
    return pd.DataFrame(outputs)


def oracle(frame, queries):
    f = frame.family
    rivals = {"reference_M4": f=="mix_M4", "reference_any_cut": f.str.startswith("mix_"),
              "old_heads": f.str.startswith(tuple(n+"_" for n in HEADS)),
              "ordinary_pool": f.str.startswith("pool_"),
              "protected_pool": f.str.startswith("protected_") & (f!="protected_constant"),
              "blend": f.str.startswith("blend_"), "any": f.notna()}
    if f.str.startswith("free15").any():
        rivals["free15"] = f.str.startswith("free15")
    records = []
    for q, (cost, high) in queries.items():
        for label, mask in rivals.items():
            res = best(frame[mask], cost)
            records.append(dict(target=q, rival=label, budget=cost, d_tail=high, **res,
                                minus_relaxed=high-res["relaxed"]))
    return pd.DataFrame(records)


def run(cat, folder, dest, local=False, extra=False, reuse=False):
    t = 5 if cat=="ceed" else THRESHOLDS[cat]
    tag = f"{cat}_local_m{t}" if local else cat
    src = folder.parent/cat if local else folder
    y, fold, ev, group = metadata(src, cat, full=(cat!="ceed"))
    if local:
        with np.load(folder/f"actions_m{t}.npz") as v:
            actions = {k:v[k] for k in ("mix", "P1", "P2")}
    else:
        with np.load(folder/"actions.npz") as x, np.load(folder/"actions2.npz") as z:
            actions = {"mix":x["mix"], "P1":x["P1"], "P2":z["P2"]}
    if (folder/"P3.npy").is_file():
        actions["P3"] = np.load(folder/"P3.npy")
    if (folder/"P5.npy").is_file():
        actions["P5"] = np.load(folder/"P5.npy")
        with np.load(folder/"anchor_actions.npz") as v:
            actions["P4"] = v["anchored_0.25"]
        with np.load(folder/"sign_actions.npz") as v:
            actions["free_no_price"] = v["free_no_price"]
    p = read(folder, HEADS+(("free15",) if extra else ()))
    curve_file = dest/f"frontier_{tag}.csv"
    if reuse:
        previous = pd.read_csv(curve_file)
        if previous.family.str.startswith("free15").any()!=extra:
            raise ValueError("Run the whole curve when changing families")
    high = y >= t
    r = actions["mix"]
    ref_loss = abs(r-y[:, None])
    records, tables = [], []
    for j, sec in enumerate(DURATIONS):
        frame = previous[previous.seconds==sec] if reuse else curves(p, y, r, t, sec)
        queries = {}
        for name, a in actions.items():
            d = abs(a[:, j]-y)-ref_loss[:, j]
            queries[name] = (d.mean(), d[high].mean())
        report = oracle(frame, queries)
        report.insert(0, "seconds", sec)
        tables.append(frame)
        records.append(report)
        print(cat, sec, report[(report.target=="P2")][["rival","budget","d_tail","relaxed",
                                                        "minus_relaxed"]].round(5).to_string(index=False))
    pd.concat(records).to_csv(dest/f"oracle_{tag}.csv", index=False, float_format="%.12g")
    if not reuse:
        pd.concat(tables).to_csv(curve_file, index=False, float_format="%.12g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=list(THRESHOLDS)+["ceed"], nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--reuse-curves", action="store_true")
    args = ap.parse_args()
    for cat in args.catalogues:
        run(cat, args.root/(cat+("_local" if args.local else "")), args.dest,
            args.local, args.extra, args.reuse_curves)
