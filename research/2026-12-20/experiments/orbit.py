"""Development diagnostic for rotations, polarity and averaging absolute loss."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.dominance import Dominance
from experiments.metrics import metadata, summarize
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS, median


def orbit_interval(points, t):
    """Largest interval improving on mean orbit loss for all y >= t."""
    z = np.asarray(points, float)
    if z.ndim != 2 or not all(z.shape) or not np.isfinite(z).all() or not np.isfinite(t):
        raise ValueError("Expected a finite matrix of orbit members by record")
    m = z.mean(axis=0)
    return m, np.maximum(m, t+np.abs(z-t).mean(axis=0))


def orbit_action(pooled, points, t, ratio=1/.88, iterations=25):
    """Spend at most the worst-case lower bound on the Jensen gap.

    This comparison is against randomized transformations, not the identity.
    The only distribution-free property concerns the high-label comparator.
    """
    m, top = orbit_interval(points, t)
    law = UniformBins(pooled)
    if m.shape != (law.n,) or iterations < 1:
        raise ValueError("Row counts or solver settings")
    model = Dominance(law, m, t, ratio)
    gap = 2*(np.mean([law.integral(r) for r in points], axis=0)-law.integral(m))
    if np.any(gap < -1.e-10):
        raise ArithmeticError("Negative Jensen gap")
    credit = np.maximum(0., gap)/ratio
    def bound(z):
        return 2*(model.area(z)-model.ur)-(z-m)
    left = np.clip(model.quantile(.5), m, top)
    right = top.copy()
    affordable = bound(right) <= credit
    for _ in range(iterations):
        z = (left+right)*.5
        ok = bound(z) <= credit
        left, right = np.where(ok,z,left), np.where(ok,right,z)
    selected = np.where(affordable, top, left)
    if np.any(bound(selected) > credit+1.e-10):
        raise ArithmeticError("Projected move exceeded its allowance")
    return selected, credit


def audit(folder, cat, head, family, transforms):
    t = THRESHOLDS[cat]
    y, _, ev, seq = metadata(folder,cat)
    p = [np.load(folder/f"{head}_{name}.npy", mmap_mode="r") for name in transforms]
    z = np.stack([median(v) for v in p]).astype(float)
    m = z.mean(0)
    actions = {"identity":z[0], "mean":m, "up_mean":np.minimum(np.maximum(z[0],m),
                                                               np.maximum(z[0],2*t-z[0]))}
    pooled = np.empty_like(m)
    selected, credit = np.empty_like(m), np.empty_like(m)
    for ii in range(0, len(y),8192):
        s = slice(ii,ii+8192)
        q = np.mean([v[s] for v in p], axis=0, dtype=float)
        pooled[s] = median(q)
        for j in range(3):
            selected[s,j], credit[s,j] = orbit_action(q[:,j],z[:,s,j],t)
    actions.update(pooled=pooled, spend=selected, spend_half=.5*(m+selected),
                   up_spend=np.minimum(np.maximum(z[0],selected),np.maximum(z[0],2*t-z[0])))
    rows = []
    high = y>=t
    for j,d in enumerate(DURATIONS):
        ref = z[0,:,j]
        orbit = np.abs(z[:,:,j]-y).mean(0)
        for method,a in actions.items():
            e = np.abs(a[:,j]-y)
            if method in ("mean","spend","spend_half") and (e[high]-orbit[high]>1.e-10).any():
                raise ValueError("Orbit comparison failed")
            rows.append(dict(catalogue=cat,head=head,family=family,seconds=d,method=method,
                             transforms=len(p), d_vs_random=(e-orbit).mean(),
                             high_vs_random=(e-orbit)[high].mean(),credit=credit[:,j].mean(),
                             spread=np.std(z[:,:,j],axis=0).mean(),
                             **summarize(y,ev,seq,t,a[:,j],ref)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", nargs="+", choices=("geofon","chile"))
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    args = ap.parse_args()
    for cat in args.catalogues:
        groups = {"sign":["identity","polarity"]}
        if cat=="geofon":
            groups["C4"] = ["identity","h90","h180","h270"]
        rows = []
        for fam,g in groups.items():
            for head in ("mix","eqdgr","mixdgr"):
                print(cat,fam,head,flush=True)
                rows.append(audit(args.root/cat,cat,head,fam,g))
        table = pd.concat(rows)
        table.to_csv(args.dest/f"orbit_{cat}.csv", index=False, float_format="%.12g")
        print(table[table["head"]=="mix"][["family","seconds","method","d_MAE","d_tail","d_vs_random"]].round(6))
