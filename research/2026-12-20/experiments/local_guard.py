"""Repeat the fixed P3 procedure on the new, strictly cropped fits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.dominance import Dominance
from experiments.guard_audit import cvar_band
from experiments.guarded import apply, solve
from experiments.metrics import metadata, summarize
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.screen import read


def run(cat, folder, data, dest, t):
    y, fold, ev, group = metadata(data, cat, full=(cat!="ceed"))
    tag = f"{cat}_local_m{t}"
    k = pd.read_csv(dest/f"prices_{tag}.csv").pivot(index="fold", columns="seconds", values="price")
    with np.load(folder/f"actions_m{t}.npz") as v:
        pts = {key:v[key] for key in ("mix","pool","P1","P2","free15") if key in v}
    p = read(folder)
    pts["P3"] = pts["P2"].copy()
    rows = []
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            center, ref, w, idx = [z[j] for j in ("p", "r", "weight", "ix")]
        if (fold[idx] == f).any():
            raise ValueError("Outer fold in panel")
        for j, sec in enumerate(DURATIONS):
            rule = Dominance(UniformBins(center[:, j]), ref[:, j], t, RHO)
            sol = solve(rule, w, k.loc[f, sec])
            rows.append(dict(fold=f, seconds=sec, **sol.to_dict()))
            if max(sol.cost, sol.worst) > 1.e-12 or not np.isfinite(sol.gap):
                raise ValueError("Unverified numerical solution")
            if sol.scale==1 and not any(sol.multipliers):
                continue
            ix = np.flatnonzero(fold==f)
            for b in range(0,len(ix),8192):
                ids = ix[b:b+8192]
                cdf = UniformBins(np.mean([v[ids,j] for v in p.values()], axis=0, dtype=float))
                pts["P3"][ids,j] = apply(Dominance(cdf, pts["mix"][ids,j], t, RHO), sol)
    (dest/f"guard_prices_{tag}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    out = []
    for method, a in pts.items():
        for j, sec in enumerate(DURATIONS):
            r = pts["mix"][:,j]
            row = summarize(y,ev,group,t,a[:,j],r)
            if method=="P3" and (row["tail_harmed"] or row["alert_flips"]):
                raise ValueError("Broken protection")
            out.append(dict(catalogue=cat, threshold=t, method=method, seconds=sec, **row,
                            **cvar_band(np.abs(a[:,j]-y), np.abs(r-y))))
    frame = pd.DataFrame(out)
    frame.to_csv(dest/f"guard_{tag}.csv", index=False, float_format="%.12g")
    if t == (5 if cat=="ceed" else 7):
        np.save(folder/"P3.npy",pts["P3"])
    print(tag, frame[frame.method=="P3"][["seconds","d_MAE","d_tail","worst_d_CVaR"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue", choices=["geofon","ceed"])
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    cat = args.catalogue
    for t in ([5,4] if cat=="ceed" else [7]):
        run(cat,args.root/(cat+"_local"),args.root/cat,args.dest,t)
