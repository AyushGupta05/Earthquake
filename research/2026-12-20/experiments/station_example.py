"""Run a research prediction from a single crop or benchmark CPU inference.

Use a prepared cache only to construct examples. The Station itself accepts
just a prefix, conversion factors, the station vector and the duration.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from experiments.decision import CUTOFF
from experiments.prefix_check import provider
from experiments.replay import DURATIONS
from experiments.station import Station,Rules
from experiments.station_export import raw_features


def examples(src,study,root):
    folder=root/src
    if src=="ceed":
        x=np.load(folder/"prefix.npy",mmap_mode="r")
        def load(ix,sec):
            return x[ix,:,:100*sec].copy()
    else:
        load=provider(folder,src,study,False)
    sta=raw_features(folder).numpy()
    with np.load(folder/"meta.npz") as z:
        fold=z["fold"]
        unit=z["phys_factor"].astype("f4") if "phys_factor" in z else np.ones((len(fold),3),"f4")
    def one(i,sec):
        return load(np.array([i]),sec)[0],unit[i],sta[i],sec
    return fold,one


def run(a):
    root,dest,tag=a.root,a.dest,a.catalogue
    src=tag.split("_")[0]
    folder=root/tag
    fold,one=examples(src,a.study,root)
    if a.row is not None and not 0<=a.row<len(fold):
        raise ValueError("Unavailable row")
    weights=root if tag.endswith("_local") else a.weights
    def model(k):
        return Station(Rules(dest/f"station_{tag}.json",tag,k),a.study,weights)
    if a.row is not None:
        if a.seconds is None:
            raise ValueError("Select one deadline with --seconds")
        m=model(int(fold[a.row]))
        print(json.dumps(m.forecast(*one(a.row,a.seconds)),indent=2,allow_nan=False))
        return
    rng=np.random.default_rng(93073)
    if tag.endswith("_local"):
        from experiments.screen import read
        from experiments.replay import median
        reference=median(read(folder,["mix"])["mix"]).astype(float)
        with np.load(folder/"quantile_pool.npz") as z, np.load(folder/"order_budget.npz") as z2:
            targets=dict(mix=reference,P3=np.load(folder/"P3.npy"),P11=z["P11"],P13=z2["P13"])
    else:
        with np.load(folder/"check_prefix_extended.npz") as z:
            targets={k:z[k] for k in ("mix","P3")}
        targets.update(P11=np.load(folder/"strict_prefix_quantile_pool.npy"),
                       P13=np.load(folder/"strict_prefix_P13.npy"))
    records=[]
    for k in range(5):
        start=perf_counter_ns()
        m=model(k)
        load_ms=(perf_counter_ns()-start)*1.e-6
        ids=rng.choice(np.flatnonzero(fold==k),size=a.samples,replace=False)
        for j,sec in enumerate(DURATIONS):
            m.forecast(*one(ids[0],sec))
            for ix in ids:
                sample=one(ix,sec)
                start=perf_counter_ns()
                preds=m.forecast(*sample)
                elapsed=(perf_counter_ns()-start)*1.e-6
                deltas={"abs_"+name:abs(v[ix,j]-preds[name]) for name,v in targets.items()}
                if max(deltas.values())>.01:
                    raise ArithmeticError(f"Single-record and batch disagreement {k,ix,sec,deltas}")
                records.append(dict(catalogue=tag,fold=k,seconds=sec,row=ix,load_ms=load_ms,
                                  elapsed_ms=elapsed,**deltas))
    frame=pd.DataFrame(records)
    frame.to_csv(dest/f"station_timing_{tag}.csv",index=False)
    print(frame.groupby("seconds").agg(count=("row","size"),median=("elapsed_ms","median"),
                p95=("elapsed_ms",lambda v:np.quantile(v,.95)),max_mix=("abs_mix","max"),
                max_P11=("abs_P11","max"),max_P13=("abs_P13","max")).round(6))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("weights",type=Path,help="Archived root. For local fits, the --root directory is used.")
    p.add_argument("catalogue",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--row",type=int)
    p.add_argument("--seconds",type=int,choices=DURATIONS)
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args)
