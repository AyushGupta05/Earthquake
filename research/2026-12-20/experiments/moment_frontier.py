"""Matched-loss oracles for P8. These hindsight curves never select a forecast."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.frontier import best,wmed,RATIOS
from experiments.metrics import metadata
from experiments.moment_audit import proposal
from experiments.moment_checks import compare
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.stress import both_preserved


def alternatives(p,t,ref,y,sec):
    high = y>=t
    j = DURATIONS.index(sec)
    acc = {}
    def add(name,v,s):
        b = ref[s,j,None]
        d = abs(v-y[s,None])-abs(b-y[s,None])
        if name not in acc:
            acc[name] = np.zeros((3,len(RATIOS)))
        acc[name] += np.stack([d.sum(0),d[high[s]].sum(0),((v>=t-.05)!=(b>=t-.05)).sum(0)])
    for i in range(0,len(y),8192):
        s = slice(i,i+8192)
        r = ref[s,j]
        f = UniformBins(p[s,j])
        d = proposal(f,r,t)[0]
        m = r[:,None]
        for name,cut in (("T",t),("bin",t-.05),("M4",3.95)):
            tilted = wmed(f,cut,RATIOS)
            for frac in (.25,.5,1.):
                a = m+np.maximum(0.,np.minimum(d[:,None],frac*(tilted-m)))
                add(f"same_cap_{name}_{frac}",a,s)
                add(f"both_{name}_{frac}",both_preserved(m,a,t),s)
    rows = []
    for fam,(x,z,flips) in acc.items():
        rows.append(pd.DataFrame(dict(seconds=sec,family=fam,ratio=RATIOS,d_MAE=x/len(y),
                                      d_tail=z/high.sum(),center_changes=flips.astype(int))))
    return pd.concat(rows,ignore_index=True)


def run(cat,root,dest):
    src = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    folder = root/cat
    t = CUTOFF[cat]
    p = np.load(root/(src+"_ordered")/"full_static.npy",mmap_mode="r")
    tag = f"{cat}_m{t}" if cat.endswith("_local") else cat
    legacy = pd.read_csv(dest/f"frontier_{tag}.csv")
    mids = pd.read_csv(dest/f"midpoint_curves_{cat}.csv")
    with np.load(folder/"ordered_full.npz") as a:
        r = a["mix"].astype(float)
    with np.load(folder/"moment_static.npz") as a:
        pts = dict(P8=a["joint"],P8_mean=a["safe_mean"],P8_nominal=a["nominal"])
    pts["P8_margin_both"] = both_preserved(r,pts["P8"],t)
    rows,curves,queries = [],[],[]
    for name,x in pts.items():
        current = compare(y,ev,seq,t,cat,name,x,r,"mix")
        if name=="P8_margin_both" and any(sum(a[k] for k in ("alert_flips","center_changes","tail_harmed"))
                                         or a["new_true_crossings"] or a["new_false_crossings"] for a in current):
            raise ValueError("Protected grid bound failed")
        queries.extend(current)
    summary = pd.DataFrame(queries)
    summary.to_csv(dest/f"moment_margin_{cat}.csv",index=False,float_format="%.12g")
    for sec in DURATIONS:
        direct = alternatives(p,t,r,y,sec)
        curves.append(direct)
        mid = mids[mids.seconds==sec]
        previous = pd.concat([legacy[legacy.seconds==sec],mid[~mid.family.str.startswith("static_")]])
        same_static = mid[mid.family.str.startswith("static_")]
        both = direct[direct.family.str.startswith("both_")]
        same = direct[direct.family.str.startswith("same_cap_")]
        for a in summary[summary.seconds==sec].itertuples():
            for name,table in {"old_any":previous,"static_free":same_static,"same_cap":same,
                               "both":both,"all_static":pd.concat([direct,same_static])}.items():
                b = best(table,a.d_MAE+1.e-11)
                rows.append(dict(catalogue=cat,seconds=sec,target=a.method,budget=a.d_MAE,
                                 d_tail=a.d_tail,rival=name,minimum_cost=table.d_MAE.min(),
                                 **b,minus_relaxed=a.d_tail-b["relaxed"]))
    pd.concat(curves).to_csv(dest/f"moment_curves_{cat}.csv",index=False,float_format="%.12g")
    report = pd.DataFrame(rows)
    report.to_csv(dest/f"moment_oracle_{cat}.csv",index=False,float_format="%.12g")
    print(cat,report.query("target=='P8' & rival in ['same_cap','old_any']")[
         ["seconds","rival","budget","d_tail","minimum_cost","relaxed","minus_relaxed"]].round(6))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    a = ap.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest)
