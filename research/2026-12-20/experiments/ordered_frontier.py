"""Hindsight comparisons for P7, including midpoint blends of existing heads."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.frontier import RATIOS, best, wmed
from experiments.metrics import metadata
from experiments.replay import DURATIONS
from experiments.projection import UniformBins
from experiments.screen import read


def midpoint_curves(p,t,base,y,sec):
    j = DURATIONS.index(sec)
    high = y>=t
    acc = {}
    old = abs(base[:,j]-y)
    def add(name,v,s):
        d = np.abs(v-y[s,None])-old[s,None]
        if name not in acc:
            acc[name] = np.zeros((2,len(RATIOS)),float)
        acc[name] += np.stack([d.sum(0),d[high[s]].sum(0)])
    for i in range(0,len(y),8192):
        s = slice(i,i+8192)
        for name,m in p.items():
            f = UniformBins(m[s,j])
            for kind,cut in (("T",t),("M4",3.95),("bin",t-.05)):
                points = wmed(f,cut,RATIOS)
                add(f"{name}_mid_{kind}",.5*(points+base[s,j,None]),s)
                if name in ("static","replica"):
                    add(f"{name}_plain_{kind}",points,s)
    return pd.concat([pd.DataFrame(dict(seconds=sec, family=name, ratio=RATIOS, d_MAE=x/len(y),
                                        d_tail=y0/high.sum())) for name,(x,y0) in acc.items()],ignore_index=True)


def run(cat,root,dest):
    src=cat.split("_")[0]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    t=CUTOFF[cat]
    folder=root/cat
    tag=f"{cat}_m{t}" if cat.endswith("_local") else cat
    legacy=pd.read_csv(dest/f"frontier_{tag}.csv")
    p=read(folder)
    if (folder/"replica.npy").exists():
        p["replica"]=np.load(folder/"replica.npy",mmap_mode="r")
    p["static"]=np.load(root/(src+"_ordered")/"full_static.npy",mmap_mode="r")
    queries=pd.read_csv(dest/f"ordered_{cat}.csv")
    with np.load(folder/"ordered_full.npz") as z:
        r=z["mix"]
    curves,records=[],[]
    for sec in DURATIONS:
        frontier=midpoint_curves(p,t,r,y,sec)
        curves.append(frontier)
        old=legacy[legacy.seconds==sec][["seconds","family","ratio","d_MAE","d_tail"]]
        new=frontier[frontier.family.str.startswith("static_")]
        old_mid=frontier[~frontier.family.str.startswith("static_")]
        direct=old_mid[old_mid.family.str.endswith("_T")]
        combos=pd.concat([old,old_mid],ignore_index=True)
        families={"old_any":combos,"old_mid_T":direct,"old_mid_any":old_mid,
                  "old_original":old,"static_any":new}
        for row in queries[(queries.seconds==sec)&(queries.reference=="mix")].itertuples():
            if row.method not in ["mix","P7","P7_projected","midpoint_w2","P2_static","P6_static"]:
                continue
            budget = 0. if row.method=="mix" else row.d_MAE
            tail = row.d_tail
            for name,table in families.items():
                # The readout and the grid are evaluated in different batches.
                # Permit a rounding tolerance only for matching two recorded curves.
                z=best(table,budget+1.e-11)
                records.append(dict(seconds=sec,target=row.method,rival=name,budget=budget,
                                    d_tail=tail,minimum_cost=table.d_MAE.min(),**z,
                                    minus_relaxed=tail-z["relaxed"]))
        print(cat,sec,"ordered frontier",flush=True)
    pd.concat(curves).to_csv(dest/f"midpoint_curves_{cat}.csv",index=False,float_format="%.12g")
    report=pd.DataFrame(records)
    report.to_csv(dest/f"midpoint_oracle_{cat}.csv",index=False,float_format="%.12g")
    print(report[(report.rival=="old_any")&(report.target=="P7")][
        ["seconds","budget","d_tail","minimum_cost","relaxed","minus_relaxed"]].round(6).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",choices=CUTOFF,nargs="+")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest)
