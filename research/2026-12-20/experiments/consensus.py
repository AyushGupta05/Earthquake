"""Fixed development-selected P5 and controls. Only frozen predictions enter the vote."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize
from experiments.replay import THRESHOLDS, DURATIONS
from experiments.stress import both_preserved


def combine(reference, free, guarded, anchored, t):
    """Anything beyond the free-head action needs both alternative decisions to agree."""
    r = np.asarray(reference)
    cap = np.maximum(r, 2*t-r)
    for v in (free, guarded, anchored):
        if (v.shape!=r.shape or not np.isfinite(v).all() or not np.isfinite(r).all()
                or (v<r).any() or (v>cap).any() or ((v>=3.95)!=(r>=3.95)).any()):
            raise ValueError("Invalid member action")
    return np.maximum(free,np.minimum(guarded,anchored))


def portfolio(folder,t,local=False):
    with np.load(folder/(f"actions_m{t}.npz" if local else "actions2.npz")) as v:
        r, p2 = v["mix"], v["P2"]
    p3 = np.load(folder/"P3.npy")
    with np.load(folder/"anchor_actions.npz") as v:
        p4 = v["anchored_0.25"]
    with np.load(folder/"sign_actions.npz") as v:
        free = v["free_no_price"]
    p5 = combine(r,free,p3,p4,t)
    return dict(mix=r,free_no_price=free,P2=p2,P3=p3,P4=p4,P5=p5,
                P5_margin_both=both_preserved(r,p5,t),
                agreement_only=np.minimum(p3,p4),
                free_plus_P3=np.maximum(free,p3),free_plus_P4=np.maximum(free,p4),
                two_of_three=np.median(np.stack([free,p3,p4]),axis=0),
                half_free_agreement=.5*(free+np.minimum(p3,p4)),
                half_free_floor=np.maximum(.5*(free+r),np.minimum(p3,p4)))


def run(cat,root,dest):
    source = cat.split("_")[0]
    y,fold,ev,group = metadata(root/source,source,full=source!="ceed")
    folder = root/cat
    t = 5 if source=="ceed" else THRESHOLDS[source]
    out = portfolio(folder,t,cat.endswith("_local"))
    ref = out["mix"]
    tail = y>=t
    rows = []
    for method,v in out.items():
        for j,sec in enumerate(DURATIONS):
            x,r = v[:,j],ref[:,j]
            metrics = summarize(y,ev,group,t,x,r)
            if metrics["tail_harmed"] or metrics["alert_flips"]:
                raise ValueError("Tail or historical alert protection failed")
            new = (x>=t)&(r<t)
            near = (y>=t-1)&(y<t)
            e,e0 = abs(x-y),abs(r-y)
            rows.append(dict(catalogue=cat,method=method,seconds=sec,T=t,**metrics,
                             d_MAE_near=(e[near]-e0[near]).mean(),
                             new_true_crossings=(tail&new).sum(),new_false_crossings=(~tail&new).sum(),
                             initial_slope=np.mean(np.where(y>r,r-x,x-r)), **cvar_band(e,e0)))
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/f"consensus_{cat}.csv",index=False,float_format="%.12g")
    np.save(folder/"P5.npy",out["P5"])
    print(cat,frame[frame.method=="P5"][["seconds","d_MAE","d_tail","worst_d_CVaR",
                                            "new_false_crossings","new_true_crossings"]].to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=list(THRESHOLDS)+["geofon_local","ceed_local"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    for cat in args.catalogues:
        run(cat,args.root,args.dest)
