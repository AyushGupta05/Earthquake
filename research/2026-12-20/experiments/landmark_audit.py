"""P21 evaluation with independent waveform truncation, matched readouts and clipping."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.coverage_audit import study_sample, load
from experiments.decision import CUTOFF
from experiments.landmark import learn,audit_menu,PRICES
from experiments.ledger import context,record
from experiments.probe import design
from experiments.projection import UniformBins
from experiments.replay import DURATIONS


def score(tag,ctx,pts,stage,folder,dest):
    suffix = "" if stage=="archive" else "_"+stage
    r = pts["mix"]
    t = CUTOFF[tag]
    scores = []
    for name,a in pts.items():
        if name=="mix":
            continue
        if a.shape!=r.shape or not np.isfinite(a).all():
            raise ValueError("Invalid predictions")
        if name.startswith(("P21_up","P21_two")):
            if any(((r>=u)!=(a>=u)).any() for u in (3.95,t-.05,t)):
                raise ArithmeticError("Thresholds changed")
            if name.startswith("P21_up") and (a<r-1.e-10).any():
                raise ArithmeticError("Uncertified action")
        for j,sec in enumerate(DURATIONS[:r.shape[1]]):
            row = record(tag,name,sec,a[:,j],r[:,j],ctx)
            if name.startswith("P21_up") and row["tail_harmed"]:
                raise ArithmeticError("Observed protected high-record harm")
            scores.append(row)
    df = pd.DataFrame(scores)
    df.to_csv(dest/("ledger_"+tag+"_landmark"+suffix+".csv"),index=False,float_format="%.16g")
    np.savez(folder/("landmark"+suffix+".npz"),**pts)
    print(tag,stage,df.groupby("method").agg(success=("point_pass","sum"),
       profiles=("profile_pass","sum"),band=("band_pass","sum"),mean=("d_MAE","mean"),
       worst=("d_MAE","max"),high=("d_tail","mean"),new_false=("new_false","sum"),
       harm=("tail_harmed","sum")).round(6).to_string(),flush=True)


def run(tag,root,dest,stages):
    ctx = context(tag,root)
    t = CUTOFF[tag]
    original,static = study_sample(tag,root,ctx)
    y,fold = ctx["y"],ctx["fold"]
    folder = root/tag
    data = {key:load(tag,root,key,static,len(y),original) for key in stages}
    pts = {key:dict(mix=v[1]) for key,v in data.items()}
    report,menus = [],[]
    for k in range(5):
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,p,r = (z[key] for key in ("ix","weight","p","r"))
        if (fold[tr]==k).any():
            raise ValueError("Overlapping calibration and test rows")
        test = np.flatnonzero(fold==k)
        for j,sec in enumerate(DURATIONS):
            if all(v[1].shape[1]<=j for v in data.values()):
                continue
            f = UniformBins(p[:,j])
            x = design(f,r[:,j],t,original[tr,j],static[tr])
            trained,policy,logs = learn(f,r[:,j],t,x,y[tr],w,ctx["seq"][tr])
            report.extend(dict(catalogue=tag,fold=k,seconds=sec,**v) for v in logs)
            for label,(pool,ref,spec) in data.items():
                if j>=ref.shape[1]:
                    continue
                for start in range(0,len(test),8192):
                    ix = test[start:start+8192]
                    base = ref[ix,j]
                    z = UniformBins(pool(ix,j))
                    design_test = design(z,base,t,spec[ix,j],static[ix])
                    g,_ = trained.predict(z,design_test)
                    actions,small,full = policy.predict(z,g,base,t,menus=True)
                    menus.extend(dict(catalogue=tag,stage=label,fold=k,seconds=sec,**v)
                                 for v in audit_menu(small,full,y[ix],t))
                    for pos,ratio in enumerate(PRICES):
                        actions["P21_fixed"+str(ratio)] = full[:,pos]
                    for name,a in actions.items():
                        if name not in pts[label]:
                            pts[label][name] = np.full_like(ref,np.nan)
                        pts[label][name][ix,j] = a
        print(tag,"landmark",k,flush=True)
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    pd.DataFrame(report).to_csv(dest/("landmark_fit_"+tag+suffix+".csv"),index=False)
    keys = ["catalogue","stage","fold","seconds","policy"]
    agg = {k:"sum" for k in ("n","crossings","worse","better","old","score")}
    table = pd.DataFrame(menus).groupby(keys,as_index=False).agg({**agg,"peak":"max"})
    table.to_csv(dest/("landmark_prices_"+tag+suffix+".csv"),index=False)
    for label,values in pts.items():
        score(tag,ctx,values,label,folder,dest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
