"""P22 audit of six independent fits and their order repairs on earthquake data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.coverage_audit import load,study_sample
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.menu_projection import aggregate,audit,scalar,train
from experiments.probe import design
from experiments.projection import UniformBins
from experiments.replay import DURATIONS


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages):
        raise ValueError("Check waveform stages")
    ctx = context(tag,root)
    t = CUTOFF[tag]
    y,fold,seq = map(ctx.get,("y","fold","seq"))
    folder = root/tag
    original,station = study_sample(tag,root,ctx)
    data = {stage:load(tag,root,stage,station,len(y),original) for stage in stages}
    out = {key:dict(mix=v[1]) for key,v in data.items()}
    rows = []
    for k in range(5):
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,p,r = (z[key] for key in ("ix","weight","p","r"))
        test = np.flatnonzero(fold==k)
        if (fold[tr]==k).any() or np.intersect1d(seq[tr],seq[test]).size:
            raise ValueError("Overlapping groups")
        for j in range(max(v[1].shape[1] for v in data.values())):
            f = UniformBins(p[:,j])
            x = design(f,r[:,j],t,original[tr,j],station[tr])["P15"]
            fit = train(f,x,t,y[tr],w)
            for stage,(pool,ref,spec) in data.items():
                if j>=ref.shape[1]:
                    continue
                for start in range(0,len(test),16384):
                    ix = test[start:start+16384]
                    z = UniformBins(pool(ix,j))
                    b = ref[ix,j]
                    view = design(z,b,t,spec[ix,j],station[ix])["P15"]
                    menus = fit.predict(z,view)
                    points = scalar(menus,b,t)
                    for source,menu in menus.items():
                        rows.extend(dict(catalogue=tag,stage=stage,source=source,
                            fold=k,seconds=DURATIONS[j],**row) for row in audit(menu,y[ix],t))
                    for name,a in points.items():
                        if name not in out[stage]:
                            out[stage][name] = np.full(ref.shape,np.nan)
                        out[stage][name][ix,j] = a
        print(tag,"menu",k,flush=True)
    keys = ["catalogue","stage","source","fold","seconds"]
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    results = aggregate(rows,keys)
    results.to_csv(dest/f"menu_prices_{tag}{suffix}.csv",index=False)
    print(results[results.price=="sum"].groupby(["stage","source","policy"]).agg(
          crossing=("crossings","sum"),worse=("worse","sum"),better=("better","sum"),
          peak=("peak","max")).round(6).to_string())
    for stage,outputs in out.items():
        suffix = "" if stage=="archive" else "_"+stage
        ref = outputs["mix"]
        scores = []
        for name,a in outputs.items():
            if name=="mix":
                continue
            if not np.isfinite(a).all() or a.shape!=ref.shape:
                raise ArithmeticError("Invalid point predictions")
            if name.endswith(("_up","_two")) and any(
                    ((ref>=u)!=(a>=u)).any() for u in (3.95,t-.05,t)):
                raise ArithmeticError("Failure to preserve boundaries")
            if name.endswith("_up") and (a<ref).any():
                raise ArithmeticError("Failure to preserve tail")
            for j in range(a.shape[1]):
                scores.append(record(tag,name,DURATIONS[j],a[:,j],ref[:,j],ctx))
        np.savez(folder/f"menu{suffix}.npz",**outputs)
        frame = pd.DataFrame(scores)
        frame.to_csv(dest/f"ledger_{tag}_menu{suffix}.csv",index=False,float_format="%.16g")
        print(tag,stage,frame.groupby("method").agg(passes=("point_pass","sum"),
              profiles=("profile_pass","sum"),mean=("d_MAE","mean"),
              high=("d_tail","mean")).round(6).to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
