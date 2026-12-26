"""P45. Factorized wave and station movements at fixed multipliers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.head_panel import read_heads
from experiments.ledger import context,record
from experiments.local_direction import scale_grid
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.screen import HEADS
from experiments.site_audit import site_codes,free_median
from experiments.site_diffusion import corrections,mapping
from experiments.site_steps import steps
from experiments.stops_audit import pool_estimate


def score(tag,ctx,folder,out,pool,suffix,dest):
    ref,y,high=out["mix"],ctx["y"],ctx["high"]
    rows=[]
    for name,z in out.items():
        if name=="mix":
            continue
        if z.shape!=ref.shape or not np.isfinite(z).all():
            raise ValueError("Invalid predictions")
        for j,d in enumerate(DURATIONS[:z.shape[1]]):
            row=record(tag,name,d,z[:,j],ref[:,j],ctx)
            delta=abs(z[:,j]-y)-abs(pool[:,j]-y)
            a,b=delta.mean(),delta[high].mean()
            passed=a<=0. and b<0.
            row.update(models=3 if name.startswith("P45_three") else 15,
                       d_pool_MAE=a,d_pool_tail=b,pool_pass=passed,
                       joint_pass=passed and row["point_pass"])
            rows.append(row)
    save(folder,"steps"+suffix,**out)
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/f"ledger_{tag}_steps{suffix}.csv",index=False,float_format="%.16g")
    print(tag,suffix,frame.groupby("method").agg(passed=("point_pass","sum"),pool=("pool_pass","sum"),
          joint=("joint_pass","sum"),mean=("pct_all","mean"),high=("pct_high","mean"),
          alt_mean=("d_pool_MAE","mean"),alt_high=("d_pool_tail","mean")).round(7).to_string(),
          flush=True)


def run(tag,root,dest,stages):
    if "archive" not in stages or len(set(stages))!=len(stages):
        raise ValueError("Unique stages including the original predictions required")
    folder=root/tag
    ctx=context(tag,root)
    keys=site_codes(root/tag.split("_")[0],ctx["station"])
    estimates={}
    y=ctx["y"]
    for k in range(5):
        test=np.flatnonzero(ctx["fold"]==k)
        heads,tr,w=read_heads(folder,k,tag.endswith("_local"))
        if np.intersect1d(ctx["seq"][test],ctx["seq"][tr]).size:
            raise ValueError("Overlapping sequences")
        grid=scale_grid(y[tr])
        for j,d in enumerate(DURATIONS):
            pooled=np.mean([heads[name][:,j] for name in HEADS],axis=0,dtype=float)
            for limited,q in ((False,pooled),(True,heads["mix"][:,j])):
                p=UniformBins(q).quantile(.5)
                values,_=corrections(tr,test,keys,w,ctx["ev"],p,y[tr],False)
                station=None
                if not limited:
                    fit=mapping(ctx["station"][tr],w,np.clip(y[tr]-p,-.35,.35))
                    station=fit.predict(ctx["station"][test])[0]
                estimates[k,j,limited]=grid,values,station
        print(tag,"fixed station and direction",k,flush=True)
    for stage in stages:
        suffix="" if stage=="archive" else "_"+stage
        with np.load(folder/f"localdir{suffix}.npz") as data:
            ref,sensor,three=(data[key] for key in ("mix","P37_sensor","P37_three"))
        pool=pool_estimate(tag,folder,stage,CUTOFF[tag])
        free=free_median(folder,suffix)
        np.testing.assert_array_equal(free.astype("f4"),ref)
        out={"mix":ref}
        for k in range(5):
            ids=np.flatnonzero(ctx["fold"]==k)
            for j,d in enumerate(DURATIONS[:ref.shape[1]]):
                for limited,p,movement in ((False,pool,sensor),(True,free,three)):
                    grid,site,station=estimates[k,j,limited]
                    rules=steps(p[ids,j],movement[ids,j],grid,site["site"],site["label"],
                                limited,station)
                    for name,values in rules.items():
                        if name not in out:
                            out[name]=np.full(ref.shape,np.nan)
                        out[name][ids,j]=values
        score(tag,ctx,folder,out,pool,suffix,dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
