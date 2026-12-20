"""P42. Additional comparisons with archive and equal-network pooled median."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.local_direction import snap
from experiments.replay import DURATIONS
from experiments.resolution import adjust,admissible
from experiments.stops_audit import pool_estimate


def scores(tag,ctx,out,pool,stage,dest):
    ref=out["mix"]
    y,high=ctx["y"],ctx["high"]
    stats=[]
    for key,z in out.items():
        if key=="mix":
            continue
        if z.shape!=ref.shape or not np.isfinite(z).all():
            raise ArithmeticError("Missing forecasts")
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            row=record(tag,key,d,z[:,j],ref[:,j],ctx)
            delta=abs(z[:,j]-y)-abs(pool[:,j]-y)
            a,b=delta.mean(),delta[high].mean()
            good=a<=0. and b<0.
            row.update(models=15,d_pool_MAE=a,d_pool_tail=b,pool_pass=good,
                       joint_pass=good and row["point_pass"])
            stats.append(row)
    x=pd.DataFrame(stats)
    x.to_csv(dest/f"ledger_{tag}_resolution{stage}.csv",index=False,float_format="%.16g")
    print(tag,stage,x.groupby("method").agg(passed=("point_pass","sum"),pool=("pool_pass","sum"),
           joint=("joint_pass","sum"),mean=("pct_all","mean"),high=("pct_high","mean"),
           alt_mean=("d_pool_MAE","mean"),alt_high=("d_pool_tail","mean")).round(7).to_string(),
           flush=True)


def run(tag,root,dest,stages):
    if "archive" not in stages or len(stages)!=len(set(stages)):
        raise ValueError("Need original waveforms and unique stages")
    folder=root/tag
    ctx=context(tag,root)
    params=pd.read_csv(dest/f"localdir_{tag}_fit.csv",float_precision="round_trip")
    pars=params[(params.method=="P37_sensor")&(params.side==-1)&(params.catalogue==tag)]
    params=pars.set_index(["fold","seconds"],verify_integrity=True)
    if len(params)!=15:
        raise ValueError("All fold and deadline rules required")
    for stage in stages:
        suffix="" if stage=="archive" else "_"+stage
        pool=pool_estimate(tag,folder,stage,CUTOFF[tag])
        with np.load(folder/f"localdir{suffix}.npz") as data:
            ref,direction,rounded=(data[key] for key in ("mix","P37_sensor","P37_snap"))
        if any(z.shape!=pool.shape or not np.isfinite(z).all() for z in (ref,direction,rounded,pool)):
            raise ValueError("Unaligned input decisions")
        out={"mix":ref}
        for k in range(5):
            ix=np.flatnonzero(ctx["fold"]==k)
            for j,d in enumerate(DURATIONS[:ref.shape[1]]):
                q=params.loc[k,d]
                p=pool[ix,j]
                np.testing.assert_allclose(snap(p,q.grid),rounded[ix,j],atol=1.e-13,rtol=0.)
                decisions=adjust(p,direction[ix,j],q.grid,q["mean"],q.high)
                for key,value in decisions.items():
                    if key not in out:
                        out[key]=np.full_like(pool,np.nan,dtype=float)
                    out[key][ix,j]=value
        save(folder,"resolution"+suffix,**out)
        scores(tag,ctx,out,pool,suffix,dest)
        intervals=[]
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            for key,base in [("pool",pool),("rounded",rounded)]:
                for name,end in [("sensor",direction),("P42",out["P42"])]:
                    result=admissible(ctx["y"],ctx["high"],base[:,j],end[:,j],ref[:,j],pool[:,j])
                    intervals.append(dict(catalogue=tag,seconds=d,start=key,end=name,**result))
        pd.DataFrame(intervals).to_csv(dest/f"resolution_{tag}{suffix}_hindsight.csv",index=False)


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
