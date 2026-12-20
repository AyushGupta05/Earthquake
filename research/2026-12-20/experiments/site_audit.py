"""P43. Distil a reversible group correction into known station offsets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.head_panel import read_heads
from experiments.ledger import context,record
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.resolution import adjust
from experiments.screen import HEADS
from experiments.site_diffusion import corrections,gap,reversible,variants
from experiments.stops_audit import pool_estimate


def site_codes(folder,station):
    with np.load(folder/"meta.npz") as z:
        np.testing.assert_array_equal(station,z["station"])
        family=np.unique(z["family"],return_inverse=True)[1]
        static=z["static"]
        if "sta_lat" in z:
            static=np.column_stack((static,z["sta_lat"],z["sta_lon"]))
    if not np.isfinite(static).all():
        raise ValueError("Nonfinite site information")
    metadata=np.unique(static,axis=0,return_inverse=True)[1]
    return {"site":station*(int(family.max())+1)+family,"instrument":station,"metadata":metadata}


def analyze(ctx,p,delta,kind):
    """For evaluation only. This function does not return any row predictions."""
    ev,y=ctx["ev"],ctx["y"]
    _,ids=np.unique(ev,return_inverse=True)
    mass=np.ones(len(ev))
    for variant,d in (("distilled",delta),("multistation",reversible(ev,p,mass))):
        a=p+.25*d
        count,worst,translation=gap(ev,a,p)
        observed=np.bincount(ids,weights=abs(a-y)-abs(p-y))/count
        if np.max(observed-worst)>2.e-8 or (variant=="multistation" and worst.max()>2.e-8):
            raise ArithmeticError("Incorrect event dominance audit")
        for label,use in (("all",count>0),("one",count==1),("2-9",(count>=2)&(count<10)),
                          ("10-99",(count>=10)&(count<100)),("100+",count>=100)):
            if not use.any():
                continue
            def weighted(x):
                return np.average(x[use],weights=count[use])
            yield dict(kind=kind,stratum=label,origin=variant,events=use.sum(),
                       records=count[use].sum(),max_universal=worst[use].max(),
                       worst=weighted(worst),translation=weighted(translation),
                       observed=weighted(observed),hurt_events=(observed[use]>1.e-10).sum(),
                       transfer=weighted(worst-translation))


def score(tag,ctx,folder,out,pool,stage,dest):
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
            result=a<=0. and b<0.
            row.update(models=3 if name.startswith("P43_three") else 15,
                       d_pool_MAE=a,d_pool_tail=b,pool_pass=result,
                       joint_pass=result and row["point_pass"])
            rows.append(row)
    save(folder,"site"+stage,**out)
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/f"ledger_{tag}_site{stage}.csv",index=False,float_format="%.16g")
    print(tag,stage,frame.groupby("method").agg(passed=("point_pass","sum"),pool=("pool_pass","sum"),
           joint=("joint_pass","sum"),mean=("pct_all","mean"),high=("pct_high","mean"),
           alt_mean=("d_pool_MAE","mean"),alt_high=("d_pool_tail","mean")).round(7).to_string(),
           flush=True)


def free_median(folder,suffix):
    name="mix_identity" if not suffix else "check_mix"+suffix
    x=np.load(folder/(name+".npy"),mmap_mode="r")
    out=np.empty(x.shape[:2])
    for i in range(0,len(x),4096):
        sl=slice(i,i+4096)
        shape=x[sl].shape
        out[sl]=UniformBins(x[sl].reshape(-1,shape[2])).quantile(.5).reshape(shape[:2])
    return out


def run(tag,root,dest,stages):
    if "archive" not in stages or len(set(stages))!=len(stages):
        raise ValueError("Include original waveforms once")
    folder=root/tag
    ctx=context(tag,root)
    keys=site_codes(root/tag.split("_")[0],ctx["station"])
    params=pd.read_csv(dest/f"localdir_{tag}_fit.csv",float_precision="round_trip")
    pars=params[(params.method.isin(["P37_sensor","P37_three"]))&(params.side==-1)&(params.catalogue==tag)]
    pars=pars.set_index(["fold","seconds","method"],verify_integrity=True)
    if len(pars)!=30:
        raise ValueError("All local direction rows required")
    x,models={},[]
    for k in range(5):
        test=np.flatnonzero(ctx["fold"]==k)
        heads,tr,w=read_heads(folder,k,tag.endswith("_local"))
        if np.intersect1d(ctx["seq"][test],ctx["seq"][tr]).size:
            raise ValueError("Overlapping sequences")
        for j,d in enumerate(DURATIONS):
            pooled=np.mean([heads[name][:,j] for name in HEADS],axis=0,dtype=float)
            for key,q in (("P37_sensor",pooled),("P37_three",heads["mix"][:,j])):
                p=UniformBins(q).quantile(.5)
                values,info=corrections(tr,test,keys,w,ctx["ev"],p,ctx["y"][tr],key=="P37_sensor")
                x[k,j,key]=values
                models.append(dict(catalogue=tag,fold=k,seconds=d,method=key,test=len(test),**info))
        print(tag,"site calibration",k,flush=True)
    pd.DataFrame(models).to_csv(dest/f"site_{tag}_fit.csv",index=False)
    checks=[]
    for stage in stages:
        suffix="" if stage=="archive" else "_"+stage
        with np.load(folder/f"localdir{suffix}.npz") as data:
            ref,sensor,three=(data[key] for key in ("mix","P37_sensor","P37_three"))
        with np.load(folder/f"resolution{suffix}.npz") as data:
            np.testing.assert_array_equal(ref,data["mix"])
            verify=data["P42"]
        pool=pool_estimate(tag,folder,stage,CUTOFF[tag])
        free=free_median(folder,suffix)
        np.testing.assert_array_equal(free.astype("f4"),ref)
        out={"mix":ref}
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            for key,pred,proposal,prefix in (("P37_sensor",pool,sensor,"P43"),
                                              ("P37_three",free,three,"P43_three")):
                extra=key=="P37_sensor"
                delta=np.full(len(ref),np.nan)
                for k in range(5):
                    ix=np.flatnonzero(ctx["fold"]==k)
                    par=pars.loc[k,d,key]
                    p=pred[ix,j]
                    step=adjust(p,proposal[ix,j],par.grid,par["mean"],par.high)
                    if extra:
                        np.testing.assert_array_equal(step["P42"],verify[ix,j])
                    val=x[k,j,key]
                    delta[ix]=val["site"]
                    decisions=variants(prefix,step["P42_continuous"],p,par.grid,val,extra)
                    if not extra:
                        decisions.update(P43_three_base=step["P42"],P43_three_cont=step["P42_continuous"],
                                         P43_three_eighth=step["P42_eighth"])
                    for name,result in decisions.items():
                        if name not in out:
                            out[name]=np.full(ref.shape,np.nan)
                        out[name][ix,j]=result
                checks.extend(dict(catalogue=tag,stage=stage,seconds=d,**row)
                              for row in analyze(ctx,pred[:,j],delta,prefix))
            print(tag,stage,"site audit",d,flush=True)
        score(tag,ctx,folder,out,pool,suffix,dest)
    pd.DataFrame(checks).to_csv(dest/f"site_{tag}_events.csv",index=False)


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
