"""Compare P15 with the identical allocation on a range of simpler inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize,event_avg
from experiments.paired import infer
from experiments.probe import design,fit,VIEWS,probe_size,expected,observed
from experiments.projection import UniformBins
from experiments.quantile_rule import (apply,calibration,calibrated_rule,
                                       calibrated_fraction,ceiling)
from experiments.replay import DURATIONS,median
from experiments.screen import read
from experiments.spectral import NAMES


def fit_models(view,r,t,labels,w,spec,sta):
    x=design(view,r,t,spec,sta)
    fitted={}
    for name in VIEWS:
        model=fit(view,r,t,x,labels,w,name)
        revised,_=model.predict(view,x)
        c=calibration(revised,r,t)
        rank,_,_=c.solve(w)
        direct=calibrated_rule(c,w) if name=="P15" else None
        fitted[name]=(model,rank,direct)
    return fitted


def forecast(f,r,t,spec,sta,models):
    """No labels or identities. Outcome checks occur in the caller."""
    x=design(f,r,t,spec,sta)
    d=probe_size(f,r,t)
    targets={"P11":(expected(f,r,d),np.zeros(f.n))}
    predictions={}
    for name,(model,rule,direct) in models.items():
        h,theta=model.predict(f,x)
        targets[name]=expected(h,r,d),theta
        predictions[name]=apply(h,r,t,rule)
        if name=="P15":
            c=calibration(h,r,t)
            pct=calibrated_fraction(c,direct)
            predictions["probability"]=np.minimum(c.cap,r+c.free+np.sum(pct*c.sizes,axis=1))
            predictions["median"]=h.quantile(.5).clip(r,c.cap)
    return predictions,d,targets


def assess(r,y,d,measurements):
    answer=observed(y,r,d)
    z=[]
    for name,(pred,theta) in measurements.items():
        z.append(dict(method=name,weight=d.sum(),coefficient=np.sum(theta*d),rows=len(d),
            frozen=np.sum((abs(theta)>=.5-1.e-8)&(d>0.)),movable=(d>1.e-9).sum(),
            probe_mse=np.sum(d*(answer-pred)**2),absolute_error=np.sum(2.*d*abs(answer-pred)),
            bias=np.sum(2.*d*(answer-pred))))
    return z


def run(tag,root,dest):
    src=tag.split("_")[0]
    folder=root/tag
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    t=CUTOFF[tag]
    with np.load(root/src/"meta.npz") as meta:
        sta=meta["station"]
        static=meta["static"]
        if "sta_lat" in meta:
            static=np.column_stack((static,meta["sta_lat"],meta["sta_lon"]))
    spec=np.load(root/src/"spectra.npy",mmap_mode="r")
    if tuple(json.loads((root/src/"spectra.json").read_text()))!=NAMES or spec.shape!=(len(y),3,len(NAMES)):
        raise ValueError("Wrong waveform summary")
    heads=read(folder)
    ref=median(heads["mix"]).astype(float)
    out={k:np.full_like(ref,np.nan) for k in (*VIEWS,"median","probability")}
    stats=[]
    for k in range(5):
        test=np.flatnonzero(fold==k)
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,prob,r=(z[key] for key in ("ix","weight","p","r"))
        if (fold[tr]==k).any():
            raise ValueError("Panel contains held-out record")
        for j,d in enumerate(DURATIONS):
            models=fit_models(UniformBins(prob[:,j]),r[:,j],t,y[tr],w,
                              spec[tr,j],static[tr])
            for start in range(0,len(test),8192):
                i=test[start:start+8192]
                pool=UniformBins(np.mean([v[i,j] for v in heads.values()],axis=0,dtype=float))
                base=ref[i,j]
                pts,width,targets=forecast(pool,base,t,spec[i,j],static[i],models)
                for name,pred in pts.items():
                    out[name][i,j]=pred
                for entry in assess(base,y[i],width,targets):
                    stats.append(dict(catalogue=tag,fold=k,seconds=d,**entry))
            print(tag,"probe",k,d,flush=True)
    with np.load(folder/"quantile_pool.npz") as z:
        out["P11"]=z["P11"]
    rows=[]
    for method,a in out.items():
        if (not np.isfinite(a).all() or (a<ref-1.e-10).any() or
            (a>ceiling(ref,t)+1.e-9).any() or any(((a>=v)!=(ref>=v)).any()
                                                    for v in (3.95,t-.05,t))):
            raise ArithmeticError("Broken prediction bounds")
        for j,d in enumerate(DURATIONS):
            summary=summarize(y,ev,seq,t,a[:,j],ref[:,j])
            err=np.abs(y-a[:,j])
            initial=np.abs(y-ref[:,j])
            diff=err-initial
            risk=cvar_band(err,initial)
            rows.append(dict(catalogue=tag,method=method,seconds=d,
                             event_all=event_avg(diff,ev),point_pass=summary["d_MAE"]<=0.
                             and summary["d_tail"]<0.,**summary,**risk))
    np.savez(folder/"probe.npz",**out)
    z=pd.DataFrame(rows)
    z.to_csv(dest/f"probe_{tag}.csv",index=False)
    totals=pd.DataFrame(stats).groupby(["catalogue","seconds","method"],as_index=False).sum(numeric_only=True)
    totals.drop(columns=["fold"],inplace=True)
    for k in ("coefficient","probe_mse","absolute_error","bias"):
        totals[k]/=totals.weight
    totals.to_csv(dest/f"probe_fit_{tag}.csv",index=False)
    intervals,_=infer(tag,y,t,fold,ev,seq,sta,{"mix":ref,**out},("P15","raw","posterior","probability"))
    intervals.to_csv(dest/f"paired_probe_{tag}.csv",index=False)
    print(z.groupby("method").agg(passed=("point_pass","sum"),worst=("d_MAE","max"),
          tail=("d_tail","mean"),band=("worst_d_CVaR","max")).round(6))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    with threadpool_limits(limits=1):
        for tag in args.tags:
            run(tag,args.root,args.dest)
