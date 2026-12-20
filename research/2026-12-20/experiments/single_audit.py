"""Replay the three-network estimator and matched corrections, independently by fold."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.direction_path import build
from experiments.exposure_guard import profile,index_sizes
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.paired import infer
from experiments.probe_audit import assess
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.replay import DURATIONS,median
from experiments.single_probe import learn
from experiments.spectral import NAMES


def panel(folder,f,fold,local):
    with np.load(folder/"pricing"/f"panel{f}.npz") as z:
        ix,w,r=(z[k] for k in ("ix","weight","r"))
        p=z["mix"] if local else np.load(folder/"pricing"/f"mix{f}.npy")
    if (fold[ix]==f).any() or p.shape!=(len(ix),3,101):
        raise ValueError("Invalid training calibration split or grid")
    np.testing.assert_array_equal(median(p),r)
    return ix,w,r,p


def evaluate(tag,t,y,ev,seq,size,out,ref,strict):
    summary,front=[],[]
    for j,d in enumerate(DURATIONS):
        r=ref[:,j]
        primary=out["P16"][:,j]
        key=dict(catalogue=tag,seconds=d,strict=strict)
        value=(np.abs(primary-y)-np.abs(r-y)).mean()
        for name,a in out.items():
            x=a[:,j]
            protected=not name.endswith("_unprotected")
            if protected and ((x<r-1.e-12).any() or (x>ceiling(r,t)+1.e-10).any() or
                    any(((x>=b)!=(r>=b)).any() for b in (3.95,t-.05,t))):
                raise ArithmeticError("Invalid protected direction")
            stats=summarize(y,ev,seq,t,x,r)
            robust=profile(y,r,x,t,size)
            cv=cvar_band(np.abs(x-y),np.abs(r-y))
            summary.append(dict(**key,method=name,**stats,**cv,**robust,
                point_pass=stats["d_MAE"]<=0. and stats["d_tail"]<0.,
                exposure_pass=robust["worst_all"]<=0. and robust["worst_high"]<0.,
                new_true=np.sum((r<t)&(x>=t)&(y>=t)),new_false=np.sum((r<t)&(x>=t)&(y<t))))
            if not protected:
                continue
            path=build(y,r,x,t)
            high=(np.abs(primary[y>=t]-y[y>=t])-np.abs(r[y>=t]-y[y>=t])).mean()
            for tol in (0.,.0001,.0005,.001,.002):
                step,tail=path.match(value+tol)
                front.append(dict(**key,method=name,tolerance=tol,price=value+tol,
                      minimum=path.price.min(),knots=len(path.price),slope=path.right_slope,
                      step=step,feasible=np.isfinite(step),best=tail,P16_tail=high,
                      P16_better=not np.isfinite(tail) or high<tail-1.e-11))
    return pd.DataFrame(summary),pd.DataFrame(front)


def run(tag,root,dest,strict):
    src=tag.split("_")[0]
    folder=root/tag
    local=tag.endswith("_local")
    if strict and local:
        raise ValueError("Local training already crops before preprocessing")
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    t=CUTOFF[tag]
    size=index_sizes(ev,fold)
    with np.load(root/src/"meta.npz") as m:
        station=m["station"]
        static=m["static"]
        if "sta_lat" in m:
            static=np.column_stack((static,m["sta_lat"],m["sta_lon"]))
    spec=np.load(root/src/"spectra.npy",mmap_mode="r")
    if tuple(json.loads((root/src/"spectra.json").read_text()))!=NAMES or spec.shape!=(len(y),3,len(NAMES)):
        raise ValueError("Unexpected spectra")
    mix=np.load(folder/("check_mix_prefix.npy" if strict else "mix_identity.npy"),mmap_mode="r")
    ref=median(mix).astype(float)
    old="check_prefix_extended.npz" if strict else (f"actions_m{t}.npz" if local else "actions.npz")
    with np.load(folder/old) as z:
        np.testing.assert_array_equal(z["mix"],ref)
    out={}
    scores=[]
    for f in range(5):
        tr,w,r,p=panel(folder,f,fold,local)
        test=np.flatnonzero(fold==f)
        for j,d in enumerate(DURATIONS):
            model=learn(UniformBins(p[:,j]),r[:,j].astype(float),t,spec[tr,j],static[tr],y[tr],w)
            for b in range(0,len(test),8192):
                ix=test[b:b+8192]
                current=UniformBins(mix[ix,j])
                pred,width,targets=model.forecast(current,ref[ix,j],spec[ix,j],static[ix])
                for k,v in pred.items():
                    if k not in out:
                        out[k]=np.full_like(ref,np.nan)
                    out[k][ix,j]=v
                for entry in assess(ref[ix,j],y[ix],width,targets):
                    scores.append(dict(catalogue=tag,seconds=d,**entry))
        print(tag,"single strict" if strict else "single",f,flush=True)
    table,path=evaluate(tag,t,y,ev,seq,size,out,ref,strict)
    totals=pd.DataFrame(scores).groupby(["catalogue","seconds","method"],as_index=False).sum(numeric_only=True)
    for key in ("coefficient","probe_mse","absolute_error","bias"):
        totals[key]/=totals.weight
    suffix="_strict" if strict else ""
    suffix=f"{tag}{suffix}"
    np.savez(folder/("single_strict.npz" if strict else "single.npz"),**out)
    table.to_csv(dest/f"single_{suffix}.csv",index=False)
    path.to_csv(dest/f"direction_path_{suffix}.csv",index=False)
    totals.to_csv(dest/f"single_fit_{suffix}.csv",index=False)
    intervals,_=infer(tag,y,t,fold,ev,seq,station,{"mix":ref,**out},
                      ("P16","sign","posterior","raw","squared","absolute","rank"))
    intervals.to_csv(dest/f"paired_single_{suffix}.csv",index=False)
    print(table.groupby("method").agg(passed=("point_pass","sum"),
          joint=("exposure_pass","sum"),worst=("d_MAE","max"),high=("d_tail","mean"),
          harm=("tail_harmed","sum"),band=("worst_d_CVaR","max")).round(6))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--strict",action="store_true")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    with threadpool_limits(limits=1):
        for tag in args.tags:
            run(tag,args.root,args.dest,args.strict)
