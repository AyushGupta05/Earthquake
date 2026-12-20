"""Test the calibration budget both in-sample and on a separate sample of sequences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.ordered_budget import decisions,fit_rule,subset,verify
from experiments.paired import infer
from experiments.projection import UniformBins
from experiments.quantile_rule import Calibration,calibration
from experiments.replay import DURATIONS,median
from experiments.screen import read
from experiments.training_panel import stratify


def make_evidence(heads,ref,ids,j,t):
    n=len(ids)
    ans=None
    for first in range(0,n,8192):
        rows=slice(first,first+8192)
        i=ids[rows]
        p=np.mean([v[i,j] for v in heads.values()],axis=0,dtype=float)
        c=calibration(UniformBins(p),ref[i,j],t)
        if ans is None:
            ans=Calibration(np.empty(n),np.empty(n),np.empty((n,len(c.prices))),c.prices,
                            np.empty(n),np.empty(n),ref[ids,j],c.rho)
        for field in ("score","free","sizes","credit","cap"):
            getattr(ans,field)[rows]=getattr(c,field)
    return ans


def split(seq,f):
    groups,num=np.unique(seq,return_inverse=True)
    if len(groups)<2:
        raise ValueError("At least two sequences for independent validation")
    side=np.random.default_rng([36415,f]).permutation(len(groups))%2
    for k in [0,1]:
        tr,te=np.flatnonzero(side[num]==k),np.flatnonzero(side[num]!=k)
        if len(np.intersect1d(seq[tr],seq[te])):
            raise ArithmeticError("Calibration and test share a sequence")
        yield tr,te


def run(tag,root,dest):
    src=tag.split("_")[0]
    folder=root/tag
    t=CUTOFF[tag]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    heads=read(folder)
    ref=median(heads["mix"]).astype(float)
    out={}
    notes=[]
    # Two INSTANCE folds each contain one indivisible sequence. Keep every
    # primary row and omit the optional split comparison for that catalogue.
    separate=all(np.unique(seq[fold==k]).size>=2 for k in range(5))
    if not separate:
        print(tag,"no full split diagnostic, one or more single-sequence folds")
    for f in range(5):
        test=np.flatnonzero(fold==f)
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            tr,w,prob,r=(z[k] for k in ("ix","weight","p","r"))
            if (fold[tr]==f).any():
                raise ArithmeticError("Calibration panel leakage")
        halves=[]
        for index,(ca,te) in enumerate(split(seq[test],f) if separate else ()):
            ix,weight=stratify(ca,y[test[ca]],t,24000,10911+10*f+index)
            halves.append((ix,weight,te))
        for j,sec in enumerate(DURATIONS):
            c=make_evidence(heads,ref,test,j,t)
            def score(method,panel,values,weights,evals,ix,part):
                fit,info=fit_rule(panel,values,weights)
                pred=decisions(evals,fit)
                check=verify(evals,y[ix],fit,pred)
                notes.append(dict(catalogue=tag,fold=f,seconds=sec,mode=method,half=part,**info,**check))
                for k,v in pred.items():
                    key=("split_" if method=="separate" else "")+k
                    if key not in out:
                        out[key]=np.full_like(ref,np.nan)
                    if np.isfinite(out[key][ix,j]).any():
                        raise ArithmeticError("Repeated evaluation record")
                    out[key][ix,j]=v
            score("training",calibration(UniformBins(prob[:,j]),r[:,j],t),y[tr],w,c,test,-1)
            for index,(ix,weight,te) in enumerate(halves):
                score("separate",subset(c,ix),y[test[ix]],weight,subset(c,te),test[te],index)
            del c
        print(tag,"class budget fold",f,flush=True)
    with np.load(folder/"quantile_pool.npz") as z:
        np.testing.assert_allclose(out["P11"],z["P11"],atol=1.e-8,rtol=0.)
    rows=[]
    for name,a in out.items():
        if (not np.isfinite(a).all() or (a<ref).any()
                or any(((a>=v)!=(ref>=v)).any() for v in (3.95,t-.05,t))):
            raise ArithmeticError("Incomplete assessment or threshold changes")
        for j,sec in enumerate(DURATIONS):
            metrics=summarize(y,ev,seq,t,a[:,j],ref[:,j])
            risk=cvar_band(abs(y-a[:,j]),abs(y-ref[:,j]))
            rows.append(dict(catalogue=tag,seconds=sec,method=name,**metrics,**risk,
                point_pass=metrics["d_MAE"]<=0. and metrics["d_tail"]<0.))
    np.savez(folder/"order_budget.npz",**out)
    z=pd.DataFrame(rows)
    z.to_csv(dest/f"order_budget_{tag}.csv",index=False)
    pd.DataFrame(notes).to_csv(dest/f"order_proofs_{tag}.csv",index=False)
    with np.load(root/src/"meta.npz") as meta:
        intervals,_=infer(tag,y,t,fold,ev,seq,meta["station"],{"mix":ref,**out},
                          ("P13","split_P13","split_P11"))
    intervals.to_csv(dest/f"paired_order_budget_{tag}.csv",index=False)
    print(z.groupby("method").agg(worst=("d_MAE","max"),high=("d_tail","mean"),passed=("point_pass","sum")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    for tag in a.catalogues:
        run(tag,a.root,a.dest)
