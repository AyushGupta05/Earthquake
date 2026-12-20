"""Independent seed controls for P11 and P12 using the two smaller Mac models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.local_fit import PRIMARY,EXTRA
from experiments.matched import read_block
from experiments.metrics import metadata
from experiments.moment_checks import compare
from experiments.online import priority
from experiments.online_audit import time_order
from experiments.online_scan import scan
from experiments.projection import UniformBins
from experiments.quantile_rule import calibration
from experiments.replay import median
from experiments.screen import read


def controls(folder,tag,fold,key,order):
    t=CUTOFF[tag]
    out={}
    free=read(folder,["free15"])["free15"]
    mix=read(folder,["mix"])["mix"]
    baseline=median(mix).astype(float)
    out["mix"]=baseline
    out["free15"]=median(free).astype(float)
    blocks=[EXTRA[i:i+3] for i in range(0,len(EXTRA),3)]
    if len(blocks)!=4 or len(set(PRIMARY+EXTRA))!=15:
        raise ValueError("Need 15 different starts")
    for f in range(5):
        test=np.flatnonzero(fold==f)
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            train,w,r=z["ix"],z["weight"],z["r"].astype(float)
            pooled,total=z["p"],z["free15"]
        if (fold[train]==f).any():
            raise ValueError("Outer fold in panel")
        sel=np.r_[test,train]
        first=read_block(folder,f,PRIMARY,sel)
        np.testing.assert_array_equal(median((first[len(test):]/3.).astype("f2")),r)
        sorted_test=order[fold[order]==f]
        local=np.searchsorted(test,sorted_test)
        start=np.r_[True,np.diff(key[sorted_test])!=0]
        def write(name,j,values):
            if name not in out:
                out[name]=np.full_like(baseline,np.nan)
            out[name][test,j]=values

        def estimate(name,j,p,q,rt,rq,sequential=False):
            e=calibration(UniformBins(p),rt,t)
            rule,_,_=e.solve(w)
            e=calibration(UniformBins(q),rq,t)
            requested=np.sum(e.sizes*rule.fraction(e.score),axis=1)
            step=np.clip(rq+e.free+requested,rq,e.cap)
            write(name,j,step)
            if sequential:
                act=scan(e.prices,start,priority(e.score[local]),.25*e.credit[local],
                         e.sizes[local],requested[local])[:,0]
                move=np.empty_like(rq)
                move[local]=act
                write("free15_P12",j,np.clip(rq+e.free+move,rq,e.cap))

        for j in range(3):
            estimate("free15_P11",j,total[:,j],free[test,j],r[:,j],baseline[test,j],True)
            # A stronger reference rather than an equal network count. This
            # decision requires the 15 free fits PLUS 12 non-free ones.
            model=read(folder)
            q=np.mean([v[test,j] for v in model.values()],axis=0,dtype=float)
            estimate("P11_from_free15",j,pooled[:,j],q,median(total[:,j]).astype(float),
                     out["free15"][test,j])
        for i,seeds in enumerate(blocks):
            another=read_block(folder,f,seeds,sel)
            pm=(another/3.).astype("f2")
            for j in range(3):
                write(f"free6_{i}",j,median(((first[:len(test),j]+another[:len(test),j])/6.).astype("f2")))
                estimate(f"free6_P11_{i}",j,pm[len(test):,j],pm[:len(test),j],r[:,j],baseline[test,j])
        print(tag,"matched fold",f,flush=True)
    return out


def run(tag,root,dest,study):
    folder=root/tag
    src=tag.split("_")[0]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    with np.load(root/src/"meta.npz") as z:
        key,order,_=time_order(src,root/src,y,study,fold,z["station"])
    c=controls(folder,tag,fold,key,order)
    for suffix,name in [("pool","P11"),("static","P11_static")]:
        with np.load(folder/f"quantile_{suffix}.npz") as z:
            c[name]=z["P11"]
    with np.load(folder/"online.npz") as z:
        c["P12"]=z["P12"]
    if not all(np.isfinite(v).all() for v in c.values()):
        raise ArithmeticError("Incomplete controls")
    rows=[]
    for name,x in c.items():
        refs=["mix"]
        if name in ("P11","P12","P11_from_free15"):
            refs.append("free15")
        if name in ("P11","P12"):
            refs.append("free15_"+name)
        if name=="P11_static":
            refs.extend(k for k in c if k.startswith("free6"))
        for ref in refs:
            rows+=compare(y,ev,seq,CUTOFF[tag],tag,name,x,c[ref],ref)
    df=pd.DataFrame(rows)
    df["point_pass"]=(df.d_MAE<=0.)&(df.d_tail<0.)
    df.to_csv(dest/f"matched_quantile_{tag}.csv",index=False)
    print(df.query("method in ['P11','P12','P11_from_free15']").groupby(
        ["method","reference"]).agg(passes=("point_pass","sum"),mae=("d_MAE","mean"),
                                      tail=("d_tail","mean")))
    np.savez(folder/"matched_quantile.npz",**c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("catalogues",nargs="+",choices=["geofon_local","ceed_local"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    for name in a.catalogues:
        run(name,a.root,a.dest,a.study)
