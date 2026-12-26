"""P44. Joint worst-case label changes, selection and coverage on held-out forecasts."""
import argparse
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.residual import student
from experiments.residual_audit import predictors
from experiments.revision_core import Revision
from experiments.screen import read
from experiments.severity import Grid
from experiments.stops_audit import pool_estimate


SOURCES = {
    "surplus":["P18"], "tilt":["P19_min"], "gain":["P26"],
    "stops":["P32","P32_open"], "uncross":["P36","P36_binary_mean"],
    "localdir":["P37_sensor"],
    "revision":["P41","P41_zero","P41_end","P41_open","P41_row","P41_split"],
    "resolution":["P42"], "site":["P43","P43_three","P43_three_base"]
}
AGAINST_POOL = {"P36","P36_binary_mean","P32","P41","P41_open","P42","P43","P37_sensor"}
BRACKETS = {"P41","P41_open","P19_min","P36"}
RADII = (0.,.005,.01,.025,.05)


def strict_student(tag,folder,stage,y,fold,baseline,settings,reference,original):
    """Restore the ordinary residual student and verify a sample before changing inputs."""
    t = CUTOFF[tag]
    pars = settings[settings.method=="ordinary"].set_index(["fold","seconds"],verify_integrity=True)
    heads = read(folder)
    pmf = np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r")
    out = np.full(baseline.shape,np.nan)
    for k in range(5):
        test = np.flatnonzero(fold==k)
        with np.load(folder/"pricing"/f"panel{k}.npz") as data:
            tr,w,r,p = (data[key] for key in ("ix","weight","r","p"))
        if (fold[tr]==k).any():
            raise ValueError("Incorrect training partition")
        for j,d in enumerate(DURATIONS[:baseline.shape[1]]):
            config = pars.loc[k,d]
            step = config.step
            if not 0.<=step<=1. or config.protected:
                raise ValueError("Expected the ordinary residual configuration")
            base = r[:,j].astype(float)
            model = student(predictors(UniformBins(p[:,j]),base,t),y[tr],base,w,t,1.,"ordinary")
            def forecast(x,z):
                return z+step*model.predict(predictors(UniformBins(x),z,t))
            check = test[::max(1,len(test)//100)]
            x = np.mean([a[check,j] for a in heads.values()],axis=0,dtype=float)
            np.testing.assert_allclose(forecast(x,reference[check,j]),original[check,j],rtol=0.,atol=1.e-10)
            for start in range(0,len(test),16384):
                rows=test[start:start+16384]
                out[rows,j]=forecast(pmf[rows,j],baseline[rows,j])
    return out


def decisions(tag,folder,dest,stage,y,fold):
    t=CUTOFF[tag]
    name=f"actions_m{t}" if tag.endswith("_local") else "actions"
    with np.load(folder/(name+".npz")) as data:
        pts={k:data[k] for k in ("mix","eqdgr","pool")}
    with np.load(folder/((name if tag.endswith("_local") else "actions2")+".npz")) as data:
        pts["P2"]=data["P2"]
    with np.load(folder/"students.npz") as data:
        pts["ordinary"]=data["ordinary"]
    suffix=""
    if stage!="archive":
        suffix="_"+stage
        ref=pts["mix"]
        with np.load(folder/f"check_{stage}_extended.npz") as data:
            for k in ("mix","P2","eqdgr"):
                pts[k]=data[k].astype(float)
        pts["pool"]=pool_estimate(tag,folder,stage,t)
        config=pd.read_csv(dest/f"student_settings_{tag}.csv")
        pts["ordinary"]=strict_student(tag,folder,stage,y,fold,pts["mix"],config,ref,pts["ordinary"])
    for bank,names in SOURCES.items():
        with np.load(folder/(bank+suffix+".npz")) as data:
            np.testing.assert_array_equal(data["mix"],pts["mix"])
            pts.update({k:data[k] for k in names})
    if any(v.shape!=pts["mix"].shape or len(v)!=len(y) or not np.isfinite(v).all()
           for v in pts.values()):
        raise ValueError("Missing actions")
    return pts


def profile(law,a,r,delta):
    stress=copy(law)
    # This census always contains nominal high events, hence positive eligible
    # mass. Only the interval width changes in the native oracle.
    stress.radius=float(delta)
    if stress.prior<=0. or delta<0. or not np.isfinite(delta):
        raise ValueError("Invalid census or radius")
    z=stress.evaluate(a,r)
    ok=bool(z.value[0]<=0. and z.value[1]<0. and z.value[2]<=0.)
    out=dict(radius=delta,passed=ok)
    for i,key in enumerate(("all","high","peak")):
        sel=z.weights[i]>0.
        count=np.count_nonzero(np.bincount(law.ids[sel]))
        out.update({key:z.value[i],key+"_cutoff":z.cutoff[i],
                    key+"_rows":sel.sum(),key+"_events":count})
    return out


def bracket(seen,query,width=.0005):
    if not seen or 0. not in seen or not 0.<width<.2:
        raise ValueError("Invalid radius grid")
    points=dict(seen)
    def evaluate(r):
        if r not in points:
            points[r]=query(r)
        return points[r]
    passes=lambda x:evaluate(x)["passed"]
    if not passes(0.):
        left,right,state=np.nan,0.,"failed_nominal"
    elif passes(.2):
        left,right,state=.2,np.nan,"passes_at_cap"
    else:
        left,right=0.,.2
        while right-left>width:
            mid=(left+right)*.5
            if passes(mid):
                left=mid
            else:
                right=mid
        state="bracketed"
    check_sorted(points)
    return dict(state=state,lower=left,upper=right,calls=len(points))


def check_sorted(points):
    values=np.array([[p[m] for m in ("all","high","peak")] for _,p in sorted(points.items())])
    if (np.diff(values,axis=0)<-1.e-9).any():
        raise ArithmeticError("Non-nested stress intervals")


def measure(law,a,r,grid,labels,search):
    points={d:profile(law,a,r,d) for d in RADII}
    check_sorted(points)
    if grid is not None:
        _,original=grid.run(abs(a-labels)-abs(r-labels))
        for endpoint in ("all","high","peak"):
            if abs(points[0.][endpoint]-original["worst_"+endpoint])>1.e-9:
                raise ArithmeticError("Nominal severity and joint audit disagree")
    critical=bracket(points,lambda d:profile(law,a,r,d)) if search else None
    return list(points.values()),critical


def run(tag,root,dest,stages):
    src=tag.split("_")[0]
    y,fold,ev,_=metadata(root/src,src,src!="ceed")
    t=CUTOFF[tag]
    n=np.bincount(ev)[ev]
    law=Revision(y,ev,np.ones(len(y)),n,t,0.)
    grid=Grid.make(y,ev,t)
    for stage in stages:
        suffix="" if stage=="archive" else "_"+stage
        pts=decisions(tag,root/tag,dest,stage,y,fold)
        rows,critical=[],[]
        for base in ("mix","pool"):
            for key,x in pts.items():
                if key==base or (base=="pool" and key not in AGAINST_POOL):
                    continue
                for j,d in enumerate(DURATIONS[:x.shape[1]]):
                    info=dict(catalogue=tag,stage=stage,baseline=base,method=key,seconds=d)
                    values,limits=measure(law,x[:,j],pts[base][:,j],grid,y,
                                          base=="mix" and key in BRACKETS)
                    rows.extend(dict(**info,**m) for m in values)
                    if limits:
                        critical.append(dict(**info,**limits))
                print(tag,stage,base,key,"complete",flush=True)
        pd.DataFrame(rows).to_csv(dest/f"joint_{tag}{suffix}.csv",index=False)
        pd.DataFrame(critical).to_csv(dest/f"joint_{tag}{suffix}_radii.csv",index=False)
        del pts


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
