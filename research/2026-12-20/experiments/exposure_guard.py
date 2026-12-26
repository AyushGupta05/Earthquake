"""P14 calibration on training panels and disjoint auxiliary labels where possible."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.exposure_policy import features,Problem,worst_mean,minimum_ratio
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.ordered_budget import subset
from experiments.ordered_budget_audit import split
from experiments.paired import infer
from experiments.projection import UniformBins
from experiments.quantile_rule import Calibration,calibration
from experiments.replay import DURATIONS,median
from experiments.screen import read
from experiments.training_panel import stratify


MODELS={"P14":{},"rows":{"kind":"row"},"endpoints":{"kind":"endpoints"},
        "common":{"common":True},"no_margin":{"margin":0.}}


def index_sizes(event,fold):
    observed,count=np.unique(event,return_counts=True)
    size=np.bincount(event)
    if not np.array_equal(size[observed],count):
        raise ValueError("Inconsistent event counts")
    # Counts for each training event come only from that event's fold.
    mapping=np.full(len(size),-1)
    mapping[event]=fold
    if not np.array_equal(mapping[event],fold):
        raise ValueError("Events span folds")
    return size[event]


def test_input(heads,r,ids,j,t):
    n=len(ids)
    f=None
    at=np.empty(n)
    for start in range(0,n,8192):
        i=slice(start,start+8192)
        rows=ids[i]
        p=UniformBins(np.mean([v[rows,j] for v in heads.values()],axis=0,dtype=float))
        at[i]=p.prob(r[rows,j])
        c=calibration(p,r[rows,j],t)
        if f is None:
            f=Calibration(np.empty(n),np.empty(n),np.empty((n,len(c.prices))),c.prices,
                          np.empty(n),np.empty(n),r[ids,j],c.rho)
        for k in ("score","free","sizes","credit","cap"):
            getattr(f,k)[i]=getattr(c,k)
    return f,at


def movement(c,rule):
    return np.minimum(c.cap-c.reference,rule.movement(c.score,c.free,c.sizes))


def assess(y,r,d,u,group,bucket,t,w,n):
    """Diagnostic with realized labels for an already frozen gate."""
    z=abs(y-r-u)-abs(y-r)
    val=profile(y,r,r+u,t,n,w)
    keep=d>0.
    if keep.any():
        q=Problem(r,d,y,n,group,bucket,t,w)
        den=q.den
        # Gates share the same multiplier among observations in each cell.
        g=np.zeros(q.groups)
        g[group[keep]]=u[keep]/d[keep]
        np.testing.assert_allclose(d*g[group],u,atol=1.e-10,rtol=0.)
        actual=q.gains(g)
        rate=minimum_ratio(q.size,actual,den)
    else:
        rate=1.
    return dict(worst_test=val["worst_all"],mean_test=np.average(z,weights=w),
                ratio_test=rate,keep_test=np.sum(w*u)/np.sum(w*d) if keep.any() else 1.)


def profile(y,r,a,t,n,weight=None):
    result={}
    for endpoint,take in (("all",np.ones(len(y),bool)),("high",y>=t)):
        if not take.any():
            continue
        w=np.ones(len(y)) if weight is None else weight
        idx=n[take]
        den=np.bincount(idx,weights=w[take])
        loss=abs(a[take]-y[take])-abs(r[take]-y[take])
        total=np.bincount(idx,weights=w[take]*loss)
        grid=np.flatnonzero(den>0)
        b,m=total[grid],den[grid]
        worst,_=worst_mean(grid,b,m)
        extreme,_=worst_mean(grid,b,m,"endpoints")
        result.update({f"worst_{endpoint}":worst,f"edge_{endpoint}":extreme,
                       f"event_{endpoint}":(b/grid).sum()/(m/grid).sum()})
    return result


def fit_train(c,at,y,t,n,w,modes):
    rule,_,_=c.solve(w)
    g,b=features(at,c.score)
    move=movement(c,rule)
    q=Problem(c.reference,move,y,n,g,b,t,w)
    plans={k:q.solve(**MODELS[k]) for k in modes}
    return rule,plans


def run(tag,root,dest):
    src=tag.split("_")[0]
    folder=root/tag
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    size=index_sizes(ev,fold)
    t=CUTOFF[tag]
    heads=read(folder)
    ref=median(heads["mix"]).astype(float)
    out,notes,tables={},[],[]
    separate=all(np.unique(seq[fold==k]).size>=2 for k in range(5))
    for f in range(5):
        test=np.flatnonzero(fold==f)
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            tr,w,prob,r=(z[k] for k in ("ix","weight","p","r"))
            if (fold[tr]==f).any():
                raise ArithmeticError("Training panel leakage")
        halves=[]
        for part,(ca,te) in enumerate(split(seq[test],f) if separate else ()):
            ix,weight=stratify(ca,y[test[ca]],t,24000,10911+10*f+part)
            halves.append((ix,weight,te))
        for j,sec in enumerate(DURATIONS):
            def apply_rule(cal,at_cal,train,weight,evals,at_eval,ix,part):
                modes=MODELS if part<0 else ["P14"]
                rule,plans=fit_train(cal,at_cal,y[train],t,size[train],weight,modes)
                g,b=features(at_eval,evals.score)
                d=movement(evals,rule)
                prefix="split_" if part>=0 else ""
                def record(key,a):
                    k=prefix+key
                    if k not in out:
                        out[k]=np.full_like(ref,np.nan)
                    if np.isfinite(out[k][ix,j]).any():
                        raise ValueError("Repeated evaluation rows")
                    out[k][ix,j]=a
                record("P11",evals.reference+d)
                for k,plan in plans.items():
                    retained=d*plan.gate[g]
                    record(k,evals.reference+retained)
                    info=assess(y[ix],evals.reference,d,retained,g,b,t,np.ones(len(ix)),size[ix])
                    key=dict(catalogue=tag,fold=f,seconds=sec,method=prefix+k,part=part)
                    notes.append(dict(**key,**info,retention=plan.retention,retained=plan.mean_retention,
                                      objective=plan.objective,upper=plan.upper,steps=plan.rounds,
                                      constraints=plan.constraints,residual=plan.residual,
                                      active=(plan.gate>1.e-8).sum(),abstain=not np.any(plan.gate>1.e-8)))
                    tables.append(dict(**key,gate=plan.gate.tolist(),threshold=rule.threshold.tolist(),
                                       tie=rule.tie.tolist()))
            c,at=test_input(heads,ref,test,j,t)
            p=UniformBins(prob[:,j])
            apply_rule(calibration(p,r[:,j],t),p.prob(r[:,j]),tr,w,c,at,test,-1)
            for part,(ix,weight,te) in enumerate(halves):
                apply_rule(subset(c,ix),at[ix],test[ix],weight,subset(c,te),at[te],test[te],part)
            del c,at
        print(tag,"exposure gate complete",f,flush=True)
    with np.load(folder/"order_budget.npz") as z:
        for name in ("P11","split_P11"):
            if name in out:
                np.testing.assert_allclose(out[name],z[name],atol=1.e-8,rtol=0.)
    rows=[]
    for method,a in out.items():
        if (not np.isfinite(a).all() or (a<ref-1.e-12).any()
                or any(((a>=v)!=(ref>=v)).any() for v in (3.95,t-.05,t))):
            raise ArithmeticError("Incomplete evaluation or change of decision")
        base=out["split_P11" if method.startswith("split_") else "P11"]
        if (a>base+1.e-12).any():
            raise ArithmeticError("Exceeded proposed movement")
        for j,sec in enumerate(DURATIONS):
            summary=summarize(y,ev,seq,t,a[:,j],ref[:,j])
            risk=cvar_band(abs(y-a[:,j]),abs(y-ref[:,j]))
            prob=profile(y,ref[:,j],a[:,j],t,size)
            if abs(summary["d_event_tail"]-prob["event_high"])>1.e-9:
                raise ValueError("Inconsistent event weights")
            den=(base[:,j]-ref[:,j]).sum()
            den_t=(base[y>=t,j]-ref[y>=t,j]).sum()
            rows.append(dict(catalogue=tag,seconds=sec,method=method,**summary,**risk,**prob,
                           kept_all=(a[:,j]-ref[:,j]).sum()/den if den>0. else 1.,
                           kept_high=(a[y>=t,j]-ref[y>=t,j]).sum()/den_t if den_t>0. else 1.,
                           point_pass=summary["d_MAE"]<=0. and summary["d_tail"]<0.,
                           exposure_pass=prob["worst_all"]<=0. and prob["worst_high"]<0.))
    np.savez(folder/"exposure_gate.npz",**out)
    z=pd.DataFrame(rows)
    z.to_csv(dest/f"exposure_gate_{tag}.csv",index=False)
    pd.DataFrame(notes).to_csv(dest/f"exposure_proofs_{tag}.csv",index=False)
    (dest/f"exposure_rules_{tag}.json").write_text(json.dumps(tables,allow_nan=False))
    with np.load(root/src/"meta.npz") as m:
        intervals,_=infer(tag,y,t,fold,ev,seq,m["station"],{"mix":ref,**out},("P14","split_P14"))
    intervals.to_csv(dest/f"paired_exposure_gate_{tag}.csv",index=False)
    print(z.groupby("method").agg(worst=("d_MAE","max"),all_weights=("worst_all","max"),
                    passed=("point_pass","sum"),joint=("exposure_pass","sum"),saved=("kept_high","mean")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    for tag in args.tags:
        run(tag,args.root,args.dest)
