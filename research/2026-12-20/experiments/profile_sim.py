"""Simulated audits. Full-cohort truths score the auditor only after a draw sequence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.exposure_policy import worst_mean
from experiments.metrics import metadata
from experiments.profile_audit import Audit,DESIGNS,STEPS,design,sharp_bound
from experiments.replay import DURATIONS


BUDGETS=(32,128,512,2048,8192)
LEVELS=(.05,.05/15)


def cohort(y,event,r,a,t):
    move=a-r
    if (np.any(move<0.) or (a[move>0.]>=t).any() or
            not np.isfinite(move).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite protected upward proposal")
    pos=np.maximum(y-r,0.)
    change=np.stack([np.bincount(event,weights=move-2.*np.minimum(move,pos/s))
                     for s in STEPS],axis=1)
    n=np.bincount(event)
    mass=np.bincount(event,weights=move)
    high=np.bincount(event,weights=(y>=t).astype(float))
    if not np.all((high==0.)|(high==n)):
        raise ValueError("Label threshold varies within event")
    use=np.flatnonzero(mass>0.)
    if not len(use):
        raise ValueError("No movement for this audit")
    z=change[use]/mass[use,None]
    np.testing.assert_allclose(z[high[use]>0.],-1.,rtol=0.,atol=1.e-10)
    return n[use],mass[use],z,high[use]>0.


def truth(n,m,z,h,N,H):
    out={0.:dict(d_MAE=0.,worst=0.,d_tail=0.)}
    positive=n[m>0.]
    grid,ix=np.unique(positive,return_inverse=True)
    # Include all unchanged records in empirical MAE. Normalization for the worst
    # profile is recomputed in score() with every size having positive count.
    for j,s in enumerate(STEPS):
        diff=s*m*z[:,j]
        out[s]=dict(d_MAE=diff.sum()/N,d_tail=diff[h].sum()/H,totals=np.bincount(ix,weights=diff),
                    sizes=grid)
    return out


def score(y,ev,r,a,t):
    c,m,z,h=cohort(y,ev,r,a,t)
    table=truth(c,m,z,h,len(y),(y>=t).sum())
    size=np.bincount(ev)
    mass=np.bincount(size,weights=size.astype(float))
    grid=np.flatnonzero(mass>0)
    for s in STEPS:
        v=table[s]
        totals=np.zeros_like(mass)
        totals[v.pop("sizes")]=v.pop("totals")
        v["worst"]=worst_mean(grid,totals[grid],mass[grid])[0]
    return (c,m,z,h),table


def simulate(c,m,z,h,mode,rng):
    audit=Audit(c,m,mode)
    initial=design(audit.size,audit.total,mode)[1]
    upper=sharp_bound(audit.size)
    for prev,budget in zip((0,*BUDGETS[:-1]),BUDGETS):
        ids=audit.draw(budget-prev,rng)
        if len(ids):
            audit.reveal(ids,z[ids],h[ids])
        for alpha in LEVELS:
            yield dict(design=mode,budget=budget,alpha=alpha,step=audit.select(alpha),
                       draws=audit.draws,labels=audit.known.sum(),active=len(c),has_high=audit.witness,
                       initial_ratio=initial,sharp_overhead=upper)


def run(tag,root,dest,reps):
    src=tag.split("_")[0]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    folder=root/tag
    t=CUTOFF[tag]
    f=f"actions_m{t}.npz" if tag.endswith("_local") else "actions.npz"
    with np.load(folder/f) as p:
        ref=p["mix"].astype(float)
    with np.load(folder/"quantile_pool.npz") as p:
        pts=p["P11"]
    events=np.count_nonzero(np.bincount(ev))
    rows=[]
    for j,sec in enumerate(DURATIONS):
        (c,m,z,h),totals=score(y,ev,ref[:,j],pts[:,j],t)
        for mode in DESIGNS:
            if tag.endswith("_local") and mode!="universal":
                continue
            for rep in range(reps):
                rng=np.random.default_rng([710935,rep,sec,*tag.encode()])
                for result in simulate(c,m,z,h,mode,rng):
                    s=result["step"]
                    metrics=totals[s]
                    check=metrics["d_MAE"] if mode=="row_only" else metrics["worst"]
                    rows.append(dict(catalogue=tag,seconds=sec,rep=rep,**result,**metrics,
                                    false_accept=s>0. and (check>1.e-12 or metrics["d_tail"]>=0.),
                                    issued=s>0.,full=s==1.,all_events=events))
        print(tag,"audit",sec,"active",len(c),"all weights",totals[1.]["worst"],flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(root/tag/"audit_trials.csv",index=False)
    summary=df.groupby(["catalogue","seconds","design","alpha","budget"]).agg(
        reps=("rep","size"),events=("all_events","first"),active=("active","first"),
        avg_labels=("labels","mean"),witness=("has_high","mean"),fraction_issued=("issued","mean"),
        full=("full","mean"),avg_step=("step","mean"),false_accepts=("false_accept","sum"),
        d_MAE=("d_MAE","mean"),worst=("worst","mean"),d_tail=("d_tail","mean"),
        overhead=("initial_ratio","first"),sharp_overhead=("sharp_overhead","first")).reset_index()
    summary.to_csv(dest/f"profile_sampling_{tag}.csv",index=False)
    print(summary.query("budget==8192 and alpha==.05").groupby("design").agg(
        steps=("avg_step","mean"),cost=("avg_labels","mean"),wrong=("false_accepts","sum")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--trials",type=int,default=32)
    args=p.parse_args()
    for tag in args.tags:
        run(tag,args.root,args.dest,args.trials)
