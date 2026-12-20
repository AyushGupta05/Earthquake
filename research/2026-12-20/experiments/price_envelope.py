"""Allow a separate hindsight price and even randomized rules for every outer fold."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.frontier import lower_hull
from experiments.metrics import metadata
from experiments.projection import UniformBins
from experiments.quantile_path import pieces,combine,nodes,optimum
from experiments.quantile_rule import calibration
from experiments.replay import DURATIONS,median
from experiments.screen import read


def chain(x,y):
    """Reduce a monotone reward path to its lower convex efficient edge."""
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or (np.diff(y)>1.e-10).any():
        raise ValueError("Malformed price curve")
    # A later rule at a smaller cost dominates this point.
    keep=np.flatnonzero(x<np.minimum.accumulate(np.r_[np.inf,x[:0:-1]])[::-1])
    x=x[keep]
    y=y[keep]
    for _ in range(24):
        if len(y)<1024:
            break
        dx,dy=np.diff(x),np.diff(y)
        lower=dy[:-1]*dx[1:]<dy[1:]*dx[:-1]
        if lower.all():
            break
        good=np.r_[True,lower,True]
        x,y=x[good],y[good]
    return reduce_hull(np.r_[0.,x],np.r_[0.,y])


def reduce_hull(x,y):
    idx=lower_hull(x,y)
    return x[idx],y[idx]


def convex_sum(hulls):
    """Minkowski sum by marginal cost per improvement, with fold weights already applied."""
    if not hulls:
        raise ValueError("No fold")
    start=np.sum([[x[0],y[0]] for x,y in hulls],axis=0)
    dx=np.hstack([np.diff(x) for x,_ in hulls])
    dy=np.hstack([np.diff(y) for _,y in hulls])
    if (dx<=0.).any() or (dy>=0.).any():
        raise ValueError("Need efficient hulls")
    rank=np.argsort(dy/dx,kind="stable")
    return np.r_[start[0],start[0]+dx[rank].cumsum()],np.r_[start[1],start[1]+dy[rank].cumsum()]


def run(tag,root,dest):
    t=CUTOFF[tag]
    cat=tag.split("_")[0]
    y,fold,_,_=metadata(root/cat,cat,full=cat!="ceed")
    n=len(y)
    high=int((y>=t).sum())
    pred=read(root/tag)
    targets=pd.read_csv(dest/f"quantile_{tag}_pool.csv")
    records=[]
    paths=[]
    for j,d in enumerate(DURATIONS):
        group=targets[targets.seconds==d].set_index("method")
        curves={p:[] for p in (.5,1.,2.,"union")}
        for f in range(5):
            test=np.flatnonzero(fold==f)
            blocks=[]
            for b in range(0,len(test),8192):
                i=test[b:b+8192]
                r=median(pred["mix"][i,j]).astype(float)
                prob=UniformBins(np.mean([v[i,j] for v in pred.values()],axis=0,dtype=float))
                blocks.append(pieces(calibration(prob,r,t),y[i],t))
            data=combine(blocks)
            del blocks
            # With no high label this fold contributes zero to the high numerator.
            data.large=max(data.large,1)
            for power in (.5,1.,2.):
                x,z=nodes(data,power)
                curves[power].append(chain(x*(data.n/n),z*(data.large/high)))
            union=[curves[k][-1] for k in (.5,1.,2.)]
            curves["union"].append(reduce_hull(*[np.concatenate(vals) for vals in zip(*union)]))
            del data
        for power,hulls in curves.items():
            x,z=convex_sum(hulls)
            paths.append(pd.DataFrame(dict(catalogue=tag,seconds=d,power=power,
                                           d_MAE=x,d_tail=z)))
            for target in ("P11","probability","uniform","reference"):
                limit=0. if target=="reference" else float(group.loc[target,"d_MAE"])
                achieved=0. if target=="reference" else float(group.loc[target,"d_tail"])
                best=optimum(x,z,limit+1.e-11)
                if power==1. and target=="probability" and (not np.isfinite(best) or best>achieved+1.e-8):
                    raise ArithmeticError("Price envelope should contain the fitted probability control")
                # With a piecewise linear hull, invert its strictly decreasing
                # tail coordinate to get the cheapest match to the candidate.
                match=float(np.interp(-achieved,-z,x)) if achieved>=z[-1] else np.nan
                excess=match-limit
                ranges={f"wins_{p}_micro":bool(not np.isfinite(excess) or excess>p*1.e-6+1.e-11)
                        for p in (1,10,50,100,250,500,1000,2000)}
                records.append(dict(catalogue=tag,seconds=d,power=power,method=target,
                    d_MAE=limit,d_tail=achieved,feasible=np.isfinite(best),minimum=x.min(),
                    knots=len(x),best=best,minus_best=achieved-best,
                    advances=not np.isfinite(best) or achieved<best-1.e-11,
                    match_cost=match,cost_to_match=excess,**ranges))
        print(tag,d,"fold-specific price envelopes",flush=True)
    frame=pd.DataFrame(records)
    frame.to_csv(dest/f"price_envelope_{tag}.csv",index=False)
    pd.concat(paths,ignore_index=True).to_csv(dest/f"price_hull_{tag}.csv",index=False)
    print(frame[(frame.method=="P11")&(frame.power==1.)][["seconds","d_MAE","d_tail","best","advances"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    for tag in a.catalogues:
        run(tag,a.root,a.dest)
