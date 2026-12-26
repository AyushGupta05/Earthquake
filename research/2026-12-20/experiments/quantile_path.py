"""Every calibrated allocation at a common price, with an arbitrary fraction at a tie.

Evaluation only, never used for fitting. Losses along a tied movement change
slope at the target, so checking only the two tie endpoints is not exact.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.projection import UniformBins
from experiments.quantile_rule import calibration
from experiments.replay import DURATIONS,median
from experiments.screen import read


@dataclass
class Segments:
    lower_error: np.ndarray
    length: np.ndarray
    high: np.ndarray
    score: np.ndarray
    price: np.ndarray
    at_zero: float
    tail_at_zero: float
    n: int
    large: int


def pieces(ev,y,t):
    a=ev.reference+ev.free
    right=np.cumsum(ev.sizes,axis=1)
    i,k=np.nonzero((ev.score[:,None]>0)&(ev.sizes>0))
    size=ev.sizes[i,k]
    high=y>=t
    gap=abs(a-y)-abs(ev.reference-y)
    if not np.allclose(gap[high],-ev.free[high],atol=1.e-10,rtol=0.):
        raise ValueError("High-label reward identity missing")
    return Segments((a[i]-y[i])+right[i,k]-size,size,high[i],ev.score[i],
                    ev.prices[k],float(gap.sum()),float(gap[high].sum()),len(y),int(high.sum()))


def combine(parts):
    return Segments(*(np.concatenate([getattr(row,k) for row in parts]) for k in
                     ("lower_error","length","high","score","price")),
                    *(sum(getattr(row,k) for row in parts) for k in
                      ("at_zero","tail_at_zero","n","large")))


def nodes(parts,exponent=1.):
    """Return all piecewise-linear knots in order of increasing spend."""
    if parts.large<=0 or not exponent>0:
        raise ValueError("Need nonempty tail and positive exponent")
    base,tail=parts.at_zero/parts.n,parts.tail_at_zero/parts.large
    if not len(parts.length):
        return np.array([base]),np.array([tail])
    e=parts.score**exponent/parts.price
    if (e<=0.).any() or not np.isfinite(e).all():
        raise ValueError("Invalid score to price ratio")
    order=np.argsort(-e,kind="stable")
    starts=np.r_[0,1+np.flatnonzero(np.diff(e[order])!=0)]
    a=parts.lower_error[order]
    step=parts.length[order]
    increment=abs(a+step)-abs(a)
    cost=np.r_[base,base+np.add.reduceat(increment,starts).cumsum()/parts.n]
    reward=np.r_[tail,tail-np.add.reduceat(step*parts.high[order],starts).cumsum()/parts.large]
    cross=np.flatnonzero((a<0)&(a+step>0))
    if len(cross):
        # A tied class moves linearly in its filled fraction. Subtract the
        # exact convexity gap of every crossing from its endpoint chord.
        g=np.searchsorted(starts,cross,side="right")-1
        z=-a[cross]/step[cross]
        reindex=np.lexsort((z,g))
        g,z,cross=g[reindex],z[reindex],cross[reindex]
        left=-a[cross]
        right=step[cross]-left
        borders=np.r_[0,1+np.flatnonzero(np.diff(g)!=0),len(g)]
        width=np.diff(borders)
        s=np.r_[0.,left.cumsum()]
        u=np.r_[0.,right.cumsum()]
        lower=s[1:]-np.repeat(s[borders[:-1]],width)
        upper=np.repeat(u[borders[1:]],width)-u[1:]
        gap=2*((1-z)*lower+z*upper)/parts.n
        inside=cost[g]*(1-z)+cost[g+1]*z-gap
        high_inside=reward[g]*(1-z)+reward[g+1]*z
        # Insert kinks immediately before the corresponding full purchase.
        ix=np.arange(len(g))+g+1
        keep=np.ones(len(cost)+len(g),dtype=bool)
        keep[ix]=False
        x,y=np.empty(len(keep)),np.empty(len(keep))
        x[keep],y[keep]=cost,reward
        x[ix],y[ix]=inside,high_inside
        cost,reward=x,y
    if np.any(np.diff(reward)>1.e-10):
        raise ArithmeticError("Tail loss unexpectedly increased")
    return cost,reward


def optimum(x,y,limit):
    """Rightmost feasible point of a polyline with nonincreasing tail loss."""
    idx=np.flatnonzero(x<=limit)
    if not len(idx):
        return np.nan
    i=idx[-1]
    if i==len(x)-1 or y[i+1]==y[i]:
        return float(y[i])
    amount=(limit-x[i])/(x[i+1]-x[i])
    return float(y[i]+amount*(y[i+1]-y[i]))


def run(tag,root,dest):
    t=CUTOFF[tag]
    cat=tag.split("_")[0]
    y,_,_,_=metadata(root/cat,cat,full=cat!="ceed")
    real=read(root/tag)
    targets=pd.read_csv(dest/f"quantile_{tag}_pool.csv")
    records=[]
    for j,d in enumerate(DURATIONS):
        arrays=[]
        for first in range(0,len(y),8192):
            i=slice(first,first+8192)
            r=median(real["mix"][i,j]).astype(float)
            f=UniformBins(np.mean([z[i,j] for z in real.values()],axis=0,dtype=float))
            arrays.append(pieces(calibration(f,r,t),y[i],t))
        data=combine(arrays)
        del arrays
        group=targets[targets.seconds==d].set_index("method")
        for power in (.5,1.,2.):
            x,z=nodes(data,power)
            np.testing.assert_allclose([x[0],z[0]],group.loc["zero",["d_MAE","d_tail"]].to_numpy(float),
                                       atol=1.e-10,rtol=0.)
            for key in ("P11","probability","uniform","reference"):
                limit=0. if key=="reference" else float(group.loc[key,"d_MAE"])
                actual=0. if key=="reference" else float(group.loc[key,"d_tail"])
                # Tiny tolerance makes this comparison conservative and only
                # compensates for CSV and prefix summation roundoff.
                top=optimum(x,z,limit+1.e-11)
                records.append(dict(catalogue=tag,seconds=d,source="pool",power=power,method=key,
                      d_MAE=limit,d_tail=actual,price_knots=len(x),minimum=x.min(),
                      feasible=np.isfinite(top),hindsight=top,minus_hindsight=actual-top,
                      advances=bool(not np.isfinite(top) or actual<top-1.e-11)))
        del data
        print(tag,d,len(x),"knots",flush=True)
    z=pd.DataFrame(records)
    z.to_csv(dest/f"price_path_{tag}.csv",index=False)
    print(z[(z.method=="P11")&(z.power==1.)][["seconds","d_MAE","d_tail","hindsight","advances"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    for tag in a.catalogues:
        run(tag,a.root,a.dest)
