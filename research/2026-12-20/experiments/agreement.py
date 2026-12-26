"""Development screen for conservative changes when shape and amplitude models disagree."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.metrics import metadata
from experiments.projection import UniformBins
from experiments.pricing import guarded_cap
from experiments.replay import THRESHOLDS, DURATIONS, median
from experiments.screen import read, HEADS

# Equal pools of alternative modeling assumptions.
VIEWS = dict(free=(0,1,3), shift=(0,2,4), blind=(0,1,2), dist=(0,3,4), all=(0,1,2,3,4))
SETS = dict(physics=["free","shift"], distance=["blind","dist"],
            agreement=["free","shift","blind","dist"], free=["free"], blind=["blind"],
            all=["all"])


def envelope(views, r, t, price, rho=RHO):
    """Inverse of a pointwise maximum of CDFs is a pointwise minimum of inverses."""
    if rho<1 or np.min(price)<0:
        raise ValueError("Invalid sensitivity or price")
    cut = np.maximum.reduce([v.prob(t) for v in views]).clip(0,1)
    u = np.minimum(rho*cut,1-(1-cut)/rho)
    b = .5*(1+price*(1-u))
    level = np.where(b <= u, b, u+(b-u)/(1+price))
    q = np.maximum(level/rho,1-rho*(1-level)).clip(0,1)
    act = np.minimum.reduce([f.quantile(q) for f in views])
    cap = np.minimum(np.maximum(r,2*t-r),guarded_cap(r))
    return act.clip(r,cap)


def families(p,t,ks):
    members = [p[h].reshape(-1,101) for h in HEADS]
    cdf = {v: UniformBins(np.mean([members[i] for i in ids],axis=0,dtype=float))
           for v,ids in VIEWS.items()}
    r = median(members[0]).astype(float)
    cap = np.minimum(np.maximum(r,2*t-r),guarded_cap(r))
    out = {}
    for family,views in SETS.items():
        f = [cdf[k] for k in views]
        for level in (.44,.47,.50):
            rho = .5/level
            p2 = envelope(f,r,t,ks.ravel(),rho)
            out[f"{family}_{level:.2f}"] = p2
            out[f"{family}_{level:.2f}_half"] = (r+p2)*.5
            if level==.47:
                out[f"{family}_no_price"] = envelope(f,r,t,0.,rho)
                out[f"{family}_clip"] = np.minimum(r+.1,p2)
    # An agreement test on the first move, leaving the original proposal otherwise intact.
    for family in ("physics","distance","agreement"):
        probs = np.maximum.reduce([cdf[v].prob(r) for v in SETS[family]])
        x = out["all_0.44"]
        for level in (.5,.47):
            out[f"{family}_gate_{level}"] = np.where(probs<=level,x,r)
    if any((a<r).any() or (a>cap).any() for a in out.values()):
        raise ValueError("Invalid decision")
    return {k:v.reshape(-1,3) for k,v in out.items()}


def screen(cat, root, dest):
    base = cat.split("_")[0]
    if cat not in ("geofon","geofon_local","chile"):
        raise ValueError("Development only")
    y, fold, _, _ = metadata(root/base,base)
    tag = cat+"_m7" if cat=="geofon_local" else cat
    t = THRESHOLDS[base]
    prices = pd.read_csv(dest/f"prices_{tag}.csv").pivot(index="fold",columns="seconds",values="price").to_numpy()
    p = read(root/cat)
    sums = {}
    for start in range(0,len(y),4096):
        ids = slice(start,start+4096)
        r = median(p["mix"][ids]).astype(float)
        yy = y[ids,None]
        high = y[ids]>=t
        initial = abs(yy-r)
        out = families({h:v[ids] for h,v in p.items()},t,prices[fold[ids]])
        for name, a in out.items():
            d = a-r
            err = abs(yy-a)-initial
            stats = np.stack([err.sum(0),err[high].sum(0),np.where(yy>r,-d,d).sum(0),
                              (err[high]>1.e-7).sum(0),(err[high]<-1.e-7).sum(0),
                              (d>1.e-7).sum(0), ((a>=t)&(r<t)&(yy<t)).sum(0)])
            sums[name] = sums.get(name,0.)+stats
    rows = []
    for name,val in sums.items():
        for j,sec in enumerate(DURATIONS):
            overall,large,slope,harmed,helped,moved,fp = val[:,j]
            rows.append(dict(catalogue=cat,method=name,seconds=sec,d_MAE=overall/len(y),
                             d_tail=large/np.sum(y>=t),initial_slope=slope/len(y),
                             high_harmed=harmed,high_helped=helped,moved=moved,new_fp=fp))
    z = pd.DataFrame(rows)
    z.to_csv(dest/f"agreement_dev_{cat}.csv",index=False,float_format="%.12g")
    print(cat,z[z.seconds==1].nsmallest(5,"d_MAE")[["method","d_MAE","d_tail","initial_slope"]])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    args=ap.parse_args()
    for cat in ("geofon_local","geofon","chile"):
        screen(cat,args.root,args.dest)
