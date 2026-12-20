"""Transfer the two fixed decisions to four public nonseismic tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

from experiments.confirm import RHO, SPEND
from experiments.dominance import Dominance
from experiments.guard_audit import cvar_band
from experiments.guarded import apply,solve
from experiments.metrics import jackknife
from experiments.pricing import price, choose
from experiments.projection import UniformBins
from experiments.uci_data import load, FILES

BANKS = [("rf",.75,5), ("extra",.75,5), ("rf",1.,1), ("extra",1.,2), ("rf",.5,20)]
LOW = 3.95


def leaf_forecast(x,y,tr,ids,spec,seed):
    kind, proportion, minimum = spec
    model = RandomForestRegressor if kind=="rf" else ExtraTreesRegressor
    forest = model(n_estimators=64, random_state=seed, max_features=proportion,
                   min_samples_leaf=minimum,n_jobs=2)
    forest.fit(x[tr],y[tr])
    out = np.zeros((len(x),101),float)
    for tree in forest.estimators_:
        leaf = tree.apply(x)
        counts = np.bincount(leaf[tr]*101+ids,minlength=tree.tree_.node_count*101).reshape(-1,101)
        weights = counts/np.maximum(1.,counts.sum(1,keepdims=True))
        out += weights[leaf]/len(forest.estimators_)
    if not np.allclose(out.sum(1),1.):
        raise ValueError("Leaf weights do not sum to one")
    return out


def splits(group, ordered):
    units = np.unique(group)
    if not ordered:
        units = np.random.default_rng(3671).permutation(units)
    tr = np.flatnonzero(np.isin(group,units[:int(.8*len(units))]))
    test = np.flatnonzero(~np.isin(group,units[:int(.8*len(units))]))
    if np.intersect1d(group[tr],group[test]).size or len(tr)+len(test)!=len(group):
        raise ValueError("Group leakage")
    return tr,test


def run(key,folder,ordered):
    x,y,group = load(folder,key)
    tr,test = splits(group,ordered)
    low, high = np.min(y[tr]),np.max(y[tr])
    scale = (high-low)/10.
    if scale<=0:
        raise ValueError("Need a nonconstant target")
    ids = np.rint(10*(y[tr]-low)/scale).astype(int)
    t = np.quantile(y[tr],.95)
    cut = 4.+(t-low)/scale
    def forecast(spec,j):
        return leaf_forecast(x,y,tr,ids,spec,86489+31*j)
    first = forecast(BANKS[0],0)
    base = UniformBins(first,LOW).quantile(.5)
    pool = first.copy()
    for j,spec in enumerate(BANKS[1:],1):
        pool += forecast(spec,j)
    pool /= 5.
    homogeneous = first[test].copy()
    for j in range(5,9):
        homogeneous += forecast(BANKS[0],j)[test]
    homogeneous /= 5.
    w = np.ones(len(tr))
    m = Dominance(UniformBins(pool[tr],LOW),base[tr],cut,RHO)
    k,_,_ = price(m,w,SPEND)
    sol = solve(m,w,k)
    if max(sol.worst,sol.cost)>1.e-11:
        raise ArithmeticError("Model constraint failed")
    r = base[test]
    f = UniformBins(pool[test],LOW)
    rule = Dominance(f,r,cut,RHO)
    plain = Dominance(f,r,cut,1.)
    q0 = .5*(1.+k*plain.mass)
    q = np.where(q0<=plain.cut,q0,plain.cut+(q0-plain.cut)/(1+k))
    med = f.quantile(.5)
    out = dict(reference=r, homogeneous=UniformBins(homogeneous,LOW).quantile(.5),
               pool=med, protected_pool=choose(plain,0.), half=0.5*(r+med),
               weighted=f.quantile(q), protected_weighted=choose(plain,k),
               zero_price=choose(rule,0.), P2=choose(rule,k), P3=apply(rule,sol))
    target = y[test]
    tail = target>=t
    err0 = np.abs((r-4.)*scale+low-target)
    rows = []
    for name, value in out.items():
        err = np.abs((value-4.)*scale+low-target)
        d = err-err0
        if name in ("P2","P3") and (d[tail]>1.e-8).any():
            raise ValueError("High-label protection failure")
        ci = jackknife(d,group[test])
        rows.append(dict(dataset=key,split="time" if ordered else "random", method=name,
                         threshold=t,n_train=len(tr),n_test=len(test),n_high=int(tail.sum()),
                         n_units=len(np.unique(group[test])),price=k, MAE=err.mean(), d_MAE=d.mean(),
                         tail_MAE=err[tail].mean() if tail.any() else np.nan,
                         d_tail=d[tail].mean() if tail.any() else np.nan,
                         harmed_high=(d[tail]>1.e-8).sum(),helped_high=(d[tail]<-1.e-8).sum(),
                         mean_lower=ci["lower"],mean_upper=ci["upper"],fallback=sol.fallback,
                         band_gap=sol.gap, **cvar_band(err,err0)))
    print(key,ordered,"test",len(test),"tail",tail.sum(),"price",k,flush=True)
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/uci"))
    p.add_argument("--dest",type=Path,default=Path("results/transfer.csv"))
    args=p.parse_args()
    frames=[]
    for key in FILES:
        for chronological in ([False] if key=="abalone" else [True,False]):
            frames.append(run(key,args.root,chronological))
    z=pd.concat(frames)
    z.to_csv(args.dest,index=False,float_format="%.12g")
    print(z[z.method.isin(["P2","P3"])][["dataset","split","method","d_MAE","d_tail","worst_d_CVaR"]])
