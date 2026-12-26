"""Grouped lower-moment postprocessing with out-of-fold or fitted training predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.guard_audit import cvar_band
from experiments.metrics import jackknife
from experiments.moment_audit import MODES,KNOTS,evidence,predict
from experiments.rank_budget import budget,competitive
from experiments.projection import UniformBins
from experiments.transfer import BANKS,LOW,leaf_forecast,splits
from experiments.uci_data import FILES,load


def train_views(x,y,group,tr,units,low,scale):
    folds = np.random.default_rng(7823).permutation(np.unique(group[tr]))
    pool = np.zeros((len(tr),101))
    r = np.zeros(len(tr))
    covered = np.zeros(len(tr),int)
    for hold in np.array_split(folds,units):
        mask = np.isin(group[tr],hold)
        if not mask.any() or mask.all():
            raise ValueError("Need train and validation groups")
        excluded = tr[mask]
        keep = tr[~mask]
        if np.intersect1d(group[keep],group[excluded]).size:
            raise ValueError("Group leakage")
        ref,post = forecasts(x,y,keep,low,scale)
        r[mask] = ref[excluded]
        pool[mask] = post[excluded]
        covered[mask] += 1
    if (covered!=1).any():
        raise ValueError("Not exactly one held-out forecast per training record")
    return r,pool


def forecasts(x,y,train,low,scale):
    # Preserve original label units for RF impurity computation.
    ids = np.rint(10*(y[train]-low)/scale).astype(int)
    if (ids<0).any() or (ids>100).any():
        raise ValueError("Training labels outside the learned grid")
    pool = np.zeros((len(y),101))
    for j,spec in enumerate(BANKS):
        bank = leaf_forecast(x,y,train,ids,spec,86489+31*j)
        if j==0:
            ref = UniformBins(bank,LOW).quantile(.5)
        pool += bank
    return ref,pool/len(BANKS)


def run(key,folder,ordered):
    x,y,group = load(folder,key)
    tr,te = splits(group,ordered)
    low = np.min(y[tr])
    scale = (np.max(y[tr])-low)/10.
    t = np.quantile(y[tr],.95)
    cut = (t-low)/scale+4.
    labels = (y-low)/scale+4.
    ref,pool = forecasts(x,y,tr,low,scale)
    output = {"reference":ref[te],"pool":UniformBins(pool[te],LOW).quantile(.5)}
    test = UniformBins(pool[te],LOW)
    rows = []
    views = {"fit":(ref[tr],pool[tr]),"crossfit":train_views(x,y,group,tr,5,low,scale)}
    for view,(r,p) in views.items():
        w = np.ones(len(tr))
        models = {}
        for split in (True,False):
            ev = evidence(labels[tr],r,cut,UniformBins(p,LOW),w,split=split,alert=False)
            if split:
                lower,rate = ev.bounds("joint")
                models["P10"] = competitive(budget(KNOTS,lower,ev.mass,.25),rate)
            for mode in MODES:
                if (mode=="no_tail_split")==split:
                    continue
                models[mode] = ev.fit(mode)
        for name,value in predict(test,ref[te],cut,models,alert=False).items():
            output[view+"_"+name] = value
    base = abs((ref[te]-4.)*scale+low-y[te])
    high = y[te]>=t
    for name,value in output.items():
        err = abs((value-4.)*scale+low-y[te])
        delta = err-base
        if name!="pool" and ((delta[high]>1.e-8).any() or ((value>=cut)!=(ref[te]>=cut)).any()):
            raise ValueError("Lost point protection")
        ci = jackknife(delta,group[te])
        rows.append(dict(dataset=key,split="time" if ordered else "random",method=name,
                         threshold=t,n_train=len(tr),n_test=len(te),n_high=int(high.sum()),
                         MAE=err.mean(),tail_MAE=err[high].mean(),d_MAE=delta.mean(),
                         d_tail=delta[high].mean(),harmed_high=(delta[high]>1.e-8).sum(),
                         helped_high=(delta[high]<-1.e-8).sum(),mean_lower=ci["lower"],
                         mean_upper=ci["upper"],**cvar_band(err,base)))
    print(key,ordered,len(te),flush=True)
    return rows


def main(args):
    rows = []
    with threadpool_limits(limits=1):
        for k in FILES:
            for ordered in ([False] if k=="abalone" else [True,False]):
                rows.extend(run(k,args.root,ordered))
    table = pd.DataFrame(rows)
    ref = table.query("method in ['reference','pool']")
    old = pd.read_csv(args.dest/"transfer.csv").query("method in ['reference','pool']")
    both = ref.merge(old,on=["dataset","split","method"],validate="1:1")
    if len(both)!=len(ref):
        raise ValueError("Reference missing")
    for name in ("MAE","tail_MAE"):
        np.testing.assert_allclose(both[name+"_x"],both[name+"_y"],rtol=1.e-9)
    table.to_csv(args.dest/"transfer_moment.csv",index=False,float_format="%.12g")
    print(table.query("method in ['fit_joint','crossfit_joint','fit_P10','crossfit_P10']")[[
        "dataset","split","method","d_MAE","d_tail","worst_d_CVaR"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/uci"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    main(p.parse_args())
