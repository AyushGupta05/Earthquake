"""Residual-zero controls for the four public regression tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.guard_audit import cvar_band
from experiments.metrics import jackknife
from experiments.projection import UniformBins
from experiments.residual import select, refit, tree, predict
from experiments.transfer import BANKS, LOW, leaf_forecast, splits
from experiments.uci_data import FILES, load


def run(key,folder,time_split,teacher):
    x,targets,units = load(folder,key)
    tr,te = splits(units,time_split)
    y,group = targets[tr],units[tr]
    t = np.quantile(y,.95)
    width = max(1.e-6,t-np.quantile(y,.8))
    w = np.ones(len(y))
    def fit(rows,eval_rows):
        train = tr[rows]
        if teacher=="boost":
            m = tree(x[train],targets[train],w[rows])
            return x[train],m.predict(x[train]),x[eval_rows],m.predict(x[eval_rows])
        lo = np.min(targets[train])
        scale = (np.max(targets[train])-lo)/10.
        ids = np.rint(10*(targets[train]-lo)/scale).astype(int)
        pmf = leaf_forecast(x,targets,train,ids,BANKS[0],86489)
        a = (UniformBins(pmf,LOW).quantile(.5)-4.)*scale+lo
        return x[train],a[train],x[eval_rows],a[eval_rows]
    settings = select(y,t,group,w,width,lambda rows,val:fit(rows,tr[val]),False)
    x0,r,x1,b = fit(np.arange(len(tr)),te)
    students = refit(x0,y,r,w,t,width,settings)
    student_preds = predict(students,settings,x1,b,t,False)
    rows = []
    high = targets[te]>=t
    base = abs(b-targets[te])
    for k,p in {"reference":b,**student_preds}.items():
        err = abs(p-targets[te])
        d = err-base
        h,s,_ = settings.get(k,(0.,0.,False))
        ci = jackknife(d,units[te])
        rows.append(dict(dataset=key,split="time" if time_split else "random",
                         teacher=teacher,method=k,pressure=h,step=s,threshold=t,
                         MAE=err.mean(),tail_MAE=err[high].mean(),
                         d_MAE=d.mean(),d_tail=d[high].mean(),
                         harmed_high=(d[high]>1.e-8).sum(),helped_high=(d[high]<-1.e-8).sum(),
                         mean_lower=ci["lower"],mean_upper=ci["upper"],**cvar_band(err,base)))
    print(key,time_split,teacher,flush=True)
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/uci"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    rows=[]
    with threadpool_limits(limits=1):
        for key in FILES:
            for ordered in ([False] if key=="abalone" else [True,False]):
                for teacher in ("forest","boost"):
                    rows.extend(run(key,args.root,ordered,teacher))
    df=pd.DataFrame(rows)
    common = df.query("teacher=='forest' and method=='reference'")
    other = pd.read_csv(args.dest/"transfer.csv").query("method=='reference'")
    both = common.merge(other,on=["dataset","split"],validate="1:1")
    if len(both)!=len(common):
        raise ValueError("Missing matched reference")
    for m in ["MAE","tail_MAE"]:
        np.testing.assert_allclose(both[m+"_x"],both[m+"_y"],rtol=1.e-9)
    df.to_csv(args.dest/"residual_transfer.csv",index=False,float_format="%.12g")
    df["pass_both"] = (df.d_MAE<=0)&(df.d_tail<0)
    print(df.groupby(["teacher","method"]).pass_both.sum())
