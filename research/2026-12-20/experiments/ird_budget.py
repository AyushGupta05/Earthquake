"""P13 and empirical budgets using the 28-task development protocol."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate,summarize
from experiments.ird_split import REPEATS,indices,read,split
from experiments.ordered_budget import fit_rule,decisions,verify
from experiments.projection import UniformBins
from experiments.quantile_rule import calibration
from experiments.transfer import LOW


def run(row,root):
    name=row.dataset
    frame=read(root,name)
    x,y=frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    data={"high":[],"low":[]}
    proofs=[]
    for seed in REPEATS:
        folds,_=split(x,seed)
        for f in range(5):
            tr,va,te=indices(folds,f)
            with np.load(root/"forecasts"/name/f"r{seed}_f{f}.npz") as z:
                if z["digest"].item()!=signature(x,y,tr,va,te,seed,f):
                    raise ValueError("Wrong base predictions")
                low,high=float(z["low"]),float(z["high"])
                ref,pool=z["reference"],z["pool"]
            scale=(high-low)/10
            ids=np.random.default_rng([5433,seed,f]).permutation(te)
            for label,sign in [("high",1),("low",-1)]:
                a=low if sign==1 else -high
                cut=float(np.quantile(sign*y[tr],.95))
                t=4+(cut-a)/scale
                r=UniformBins(ref[:,::sign],LOW).quantile(.5)
                train=calibration(UniformBins(pool[va,::sign],LOW),r[va],t,alert=False)
                fit,info=fit_rule(train,4.+(sign*y[va]-a)/scale,np.ones(len(va)))
                ft=UniformBins(pool[ids,::sign],LOW)
                e=calibration(ft,r[ids],t,alert=False)
                out=decisions(e,fit)
                diag=verify(e,4.+(sign*y[ids]-a)/scale,fit,out)
                proofs.append(dict(dataset=name,direction=label,seed=seed,fold=f,scale=scale,**info,**diag))
                out["reference"]=r[ids]
                values=pd.DataFrame({k:sign*((v-4.)*scale+a) for k,v in out.items()})
                values["tail"]=sign*y[ids]>=cut
                values["cut"]=cut
                values["y"]=y[ids]
                values["sign"]=sign
                values["seed"]=seed
                values["id"]=ids
                values["fold"]=f
                data[label].append(values)
    rows=[]
    for key,frames in data.items():
        panel=pd.concat(frames,ignore_index=True)
        if (panel.groupby(["seed","id"]).size()!=1).any() or len(panel)!=len(x)*len(REPEATS):
            raise ValueError("Missing forecasts")
        rows+=aggregate(panel,name,row.family,key)
    z=pd.DataFrame(rows)
    prior=pd.read_csv(root/"quantile"/(name+".csv"))
    for field in ("d_MAE","d_tail","base_MAE","base_tail"):
        np.testing.assert_allclose(z[z.method=="P11"].sort_values("direction")[field],
                                   prior[prior.method=="P11"].sort_values("direction")[field],
                                   rtol=1.e-7,atol=1.e-12,equal_nan=True)
    if z.harms.sum() or z.flips.sum():
        raise ValueError("Numerical protection failure")
    return z,pd.DataFrame(proofs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    frames=[]
    audit=[]
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            z,proofs=run(row,a.root)
            print("P13",row.dataset,flush=True)
            frames.append(z)
            audit.append(proofs)
    panel=pd.concat(frames,ignore_index=True)
    panel.to_csv(a.dest/"ird_order_budget.csv",index=False)
    pd.concat(audit,ignore_index=True).to_csv(a.dest/"ird_order_budget_check.csv",index=False)
    summary=summarize(panel)
    summary.to_csv(a.dest/"ird_order_budget_overview.csv",index=False)
    print(summary.query("method in ['P13','limited']").round(5).to_string(index=False))
