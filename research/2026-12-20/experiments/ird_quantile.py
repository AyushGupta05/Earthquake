"""P11 on the same numeric records, opposite directions and independent calibration parts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate,summarize
from experiments.ird_split import REPEATS,indices,read,split
from experiments.moment_audit import proposal
from experiments.projection import UniformBins
from experiments.quantile_audit import audit_controls,models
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
            for label,sign in [("high",1),("low",-1)]:
                a=low if sign==1 else -high
                cut=float(np.quantile(sign*y[tr],.95))
                t=4+(cut-a)/scale
                r=UniformBins(ref[:,::sign],LOW).quantile(.5)
                validation=UniformBins(pool[va,::sign],LOW)
                c=calibration(validation,r[va],t,alert=False)
                fitted,proof=models(c,np.ones(len(va)))
                ft=UniformBins(pool[te,::sign],LOW)
                out,bound,credit=audit_controls(ft,r[te],t,fitted,alert=False)
                out["reference"]=r[te]
                # The earlier P10 comparison also limited movement to half
                # the central 80% width. Check both controls at that ceiling.
                cap=r[te]+proposal(ft,r[te],t,alert=False)[0]
                for key in ("P11","triple","median","probability"):
                    out[key+"_old_cap"]=np.minimum(out[key],cap)
                values=pd.DataFrame({k:sign*((v-4.)*scale+a) for k,v in out.items()})
                values["tail"]=sign*y[te]>=cut
                values["cut"]=cut
                values["y"]=y[te]
                values["sign"]=sign
                values["seed"]=seed
                values["id"]=te
                values["fold"]=f
                data[label].append(values)
                realized=abs(values.P11-y[te])-abs(values.reference-y[te])
                proofs.append(dict(dataset=name,direction=label,seed=seed,fold=f,n=len(te),
                    order=proof["order"],unrestricted=proof["unrestricted"],
                    expected=scale*bound.mean(),realized=realized.mean(),
                    over_budget=bool(bound.mean()>-.75*credit.mean()+1.e-12)))
    rows=[]
    for key,frames in data.items():
        panel=pd.concat(frames,ignore_index=True)
        if (panel.groupby(["seed","id"]).size()!=1).any() or len(panel)!=len(x)*len(REPEATS):
            raise ValueError("Missing forecasts")
        rows+=aggregate(panel,name,row.family,key)
    z=pd.DataFrame(rows)
    prior=pd.read_csv(root/"scores"/(name+".csv"))
    for key,prev in [("reference","reference"),("triple_old_cap","tilt_3"),
                     ("median_old_cap","protected_median")]:
        for field in ("d_MAE","d_tail","base_MAE","base_tail"):
            np.testing.assert_allclose(z[z.method==key].sort_values("direction")[field],
                                       prior[prior.method==prev].sort_values("direction")[field],
                                       rtol=1.e-7,atol=1.e-12,equal_nan=True)
    if z.harms.sum() or z.flips.sum():
        raise ValueError("Numerical protection failure")
    return z,pd.DataFrame(proofs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--redo",action="store_true")
    a=p.parse_args()
    folder=a.root/"quantile"
    folder.mkdir(exist_ok=True,parents=True)
    datasets=selected(a.root)
    frames=[]
    audit=[]
    with threadpool_limits(limits=1):
        for row in datasets:
            score=folder/(row.dataset+".csv")
            diag=folder/(row.dataset+"_fit.csv")
            if not (a.root/"scores"/score.name).exists():
                continue
            if a.redo or not (score.exists() and diag.exists()):
                z,proofs=run(row,a.root)
                z.to_csv(score,index=False)
                proofs.to_csv(diag,index=False)
                print("P11",row.dataset,flush=True)
            frames.append(pd.read_csv(score))
            audit.append(pd.read_csv(diag))
    print("P11 scored",len(frames),"of",len(datasets))
    if len(frames)==len(datasets):
        panel=pd.concat(frames,ignore_index=True)
        panel.to_csv(a.dest/"ird_quantile.csv",index=False)
        pd.concat(audit,ignore_index=True).to_csv(a.dest/"ird_quantile_check.csv",index=False)
        summary=summarize(panel)
        summary.to_csv(a.dest/"ird_quantile_overview.csv",index=False)
        print(summary.query("method in ['P11','probability','triple']").round(5).to_string(index=False))
