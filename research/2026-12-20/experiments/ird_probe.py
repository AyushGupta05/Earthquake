"""Post-hoc transfer of P15 and P16 to independent calibration on tabular data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate,summarize
from experiments.ird_split import REPEATS,indices,read,split
from experiments.probe import fit
from experiments.projection import UniformBins
from experiments.quantile_rule import apply,calibration,ceiling
from experiments.signs import features
from experiments.single_probe import tree
from experiments.transfer import LOW


def predict(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    """Calibration and query inputs only. All magnitudes here are on the forest grid."""
    r=UniformBins(ref_c,LOW).quantile(.5)
    b=UniformBins(ref_t,LOW).quantile(.5)
    w=np.ones(len(yc))
    cap=ceiling(b,t,alert=False)
    out={"reference":b}
    for single in (True,False):
        c=UniformBins(ref_c if single else pool_c,LOW)
        q=UniformBins(ref_t if single else pool_t,LOW)
        model="single" if single else "pooled"
        core=features(c,r,t)[0]
        target=features(q,b,t)[0]
        full=np.column_stack((core,xc))
        full_te=np.column_stack((target,xt))
        for key in ("P15","sign","posterior"):
            mat,extra=(core,target) if key=="posterior" else (full,full_te)
            trained=fit(c,r,t,{key:mat},yc,w,key,alert=False)
            test,_=trained.predict(q,{key:extra})
            name=("P16" if single else "pooled_median") if key=="P15" else model+"_"+key
            out[name]=np.clip(test.quantile(.5),b,cap)
            if key=="P15":
                cal,_=trained.predict(c,{key:mat})
                rule,_,_=calibration(cal,r,t,alert=False).solve(w)
                out["single_rank" if single else "P15"]=apply(test,b,t,rule,alert=False)
        for key,loss in (("squared","squared_error"),("absolute","absolute_error")):
            delta=tree(full,yc,r,w,loss).predict(full_te)
            out[model+"_"+key]=np.clip(b+delta,b,cap)
            out[model+"_"+key+"_half"]=np.clip(b+.5*delta,b,cap)
    for name,v in out.items():
        if not np.isfinite(v).all() or (v<b).any() or (v>cap).any():
            raise ValueError("Protection failure for "+name)
    return out


def run(row,root,predictor=predict,allow_decrease=False,allow_flips=False):
    name=row.dataset
    frame=read(root,name)
    x,y=frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    data={"high":[],"low":[]}
    for seed in REPEATS:
        folds,_=split(x,seed)
        for f in range(5):
            tr,va,te=indices(folds,f)
            with np.load(root/"forecasts"/name/f"r{seed}_f{f}.npz") as z:
                if z["digest"].item()!=signature(x,y,tr,va,te,seed,f):
                    raise ValueError("Wrong base predictions")
                low,high=float(z["low"]),float(z["high"])
                ref,pool=z["reference"],z["pool"]
            if low!=y[tr].min() or high!=y[tr].max() or low>=high:
                raise ValueError("Incorrect training range")
            scale=(high-low)/10.
            for label,sign in (("high",1),("low",-1)):
                a=low if sign==1 else -high
                cut=float(np.quantile(sign*y[tr],.95))
                t=4.+(cut-a)/scale
                out=predictor(x[va],4.+(sign*y[va]-a)/scale,x[te],
                    ref[va,::sign],ref[te,::sign],pool[va,::sign],pool[te,::sign],t)
                values=pd.DataFrame({k:sign*((v-4.)*scale+a) for k,v in out.items()})
                values["tail"]=sign*y[te]>=cut
                values["cut"]=cut
                values["y"]=y[te]
                values["sign"]=sign
                values["seed"]=seed
                values["id"]=te
                values["fold"]=f
                data[label].append(values)
    rows=[]
    for key,frames in data.items():
        panel=pd.concat(frames,ignore_index=True)
        if (panel.groupby(["seed","id"]).size()!=1).any() or len(panel)!=len(x)*len(REPEATS):
            raise ValueError("Missing forecasts")
        rows+=aggregate(panel,name,row.family,key)
    z=pd.DataFrame(rows)
    prior=pd.read_csv(root/"scores"/(name+".csv"))
    for field in ("base_MAE","base_tail"):
        np.testing.assert_allclose(z[z.method=="reference"].sort_values("direction")[field],
                prior[prior.method=="reference"].sort_values("direction")[field],
                rtol=1.e-8,atol=1.e-12,equal_nan=True)
    if (z.harms.sum() and not allow_decrease) or (z.flips.sum() and not allow_flips):
        raise ValueError("Numerical protection failure")
    return z


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--redo",action="store_true")
    a=p.parse_args()
    folder=a.root/"probe"
    folder.mkdir(exist_ok=True,parents=True)
    frames=[]
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            score=folder/(row.dataset+".csv")
            if a.redo or not score.exists():
                z=run(row,a.root)
                z.to_csv(score,index=False)
                print("Probes",row.dataset,flush=True)
            frames.append(pd.read_csv(score))
    panel=pd.concat(frames,ignore_index=True)
    panel.to_csv(a.dest/"ird_probe.csv",index=False)
    summary=summarize(panel)
    summary.to_csv(a.dest/"ird_probe_overview.csv",index=False)
    print(summary.query("method in ['P16','P15','single_rank','single_squared']").round(5).to_string(index=False))
