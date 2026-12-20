"""P24 on disjoint calibration data for each numeric benchmark and both tail directions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_lists import learn_experts
from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate,summarize
from experiments.ird_split import REPEATS,indices,read,split
from experiments.ordered_pool import train
from experiments.price_audit import MODES
from experiments.projection import UniformBins
from experiments.signs import features
from experiments.transfer import LOW


def fit(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    fc,ft = UniformBins(pool_c,LOW),UniformBins(pool_t,LOW)
    r = UniformBins(ref_c,LOW).quantile(.5)
    b = UniformBins(ref_t,LOW).quantile(.5)
    cal = np.column_stack((features(fc,r,t)[0],xc))
    test = np.column_stack((features(ft,b,t)[0],xt))
    _,group = np.unique(xc,axis=0,return_inverse=True)
    w = np.ones(len(yc))
    trained,a,raw,h = learn_experts(fc,r,t,cal,yc,w,group,False)
    left,right = trained.predict(ft,test,t)
    out = dict(reference=b)
    for mode in MODES:
        policy,report,checks = train(a,raw,r,t,w,yc,h,mode=mode,alert=False)
        values,maps = policy.predict(left,right,b,True)
        out.update(values)
        yield out.copy(),policy,maps,report,checks


def run(row,root):
    name = row.dataset
    frame = read(root,name)
    x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    data = {"high":[],"low":[]}
    reports,design,test,scores = [],[],[],[]
    for seed in REPEATS:
        folds,_ = split(x,seed)
        for k in range(5):
            tr,va,te = indices(folds,k)
            with np.load(root/"forecasts"/name/f"r{seed}_f{k}.npz") as z:
                if z["digest"].item()!=signature(x,y,tr,va,te,seed,k):
                    raise ValueError("Wrong base predictions")
                low,high = float(z["low"]),float(z["high"])
                ref,pool = z["reference"],z["pool"]
            if low!=y[tr].min() or high!=y[tr].max() or low>=high:
                raise ValueError("Incorrect training range")
            scale = (high-low)/10.
            for label,sign in (("high",1),("low",-1)):
                a = low if sign==1 else -high
                cut = float(np.quantile(sign*y[tr],.95))
                t = 4.+(cut-a)/scale
                key = dict(dataset=name,direction=label,seed=seed,fold=k,scale=scale)
                rows = fit(x[va],4.+(sign*y[va]-a)/scale,x[te],
                       ref[va,::sign],ref[te,::sign],pool[va,::sign],pool[te,::sign],t)
                for pts,policy,maps,report,checks in rows:
                    truth = 4.+(sign*y[te]-a)/scale
                    reports.append(dict(**key,**report))
                    design.extend(dict(**key,mode=policy.mode,**v) for v in checks)
                    test.extend(dict(**key,mode=policy.mode,**r) for r in policy.audit(maps,truth))
                values = pd.DataFrame({q:sign*((v-4.)*scale+a) for q,v in pts.items()})
                data[label].append(values.assign(tail=sign*y[te]>=cut,cut=cut,y=y[te],
                                              sign=sign,seed=seed,id=te,fold=k))
    for label,parts in data.items():
        panel = pd.concat(parts,ignore_index=True)
        if (panel.groupby(["seed","id"]).size()!=1).any() or len(panel)!=len(x)*len(REPEATS):
            raise ValueError("Missing forecasts")
        scores.extend(aggregate(panel,name,row.family,label))
    df = pd.DataFrame(scores)
    prior = pd.read_csv(root/"scores"/(name+".csv"))
    for field in ("base_MAE","base_tail"):
        np.testing.assert_allclose(df[df.method=="reference"].sort_values("direction")[field],
                prior[prior.method=="reference"].sort_values("direction")[field],
                rtol=1.e-8,atol=1.e-12,equal_nan=True)
    if (df[df.method.str.startswith("P24_up")].harms.sum() or
            df[df.method.str.startswith(("P24_up","P24_two"))].flips.sum()):
        raise ArithmeticError("Protection failure")
    return dict(scores=df,certificates=pd.DataFrame(reports),
                design=pd.DataFrame(design),test=pd.DataFrame(test))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--only",nargs="+",help="Fit specific tasks in an existing run")
    a = p.parse_args()
    folder = a.root/"price24"
    folder.mkdir(exist_ok=True)
    tasks = list(selected(a.root))
    if a.only and set(a.only)-{q.dataset for q in tasks}:
        raise ValueError("Not a benchmark dataset")
    tables = ["scores","certificates","design","test"]
    with threadpool_limits(limits=1):
        for row in tasks:
            if a.only and row.dataset not in a.only:
                continue
            vals = run(row,a.root)
            for k in tables:
                vals[k].to_csv(folder/(row.dataset+"_"+k+".csv"),index=False)
            print("Ordered pool",row.dataset,flush=True)
    for k in tables:
        files = [folder/(q.dataset+"_"+k+".csv") for q in tasks]
        if not all(p.is_file() for p in files):
            if a.only:
                print("Subset finished. Full table not assembled.")
                break
            raise ValueError("Missing benchmark table")
        frame = pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
        suffix = "" if k=="scores" else "_"+k
        frame.to_csv(a.dest/f"ird_price24{suffix}.csv",index=False)
        if k=="scores":
            summary = summarize(frame)
            summary.to_csv(a.dest/"ird_price24_overview.csv",index=False)
            print(summary.round(4).to_string(index=False))
