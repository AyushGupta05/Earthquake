"""Independent validation and test of P22 on both tail directions of 28 datasets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate as evaluate, summarize
from experiments.ird_split import REPEATS,indices,read,split
from experiments.menu_projection import aggregate,audit,scalar,train
from experiments.projection import UniformBins
from experiments.signs import features
from experiments.transfer import LOW


def predict(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    r = UniformBins(ref_c,LOW).quantile(.5)
    b = UniformBins(ref_t,LOW).quantile(.5)
    fc,ft = UniformBins(pool_c,LOW),UniformBins(pool_t,LOW)
    cal = np.column_stack((features(fc,r,t)[0],xc))
    test = np.column_stack((features(ft,b,t)[0],xt))
    model = train(fc,cal,t,yc,np.ones(len(yc)))
    menus = model.predict(ft,test)
    return menus,dict(reference=b,**scalar(menus,b,t,alert=False))


def run(row,root):
    name = row.dataset
    frame = read(root,name)
    x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    data = {"high":[],"low":[]}
    rows,scores = [],[]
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
                menus,pt = predict(x[va],4.+(sign*y[va]-a)/scale,x[te],
                    ref[va,::sign],ref[te,::sign],pool[va,::sign],pool[te,::sign],t)
                truth = 4.+(sign*y[te]-a)/scale
                for key,v in menus.items():
                    rows.extend(dict(dataset=name,direction=label,seed=seed,fold=k,
                              source=key,**r) for r in audit(v,truth,t,scale))
                values = pd.DataFrame({q:sign*((v-4.)*scale+a) for q,v in pt.items()})
                data[label].append(values.assign(tail=sign*y[te]>=cut,cut=cut,y=y[te],
                                              sign=sign,seed=seed,id=te,fold=k))
    for label,parts in data.items():
        panel = pd.concat(parts,ignore_index=True)
        if (panel.groupby(["seed","id"]).size()!=1).any() or len(panel)!=len(x)*len(REPEATS):
            raise ValueError("Missing forecasts")
        scores.extend(evaluate(panel,name,row.family,label))
    df = pd.DataFrame(scores)
    prior = pd.read_csv(root/"scores"/(name+".csv"))
    for field in ("base_MAE","base_tail"):
        np.testing.assert_allclose(df[df.method=="reference"].sort_values("direction")[field],
                prior[prior.method=="reference"].sort_values("direction")[field],
                rtol=1.e-8,atol=1.e-12,equal_nan=True)
    return df,aggregate(rows,["dataset","direction","seed","fold","source"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    frames,details = [],[]
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            table,menu = run(row,a.root)
            frames.append(table)
            details.append(menu)
            print("Menus",row.dataset,flush=True)
    results = pd.concat(frames,ignore_index=True)
    results.to_csv(a.dest/"ird_menu.csv",index=False)
    menu = pd.concat(details,ignore_index=True)
    menu.to_csv(a.dest/"ird_menu_prices.csv",index=False)
    summary = summarize(results)
    summary.to_csv(a.dest/"ird_menu_overview.csv",index=False)
    print(summary.round(4).to_string(index=False))
