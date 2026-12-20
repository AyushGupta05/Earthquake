"""Test anchoring on estimated underprediction probabilities and stress only the excess sizes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.anchored import Anchored
from experiments.confirm import RHO
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize
from experiments.pricing import choose, price
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS, DURATIONS, median
from experiments.screen import read
from experiments.signs import features,fit_sign


def estimate(folder,y,fold,t,spends):
    ks = np.empty((5,3,len(spends)))
    models,rows = {},[]
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as v:
            ix, r, w, prob = v["ix"], v["r"], v["weight"], v["p"]
        if (fold[ix]==f).any():
            raise ValueError("Training panel leak")
        for j,sec in enumerate(DURATIONS):
            center = UniformBins(prob[:,j])
            x,q = features(center,r[:,j],t)
            model = fit_sign(x,q,y[ix]<=r[:,j],w)
            models[f,j] = model
            rule = Anchored(center,r[:,j],t,model.prob(x,q),RHO)
            costs = {}
            for i,b in enumerate(spends):
                k, m, v = price(rule,w,b)
                ks[f,j,i] = k
                costs[str(b)] = dict(price=k,minimum=m,spent=v)
            rows.append(dict(fold=f,seconds=sec,fit=dict(mean=model.mean.tolist(),scale=model.scale.tolist(),
                             coef=model.coef.tolist()),costs=costs))
        print("anchor prices",f,ks[f].round(3).tolist(),flush=True)
    return ks,models,rows


def run(cat,root,dest,spends):
    source = cat.split("_")[0]
    folder = root/cat
    y,fold,ev,group = metadata(root/source,source,full=source!="ceed")
    t = 5 if source=="ceed" else THRESHOLDS[source]
    ks,models,rows = estimate(folder,y,fold,t,spends)
    (dest/f"anchor_fit_{cat}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    p = read(folder)
    ref = median(p["mix"]).astype(float)
    out = {f"anchored_{b:g}":np.empty_like(ref) for b in spends}
    out.update({k:np.empty_like(ref) for k in ("anchor_same_price_plain","anchor_no_sign","anchor_no_both")})
    for f in range(5):
        test = np.flatnonzero(fold==f)
        for start in range(0,len(test),8192):
            ix = test[start:start+8192]
            for j in range(3):
                r = ref[ix,j]
                center = UniformBins(np.mean([v[ix,j] for v in p.values()],axis=0,dtype=float))
                x,q = features(center,r,t)
                revised = models[f,j].prob(x,q)
                rule = Anchored(center,r,t,revised,RHO)
                for b,k in zip(spends,ks[f,j]):
                    out[f"anchored_{b:g}"][ix,j] = choose(rule,k)
                for method,probability,rho in (("anchor_same_price_plain",revised,1.),
                                               ("anchor_no_sign",q,RHO),("anchor_no_both",q,1.)):
                    control = Anchored(center,r,t,probability,rho)
                    out[method][ix,j] = choose(control,ks[f,j,spends.index(.25)])
    table = []
    for method, a in out.items():
        for j,sec in enumerate(DURATIONS):
            metrics = summarize(y,ev,group,t,a[:,j],ref[:,j])
            if metrics["tail_harmed"] or metrics["alert_flips"]:
                raise ArithmeticError("Protection failure")
            change = (a[:,j]>=t)&(ref[:,j]<t)
            table.append(dict(catalogue=cat,method=method,seconds=sec,**metrics,
                              new_true_crossings=(change&(y>=t)).sum(),new_false_crossings=(change&(y<t)).sum(),
                              **cvar_band(abs(a[:,j]-y),abs(ref[:,j]-y))))
    frame=pd.DataFrame(table)
    frame.to_csv(dest/f"anchor_{cat}.csv",index=False,float_format="%.12g")
    np.savez(folder/"anchor_actions.npz",**out)
    print(cat,frame[frame.method.str.startswith("anchored")][
          ["method","seconds","d_MAE","d_tail","worst_d_CVaR","new_false_crossings"]].round(6).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=list(THRESHOLDS)+["geofon_local","ceed_local"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    for cat in args.catalogues:
        run(cat,args.root,args.dest,[0.,.1,.25])
