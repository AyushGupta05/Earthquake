"""P41. Assess a worst-revision, worst-severity calibration on untouched events."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.gain_audit import halves, read_cache
from experiments.ledger import context, record
from experiments.price_audit import calibration
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.revision_policy import SPECS, fit
from experiments.robust_gain import action
from experiments.stops_audit import pool_estimate


def evaluate(tag,folder,dest,stage,ctx,pool,table,eligible):
    suffix = "" if stage=="archive" else "_"+stage
    ref = table["mix"]
    rows = []
    for name,(mode,*_) in SPECS.items():
        z = table[name]
        if not np.isfinite(z).all() or z.shape!=ref.shape:
            raise ValueError("Missing forecasts")
        t = CUTOFF[tag]
        if mode!="open" and any(np.any((z>=h)!=(ref>=h)) for h in (3.95,t-.05,t)):
            raise ArithmeticError("Changed alert status")
        if mode=="up" and np.any(z<ref):
            raise ArithmeticError("Downward step")
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            row = record(tag,name,d,z[:,j],ref[:,j],ctx)
            delta = abs(z[:,j]-ctx["y"])-abs(pool[:,j]-ctx["y"])
            row.update(models=15,auxiliary=name=="P41_split",
                       d_pool_MAE=delta.mean(),d_pool_tail=delta[ctx["high"]].mean())
            if name=="P41_split":
                use = eligible&ctx["high"]
                e = abs(z[:,j]-ctx["y"])-abs(ref[:,j]-ctx["y"])
                row.update(eligible=eligible.sum(),eligible_high=use.sum(),
                    eligible_all_delta=e[eligible].mean() if eligible.any() else np.nan,
                    eligible_high_delta=e[use].mean() if use.any() else np.nan)
            rows.append(row)
    save(folder,"revision"+suffix,**table)
    data = pd.DataFrame(rows)
    data.to_csv(dest/f"ledger_{tag}_revision{suffix}.csv",index=False,float_format="%.16g")
    data["vs_pool"] = (data.d_pool_MAE<=0.) & (data.d_pool_tail<0.)
    print(tag,stage,data.groupby("method").agg(passed=("point_pass","sum"),
          mean=("pct_all","mean"),high=("pct_high","mean"),band=("band_pass","sum"),
          event=("event_pass","sum"),profiles=("profile_pass","sum"),
          better=("vs_pool","sum")).round(5).to_string(),flush=True)


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages) or "archive" not in stages:
        raise ValueError("Include unmodified waveforms")
    ctx = context(tag,root)
    t = CUTOFF[tag]
    folder = root/tag
    cache = folder/"prices"
    outputs,pools = {},{}
    for stage in stages:
        suffix = "" if stage=="archive" else "_"+stage
        with np.load(folder/f"cost{suffix}.npz") as data:
            ref = data["mix"]
        pools[stage] = pool_estimate(tag,folder,stage,t)
        if ref.shape!=pools[stage].shape:
            raise ValueError("Missing pooled estimates")
        outputs[stage] = {name:np.full(ref.shape,np.nan) for name in SPECS}
        outputs[stage]["mix"] = ref
    monitors,coefficients = [],[]
    eligible = np.zeros(len(ctx["y"]),bool)
    for k in range(5):
        ids = np.flatnonzero(ctx["fold"]==k)
        parts = list(halves(k,ctx["seq"][ids],ctx["y"][ids],t))
        if parts:
            np.testing.assert_array_equal(np.sort(np.concatenate([a[2] for a in parts])),
                                          np.arange(len(ids)))
            eligible[ids] = True
        with np.load(folder/"pricing"/f"panel{k}.npz") as data:
            tr,p,w = (data[key] for key in ("ix","p","weight"))
        for j,d in enumerate(DURATIONS):
            stem = f"f{k}_s{d}"
            left,right,r,_,mass,y,_ = calibration(cache,stem,ctx,t,k)
            with np.load(cache/(stem+".npz")) as data:
                np.testing.assert_array_equal(data["ix"],tr)
            np.testing.assert_array_equal(mass,w)
            x = np.column_stack((r,left,right,UniformBins(p[:,j]).quantile(.5)))
            banks = {}
            for stage,table in outputs.items():
                if j>=table["mix"].shape[1]:
                    continue
                bank = read_cache(cache,stem+"_"+stage,ids,t,table["mix"][ids,j])
                banks[stage] = np.column_stack((bank,pools[stage][ids,j]))
            def estimate(name,features,ii,iw,part):
                v,info = fit(features,t,ctx["y"][ii],iw,ctx["n"][ii],ctx["ev"][ii],name)
                key = dict(catalogue=tag,fold=k,seconds=d,part=part)
                monitors.append(dict(**key,**info))
                coefficients.append(dict(**key,method=name,**{f"x{i}":q for i,q in enumerate(v)}))
                return v
            np.testing.assert_array_equal(y,ctx["y"][tr])
            for name,(mode,*_) in SPECS.items():
                if name=="P41_split":
                    continue
                v = estimate(name,x,tr,w,-1)
                for stage,bank in banks.items():
                    outputs[stage][name][ids,j] = action(bank,v,t,mode)
            name = "P41_split"
            if not parts:
                for stage,bank in banks.items():
                    outputs[stage][name][ids,j] = bank[:,0]
                monitors.append(dict(catalogue=tag,fold=k,seconds=d,part=-2,method=name,
                                     rows=0,abstain=True,missing=True))
            for part,(ii,iw,te) in enumerate(parts):
                v = estimate(name,banks["archive"][ii],ids[ii],iw,part)
                for stage,bank in banks.items():
                    outputs[stage][name][ids[te],j] = action(bank[te],v,t,SPECS[name][0])
            print(tag,"revised losses",k,d,flush=True)
    for rows,label in ((monitors,"fit"),(coefficients,"coefficients")):
        pd.DataFrame(rows).to_csv(dest/f"revision_{tag}_{label}.csv",index=False)
    for stage,table in outputs.items():
        evaluate(tag,folder,dest,stage,ctx,pools[stage],table,eligible)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
