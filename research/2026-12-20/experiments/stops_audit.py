"""P32. Profile and error-tail guard. Retain a distinct comparison against the pool."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.gain_audit import read_cache
from experiments.ledger import context,record
from experiments.price_audit import calibration
from experiments.profile_stops import Triple,optimize
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.robust_gain import Law,action,optimize as optimize_pair


SPECS = dict(P32="two",P32_light="two",P32_row="two",P32_obs="two",P32_open="open",
             P32_up="up",P32_pair="two",P32_pool="open")


def pool_estimate(tag,folder,stage,t):
    if stage=="archive":
        key = "actions_m"+str(int(t)) if tag.endswith("_local") else "actions"
        with np.load(folder/(key+".npz")) as data:
            return data["pool"].astype(float)
    p = np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r")
    if p.ndim!=3 or p.shape[2]!=101:
        raise ValueError("Missing ensemble posterior")
    out = np.empty(p.shape[:2])
    for start in range(0,len(p),4096):
        ids = slice(start,start+4096)
        f = UniformBins(p[ids].reshape(-1,101))
        out[ids] = f.quantile(.5).reshape(out[ids].shape)
    return out


def basis(x,name):
    if name=="P32_pool":
        return np.roll(x,1,axis=1)
    return x


def fit(x,h,t,y,w,sizes):
    m = Law(h,t,y,w,sizes)
    obs = Law(h,t,y,w,sizes,1.)
    shared = None
    for name,mode in SPECS.items():
        kind = "row" if name=="P32_row" else "all"
        law = obs if name=="P32_obs" else m
        stop = shared if kind=="all" and name!="P32_pool" else None
        problem = Triple(law,basis(x,name),sizes,mode,kind,stop)
        if name=="P32":
            shared = problem.stops
        if name=="P32_pair":
            result = optimize_pair(problem.two)
            rec = result.summary()
            gains,_ = problem.support(result.weights)
            info = dict(score=result.score,upper=result.upper,gap=rec["gap"],rounds=result.rounds,
                      active=rec["active"],abstain=rec["abstain"],mean_gain=gains[0],
                      tail_gain=gains[1],stop_gain=gains[2])
        else:
            a = (.45,.45,.10) if name=="P32_light" else (1/3,)*3
            result = optimize(problem,a)
            info = result.summary()
            gains,_ = problem.support(result.weights)
            if np.any(gains<-1.e-9):
                raise ArithmeticError("Returned a negative design gain")
            np.testing.assert_allclose(gains,result.gains,atol=1.e-9)
        stop = problem.stops
        yield name,result.weights,dict(method=name,mode=mode,rows=len(y),prior=law.prior,
                low=stop.lo,high=stop.hi,knots=len(stop.knots),**info)


def evaluate(tag,folder,dest,stage,ctx,pool,table):
    suffix = "" if stage=="archive" else "_"+stage
    ref = table["mix"]
    rows = []
    for name,mode in SPECS.items():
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
            row.update(models=15,d_pool_MAE=delta.mean(),d_pool_tail=delta[ctx["high"]].mean())
            rows.append(row)
    save(folder,"stops"+suffix,**table)
    data = pd.DataFrame(rows)
    data.to_csv(dest/f"ledger_{tag}_stops{suffix}.csv",index=False,float_format="%.16g")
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
    for k in range(5):
        ids = np.flatnonzero(ctx["fold"]==k)
        with np.load(folder/"pricing"/f"panel{k}.npz") as data:
            tr,p,w = (data[key] for key in ("ix","p","weight"))
        for j,d in enumerate(DURATIONS):
            stem = f"f{k}_s{d}"
            left,right,r,_,mass,y,h = calibration(cache,stem,ctx,t,k)
            with np.load(cache/(stem+".npz")) as data:
                np.testing.assert_array_equal(data["ix"],tr)
            np.testing.assert_array_equal(mass,w)
            x = np.column_stack((r,left,right,UniformBins(p[:,j]).quantile(.5)))
            weights = {}
            for name,a,info in fit(x,h,t,y,w,ctx["n"][tr]):
                weights[name] = a
                monitors.append(dict(catalogue=tag,fold=k,seconds=d,**info))
                coefficients.append(dict(catalogue=tag,fold=k,seconds=d,method=name,
                                **{f"x{i}":v for i,v in enumerate(a)}))
            for stage,table in outputs.items():
                if j>=table["mix"].shape[1]:
                    continue
                bank = read_cache(cache,stem+"_"+stage,ids,t,table["mix"][ids,j])
                bank = np.column_stack((bank,pools[stage][ids,j]))
                for name,mode in SPECS.items():
                    table[name][ids,j] = action(basis(bank,name),weights[name],t,mode)
            print(tag,"profile stop losses",k,d,flush=True)
    for rows,label in ((monitors,"fit"),(coefficients,"coefficients")):
        pd.DataFrame(rows).to_csv(dest/f"stops_{tag}_{label}.csv",index=False)
    for stage,table in outputs.items():
        evaluate(tag,folder,dest,stage,ctx,pools[stage],table)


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
