"""Compare ranked relative allocation, ordered forecasts and full probability weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.moment_audit import KNOTS,evidence,proposal,GROUPS
from experiments.paired import infer
from experiments.projection import UniformBins
from experiments.rank_budget import achieved,budget,competitive,rate_oracle
from experiments.replay import DURATIONS,median
from experiments.revisions import sensitivity
from experiments.screen import read
from experiments.stress import both_preserved


def fit(info):
    b,q = info.bounds("joint")
    plan = budget(KNOTS,b,info.mass,.25)
    result = competitive(plan,q)
    ranking = np.zeros_like(q)
    idx = result.order
    ranking[idx] = np.arange(len(idx),0,-1,dtype=float)
    steps = dict(P10=result.step,P8=info.fit("joint").step,uniform=rate_oracle(plan,np.ones_like(q)),
                 calibrated=rate_oracle(plan,q),root=rate_oracle(plan,np.sqrt(q)),
                 square=rate_oracle(plan,q*q),linear_rank=rate_oracle(plan,ranking),
                 flipped=competitive(plan,-q).step)
    return plan,result,steps


def calibration(plan,sol,steps,high):
    """For evaluation only. Compare against the best possible allocation on realized rates."""
    if high.shape!=plan.mass.shape or (high<0).any():
        raise ValueError("Bad high-label savings")
    actual_rate = np.divide(high,plan.mass,out=np.zeros_like(high),where=plan.mass>0.)
    supplied = rate_oracle(plan,actual_rate)
    best = high@supplied
    info = []
    for name,s in steps.items():
        spent = plan.cost(s)
        if name!="P8" and spent>plan.limit+2.e-11:
            raise ArithmeticError("Expense mismatch")
        ratio = achieved(plan,sol.order,sol.oracles,s)
        value = high@s
        if name!="P8" and (value>best+2.e-10 or ratio>sol.upper+2.e-6):
            raise ArithmeticError("Oracle mismatch")
        info.append(dict(method=name,competitive_ratio=ratio,realized=float(value),
                         unseen=float(high[plan.mass==0].sum()),optimal=float(best),
                         realized_ratio=float(value/best) if best>0 else np.nan,
                         worst_ratio_bound=sol.harmonic,training_budget=plan.limit,
                         extra_cost=spent,within_budget=bool(spent<=plan.limit+2.e-11),
                         missed_guarantee=bool(value+1.e-11<ratio*best)))
    return info


def training(root,cat,source,f,j,fold,y,t):
    folder = root/cat
    with np.load(folder/"pricing"/f"panel{f}.npz") as a:
        idx,w,r = a["ix"],a["weight"],a["r"][:,j].astype(float)
        pool = a["p"][:,j] if source=="pool" else None
    if (fold[idx]==f).any():
        raise ValueError("Held-out group in training")
    if source=="static":
        with np.load(root/(cat.split("_")[0]+"_ordered")/f"full_panel{f}.npz") as v:
            if not (np.array_equal(v["ix"],idx) and np.array_equal(v["weight"],w)):
                raise ValueError("Panel mismatch")
            pool = v["p"][:,j]
    return evidence(y[idx],r,t,UniformBins(pool),w)


def run(cat,root,dest,source):
    tag = cat+"_"+source
    src = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    with np.load(root/src/"meta.npz") as a:
        station = a["station"]
    folder = root/cat
    t = CUTOFF[cat]
    heads = read(folder)
    r = median(heads["mix"]).astype(float)
    static = np.load(root/(src+"_ordered")/"full_static.npy",mmap_mode="r") if source=="static" else None
    output,moves,report,details = {},[],[],[]
    for f in range(5):
        te = np.flatnonzero(fold==f)
        for j,duration in enumerate(DURATIONS):
            info = training(root,cat,source,f,j,fold,y,t)
            plan,sol,steps = fit(info)
            settings = dict(fold=f,seconds=duration,threshold=t,source=source,catalogue=cat)
            moves.append(dict(**settings,ratio=sol.certified,upper=sol.upper,
                              bound=sol.harmonic,best_mean=plan.best,retained=sol.gain,
                              step=sol.step.tolist(),order=sol.order.tolist(),oracles=sol.oracles.tolist()))
            high = np.zeros(GROUPS)
            for i in range(0,len(te),16384):
                ix = te[i:i+16384]
                p = static[ix,j] if static is not None else np.mean(
                    [v[ix,j] for v in heads.values()],axis=0,dtype=float)
                d,g = proposal(UniformBins(p),r[ix,j],t)
                for name,step in steps.items():
                    if name not in output:
                        output[name] = np.full_like(r,np.nan)
                    output[name][ix,j] = r[ix,j]+d*step[g]
                high += np.bincount(g,weights=d*(y[ix]>=t),minlength=GROUPS)/len(te)
            for row in calibration(plan,sol,steps,high):
                details.append(dict(**settings,**row))
        print(tag,"fold",f,flush=True)
    compare = folder/("moment_static.npz" if source=="static" else "moment.npz")
    with np.load(compare) as z:
        np.testing.assert_array_equal(output["P8"],z["joint"])
    output["P10_margin"] = both_preserved(r,output["P10"],t)
    revisions = []
    for method,a in output.items():
        for j,sec in enumerate(DURATIONS):
            x,b = a[:,j],r[:,j]
            measures = summarize(y,ev,seq,t,x,b)
            if measures["tail_harmed"] or measures["alert_flips"] or ((b>=t)!=(x>=t)).any():
                raise ArithmeticError("Protection failure")
            report.append(dict(catalogue=cat,method=method,reference="mix",seconds=sec,source=source,
                               rounded_flips=np.sum((x>=t-.05)!=(b>=t-.05)),
                               **measures,**cvar_band(abs(x-y),abs(b-y))))
            if method=="P10":
                for row in sensitivity(y,ev,x,b,t,[0.,.005,.01,.025,.05,.1,.2]):
                    revisions.append(dict(catalogue=cat,source=source,seconds=sec,**row))
    saved = pd.DataFrame(report)
    for key,frame in (("rank",saved),("rank_revisions",pd.DataFrame(revisions)),
                      ("rank_order",pd.DataFrame(details))):
        frame.to_csv(dest/f"{key}_{tag}.csv",index=False,float_format="%.12g")
    (dest/f"rank_fit_{tag}.json").write_text(json.dumps(moves,allow_nan=False)+"\n")
    np.savez(folder/f"rank_{source}.npz",**output)
    if source=="static":
        ci,shift = infer(cat,y,t,fold,ev,seq,station,dict(mix=r,**output),["P10"])
        ci.to_csv(dest/f"paired_rank_{cat}.csv",index=False,float_format="%.12g")
        shift.to_csv(dest/f"weighting_rank_{cat}.csv",index=False,float_format="%.12g")
    print(saved[saved.method.isin(["P10","P8","uniform","calibrated"])][
        ["method","seconds","d_MAE","d_tail","worst_d_CVaR"]].round(7).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--source",choices=("static","pool"),default="static")
    args = p.parse_args()
    for cat in args.catalogues:
        run(cat,args.root,args.dest,args.source)
