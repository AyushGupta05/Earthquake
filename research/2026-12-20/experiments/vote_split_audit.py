"""Evaluate P57 on held-out votes. Only the final coefficient gets a second split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.replay import DURATIONS
from experiments.vote_split import groups,coefficients,additional
from experiments.vote_stress import forecasts
from experiments.vote_station import fraction


def training(tag,folder,dest,y,seq,fold,mode):
    refs,points = forecasts(tag,"archive",folder)
    if points["P49"].shape!=(len(y),3):
        raise ValueError("Expected all deadlines")
    weights,rows = {},[]
    default = np.zeros(len(y))
    t = CUTOFF[tag]
    for k in range(5):
        take = fold==k
        if np.intersect1d(seq[take],seq[~take]).size:
            raise ValueError("Overlapping model and test sets")
        g = groups(seq[take],k,mode)
        u,v = (points[key][take] for key in ("P45_peer","P36_binary_mean"))
        p,e = (refs[key][take] for key in ("pool","eqdgr"))
        coef,count,high = coefficients(y[take],t,g,u,v,p,e)
        if mode=="half":
            coef.update(additional(y[take],t,g,u,v,[p,e,refs["mix"][take]]))
        original = fraction(dest/f"vote_{tag}_fits.csv",tag,k)
        default[take] = original
        np.testing.assert_allclose(u+original*(v-u),points["P49"][take],atol=1.e-12,rtol=0.)
        for key,values in coef.items():
            if key not in weights:
                weights[key] = np.full(len(y),np.nan)
            weights[key][take] = values[g]
            ok = np.isfinite(values)
            local = values[g]
            rows.append(dict(catalogue=tag,mode=mode,method=key,fold=k,
                     sequences=len(np.unique(seq[take])),records=len(g),high_n=(y[take]>=t).sum(),
                     min_cal=int(count.min()),max_cal=int(count.max()),
                     min_cal_high=int(high.min()),max_cal_high=int(high.max()),
                     groups=len(count),available=ok.sum(),fallback_n=(~ok[g]).sum(),
                     fallback_high=((~ok[g])&(y[take]>=t)).sum(),original=original,
                     low=values[ok].min() if ok.any() else np.nan,
                     high=values[ok].max() if ok.any() else np.nan,
                     mean=local[ok[g]].mean() if ok.any() else np.nan))
    return dict(weights,P49=default),rows


def evaluate(tag,stage,y,refs,points,by_mode):
    rows = []
    for mode,methods in by_mode.items():
        for method,values in methods.items():
            for fallback in (("original",) if method=="P49" else ("zero","half","original","available")):
                valid = np.isfinite(values)
                pick = valid if fallback=="available" else np.ones(len(y),bool)
                fill = {"zero":0.,"half":.5}.get(fallback,methods["P49"])
                g = np.where(valid,values,fill)[pick]
                if not np.isfinite(g).all() or (g<0.).any() or (g>1.).any():
                    raise ValueError("Out-of-range interpolation")
                truth = y[pick]
                high = truth>=CUTOFF[tag]
                for j,d in enumerate(DURATIONS[:points["P49"].shape[1]]):
                    u,v = (points[name][pick,j] for name in ("P45_peer","P36_binary_mean"))
                    a = u+g*(v-u)
                    if method=="P49":
                        np.testing.assert_allclose(a,points["P49"][pick,j],rtol=0.,atol=1.e-12)
                    row = dict(catalogue=tag,mode=mode,stage=stage,seconds=d,method=method,fallback=fallback,
                         records=len(truth),high_n=high.sum(),fallback_n=(~valid&pick).sum(),
                         fallback_high=(~valid&pick&(y>=CUTOFF[tag])).sum())
                    for key,r in {**refs,"P49":points["P49"]}.items():
                        delta = abs(a-truth)-abs(r[pick,j]-truth)
                        m = delta.mean() if len(delta) else np.nan
                        h = delta[high].mean() if high.any() else np.nan
                        row.update({"all_"+key:m,"high_"+key:h,
                                    "pass_"+key:bool(m<=0. and h<0.) if high.any() else None})
                    row["all_three"] = all(row["pass_"+k] for k in refs) if high.any() else None
                    rows.append(row)
    return pd.DataFrame(rows)


def run(tag,root,dest,stages):
    src = tag.split("_")[0]
    y,fold,_,seq = metadata(root/src,src,full=src!="ceed")
    y = y.astype(float)
    folder = root/tag
    plans,stats = {},[]
    for mode in ("one","half"):
        plans[mode],rows = training(tag,folder,dest,y,seq,fold,mode)
        stats.extend(rows)
        print(tag,"disjoint vote",mode,flush=True)
    pd.DataFrame(stats).to_csv(dest/f"vote_{tag}_split_fit.csv",index=False)
    for stage in stages:
        frame = evaluate(tag,stage,y,*forecasts(tag,stage,folder),plans)
        frame.to_csv(dest/f"vote_{tag}_split_{stage}.csv",index=False)
        proxy = frame[frame.method=="proxy"]
        print(tag,stage,proxy.groupby(["mode","fallback"])[["pass_mix","all_three"]].sum().to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    opt = p.parse_args()
    for tag in opt.tags:
        run(tag,opt.root,opt.dest,opt.stages)
