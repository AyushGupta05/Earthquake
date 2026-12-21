"""P137. Rebuild both reference policies before comparing proxy-conflict floors."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.compact import keys
from experiments.decision import CUTOFF
from experiments.knet_fit import SPLITS, T, TAG
from experiments.knet_score import register
from experiments.pair_vote_audit import japan, regional
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.trim_vote import fit, apply, offsets


def predictions(tag,k,t,compact,c,data,sites,u,v,reference):
    if (compact["catalogue"],compact["fold"],compact["t"])!=(tag,k,t):
        raise ValueError("Wrong calibration rules")
    policy, audit = fit(data["y"],data["w"],data["p"],data["e"],t,data["sequence"],c)
    np.testing.assert_allclose(audit["g"],compact["g"],atol=1.e-10,rtol=0.)
    off = offsets(compact,sites)
    result = {name:apply(u,v,off,z) for name,z in policy.items()}
    for ref in ("P58","P66"):
        np.testing.assert_allclose(result[ref],reference[ref],atol=1.e-9,rtol=0.)
        audit[ref+"_error"] = float(abs(result.pop(ref)-reference[ref]).max())
    for name,(a,b) in policy.items():
        audit["weight_"+name] = a
        audit["site_"+name] = b
    return result, audit


def score(tag,scale,t,refs,ctrl,panels,sites,history):
    seen = np.zeros(len(sites),int)
    out, decisions = {}, []
    start = monotonic()
    for k,held,data,path in panels:
        if not len(held) or np.unique(held).size!=len(held) or min(held)<0 or max(held)>=len(seen):
            raise ValueError("Invalid evaluation rows")
        seen[held] += 1
        with gzip.open(path,"rt") as f:
            compact = json.load(f)
        if history is not None:
            c = history[history.fold==k].c.to_numpy(float)
            if len(c)!=3 or not (c==c[0]).all():
                raise ValueError("Expected one shared connectivity level")
            connectivity = c[0]
        else:
            connectivity = compact["connectivity"]
        pred,info = predictions(tag,k,t,compact,connectivity,data,sites[held],
                                ctrl["anchor"][held],ctrl["tilt"][held],
                                {key:refs[key][held] for key in ("P58","P66")})
        for name,z in pred.items():
            out.setdefault(name,np.full_like(refs["P58"],np.nan,dtype=float))[held] = z
        decisions.append(dict(catalogue=tag,scale=scale,fold=k,**info))
        print(tag,scale,k,round(monotonic()-start,1),flush=True)
    if np.any(seen!=1) or not out or any(not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Missing or repeated forecasts")
    return out, decisions


def direct(tag,scale,ctx,refs,outputs):
    result = []
    y,high = ctx["y"],ctx["high"]
    for j,d in enumerate(DURATIONS):
        for name in ("P137","P137_site"):
            q = outputs[name][:,j]
            for key,b in {**refs,**outputs}.items():
                if key==name:
                    continue
                z = b[:,j]
                delta = abs(y-q)-abs(y-z)
                gap = abs(q-z)
                a,h = float(delta.mean()),float(delta[high].mean())
                result.append(dict(catalogue=tag,scale=scale,method=name,seconds=d,reference=key,
                    d_all=a,d_high=h,d_low=delta[~high].mean(),point_pass=a<=0. and h<0.,
                    worse=a>=0. and h>0.,d_max=gap.max(),d_mean=gap.mean(),
                    changed=int(np.count_nonzero(gap)),changed_1e7=int((gap>1.e-7).sum()),
                    changed_001=int((gap>.01).sum()),n=len(q),high_n=int(high.sum())))
    return pd.DataFrame(result)


def evaluate(tag,scale,root,reports,study):
    if tag==TAG:
        feed = japan(root/TAG,scale,study)
        with np.load(root/TAG/"data"/"meta.npz") as z:
            family = z["family"]
            if scale=="time":
                family = family[z["period"]==2]
    else:
        feed = regional(root,tag,scale,reports)
        with np.load(root/tag.split("_")[0]/"meta.npz") as z:
            family = z["family"]
    ctx,refs,ctrl,panels = feed
    sites = keys(ctx["station"],family)
    history = None
    if scale=="archive":
        history = pd.read_csv(reports/f"connectivity_{tag}.csv",float_precision="round_trip")
        if not history.catalogue.eq(tag).all():
            raise ValueError("Wrong connectivity record")
    out,choices = score(tag,scale,CUTOFF[tag],refs,ctrl,panels,sites,history)
    dest = reports/"trim_vote"/scale
    report(tag,scale,ctx,refs,out,{k:15 for k in out},dest,
           ("P137","P137_site","floor_sign","floor_half","site_sign","site_half"))
    for key,df in (("direct",direct(tag,scale,ctx,refs,out)),
                   ("decisions",pd.DataFrame(choices))):
        df.to_csv(dest/f"{tag}_{key}.csv",index=False,float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local",TAG))
    parser.add_argument("--scale",required=True,choices=("archive","pilot","full",*SPLITS))
    parser.add_argument("--root",type=Path,default=Path(".cache"))
    parser.add_argument("--reports",type=Path,default=Path("results"))
    parser.add_argument("--study",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for name in args.tags:
            if ((name==TAG)!=(args.scale in SPLITS) or (name==TAG and args.study is None) or
                    (name=="ceed_local" and args.scale!="archive")):
                parser.error("Unavailable score or missing study path")
            with register(T) if name==TAG else nullcontext():
                evaluate(name,args.scale,args.root,args.reports,args.study)
