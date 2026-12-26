"""P60. Cross-calibrate all scalar corrections inside each held-out set of sequences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact, keys, train, write
from experiments.cost_audit import save
from experiments.coverage_audit import load,study_sample
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.peer import motion
from experiments.replay import DURATIONS, median
from experiments.screen import read
from experiments.signs import group_partition
from experiments.stops_audit import pool_estimate
from experiments.training_panel import stratify


def roles(fold,seq,y,t):
    fold,seq,y = map(np.asarray,(fold,seq,y))
    if (fold.shape!=seq.shape or y.shape!=fold.shape or y.ndim!=1
            or not np.array_equal(np.unique(fold),np.arange(5))
            or np.unique(np.column_stack((seq,fold)),axis=0).shape[0]!=len(np.unique(seq))):
        raise ValueError("Outer splits must be disjoint on sequences")
    parts = group_partition(fold,seq)
    for k in range(5):
        for part in range(3):
            test = np.flatnonzero((fold==k)&(parts==part))
            cal = np.flatnonzero((fold==k)&(parts!=part))
            ix,w = stratify(cal,y[cal],t,24000,86000+3*k+part)
            if (np.intersect1d(seq[ix],seq[test]).size or (fold[ix]!=k).any()
                    or np.unique(seq[ix]).size<3 or not np.isclose(w.sum(),len(cal))):
                raise ValueError("Invalid calibration sample")
            yield k,part,test,cal,ix,w


def score(tag,folder,dest,ctx,stage,out):
    suffix = "" if stage=="archive" else "_"+stage
    stem = ("actions_m"+str(CUTOFF[tag]) if tag.endswith("_local") else "actions")
    with np.load(folder/((stem if not suffix else f"check_{stage}_extended")+".npz")) as a:
        np.testing.assert_array_equal(out["mix"],a["mix"])
        eq = a["eqdgr"]
    p = pool_estimate(tag,folder,stage,CUTOFF[tag])
    y,high = ctx["y"],ctx["high"]
    rows = []
    for name,a in out.items():
        if name=="mix":
            continue
        if not np.isfinite(a).all():
            raise ArithmeticError("A held-out forecast is missing")
        for j,d in enumerate(DURATIONS[:a.shape[1]]):
            row = record(tag,name,d,a[:,j],out["mix"][:,j],ctx)
            ok = row["point_pass"]
            for desc,baseline in (("pool",p),("eqdgr",eq)):
                gap = abs(a[:,j]-y)-abs(baseline[:,j]-y)
                dm,dh = gap.mean(),gap[high].mean()
                row[f"d_{desc}_MAE"],row[f"d_{desc}_tail"] = dm,dh
                ok = ok and dm<=0. and dh<0.
            rows.append(dict(**row,all_three=ok))
    save(folder,"calonly"+suffix,**out)
    df = pd.DataFrame(rows)
    df.to_csv(dest/f"ledger_{tag}_calonly{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,df.groupby("method").agg(point=("point_pass","sum"),
        all3=("all_three","sum"),overall=("pct_all","mean"),high=("pct_high","mean")).round(6))


def run(tag,root,dest,stages):
    folder = root/tag
    bank = folder/"held_compact"
    bank.mkdir(exist_ok=True)
    src = root/tag.split("_")[0]
    ctx = context(tag,root)
    y,fold,seq,ev = (ctx[k] for k in ("y","fold","seq","ev"))
    t = CUTOFF[tag]
    spec,station = study_sample(tag,root,ctx)
    u,_ = motion(src,len(y))
    with np.load(src/"meta.npz") as z:
        site = keys(ctx["station"],z["family"])
    heads = read(folder)
    data = {s:load(tag,root,s,station,len(y),spec) for s in stages}
    out = {s:dict(mix=a[1]) for s,a in data.items()}
    features = {s:(u if s!="trigger" else motion(src,len(y),True)[0]) for s in stages}
    logs = []
    for k,part,test,cal,ix,w in roles(fold,seq,y,t):
        sample = {key:val[ix] for key,val in heads.items()}
        model = train(tag,k,sample,y[ix],w,seq[ix],ev[ix],site[ix],station[ix],spec[ix],u[ix])
        path = bank/f"f{k}_p{part}.json.gz"
        write(path,model)
        rule = Compact(path,tag,k,True)
        p = np.mean(list(sample.values()),axis=0,dtype=float)
        # Check zero disagreement using the exact quantile convention used by the fitter.
        from experiments.projection import UniformBins
        anchor = np.column_stack([UniformBins(p[:,j]).quantile(.5) for j in range(3)])
        supported = bool(np.any((anchor!=median(sample["eqdgr"]))&(y[ix,None]>=t)))
        if not supported and rule.g!=0.:
            raise ArithmeticError("Unsupported rule did not fall back to zero")
        row = dict(catalogue=tag,fold=k,part=part,g=rule.g,supported=supported)
        for name,ids in (("neural",np.flatnonzero(fold!=k)),("calibration",cal),("panel",ix),("test",test)):
            high = ids[y[ids]>=t]
            row.update({name:len(ids),name+"_high":len(high),name+"_seq":len(np.unique(seq[ids])),
                        name+"_high_seq":len(np.unique(seq[high]))})
        logs.append(row)
        for stage,(pool,r,spectrum) in data.items():
            for j,d in enumerate(DURATIONS[:r.shape[1]]):
                for start in range(0,len(test),8192):
                    ids = test[start:start+8192]
                    points = rule.pooled(pool(ids,j),r[ids,j],d,station[ids],spectrum[ids,j],
                                         features[stage][ids,j],site[ids],True)
                    points["P58_fallback"] = points["P58" if supported else "P58_half"]
                    for key,a in points.items():
                        name = key.replace("P58","P60",1)
                        if name not in out[stage]:
                            out[stage][name] = np.full(r.shape,np.nan)
                        out[stage][name][ids,j] = a
        print(tag,"independent",k,part,len(test),round(rule.g,6),flush=True)
    pd.DataFrame(logs).to_csv(dest/f"calonly_{tag}_roles.csv",index=False)
    for stage,a in out.items():
        score(tag,folder,dest,ctx,stage,a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        a = p.parse_args()
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
