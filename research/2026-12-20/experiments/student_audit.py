"""P25. Matched three-mixture inference and a larger posterior control."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.coverage_audit import study_sample,load
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.probe import design
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.single_audit import panel
from experiments.student import learn,PRICES


def models(name):
    return 15 if name.startswith("P25_pool") else 3


def score(tag,ctx,values,stage,folder,dest):
    suffix = "" if stage=="archive" else "_"+stage
    t,ref = CUTOFF[tag],values["mix"]
    rows = []
    for name,a in values.items():
        if name=="mix":
            continue
        if a.shape!=ref.shape or not np.isfinite(a).all():
            raise ValueError("Incomplete prediction bank")
        if "_up" in name or "_two" in name:
            if any(((ref>=u)!=(a>=u)).any() for u in (3.95,t-.05,t)):
                raise ArithmeticError("Protected decisions changed")
            if "_up" in name and (a<ref).any():
                raise ArithmeticError("Unprotected high values")
        for j in range(a.shape[1]):
            entry = record(tag,name,DURATIONS[j],a[:,j],ref[:,j],ctx)
            entry["models"] = models(name)
            rows.append(entry)
    if ref.shape[1]==3:
        np.testing.assert_array_equal(values["P25_future"][:,2],values["P25"][:,2])
    save(folder,"student"+suffix,**values)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"ledger_{tag}_student{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,table.groupby("method").agg(passed=("point_pass","sum"),
          max_mean=("d_MAE","max"),mean=("pct_all","mean"),high=("pct_high","mean"),
          alarms=("new_false","sum"),harms=("tail_harmed","sum")).round(6).to_string(),flush=True)


def audit(menus,y,t,importance):
    h = y>=t
    coef = np.where(h[:,None],PRICES,1.)*importance
    raw = (np.abs(menus["P25_raw"]-y[:,None])*coef).sum(1)
    for name,a in menus.items():
        losses = (np.abs(a-y[:,None])*coef).sum(1)
        bad = (np.diff(a,axis=1)<-1.e-9).any(1)
        if (name!="P25_raw" and bad.any()) or (name=="P25_end" and (losses>raw+1.e-8).any()):
            raise ArithmeticError("Ordered forecast guarantee failed")
        yield dict(method=name,n=len(y),crossings=bad.sum(),weighted=losses.sum(),
                  worse=(losses>raw+1.e-8).sum(),better=(losses<raw-1.e-8).sum())


def run(tag,root,dest,stages):
    if not stages or len(stages)!=len(set(stages)):
        raise ValueError("Check input stages")
    folder = root/tag
    ctx = context(tag,root)
    y,fold,group = (ctx[k] for k in ("y","fold","seq"))
    t = CUTOFF[tag]
    spec,static = study_sample(tag,root,ctx)
    banks,pts = {},{}
    for stage in stages:
        pool,r,x = load(tag,root,stage,static,len(y),spec)
        source = "mix_identity.npy" if stage=="archive" else f"check_mix_{stage}.npy"
        mix = np.load(folder/source,mmap_mode="r")
        np.testing.assert_array_equal(median(mix),r)
        banks[stage] = pool,r,x,mix
        pts[stage] = dict(mix=r)
    logs,checks,plans = [],[],[]
    for k in range(5):
        tr,w,r,p = panel(folder,k,fold,tag.endswith("_local"))
        with np.load(folder/"pricing"/f"panel{k}.npz") as q:
            teacher = q["p"]
        ix = np.flatnonzero(fold==k)
        if np.intersect1d(group[tr],group[ix]).size:
            raise ValueError("Calibration overlap")
        for j in range(max(v[1].shape[1] for v in banks.values())):
            sec = DURATIONS[j]
            key = dict(catalogue=tag,fold=k,seconds=sec)
            free,pooled = UniformBins(p[:,j]),UniformBins(teacher[:,j])
            def features(v):
                return design(v,r[:,j],t,spec[tr,j],static[tr])["P15"]
            later = UniformBins(teacher[:,2]) if j!=2 else None
            package,log = learn(free,r[:,j],t,features(free),pooled,features(pooled),
                                y[tr],w,group[tr],later)
            logs.extend(dict(**key,**row) for row in log)
            for name,(source,mode,(i,l,ratio)) in package.rules.items():
                plans.append(dict(**key,method=name,source=source,protection=mode,
                   first=i,second=l,rate=ratio,abstain=i==-1 and (l==-1 or not ratio)))
            for stage,(pool,ref,x,mix) in banks.items():
                if j>=ref.shape[1]:
                    continue
                for start in range(0,len(ix),16384):
                    te = ix[start:start+16384]
                    f,h,b = UniformBins(mix[te,j]),UniformBins(pool(te,j)),ref[te,j]
                    xf = design(f,b,t,x[te,j],static[te])["P15"]
                    xh = design(h,b,t,x[te,j],static[te])["P15"]
                    outputs,menus = package.predict(f,b,xf,h,xh,True)
                    for name,a in outputs.items():
                        if name not in pts[stage]:
                            pts[stage][name] = np.full(ref.shape,np.nan)
                        pts[stage][name][te,j] = a
                    checks.extend(dict(**key,stage=stage,**row) for row in
                                  audit(menus,y[te],t,package.models["P25_raw"].low))
            print(tag,"student",k,sec,flush=True)
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    for name,table in (("fit",pd.DataFrame(logs)),("choice",pd.DataFrame(plans)),
            ("menu",pd.DataFrame(checks).groupby(["catalogue","fold","seconds","stage","method"],
                                                  as_index=False).sum())):
        table.to_csv(dest/f"student_{tag}_{name}{suffix}.csv",index=False)
    for stage,out in pts.items():
        score(tag,ctx,out,stage,folder,dest)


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
