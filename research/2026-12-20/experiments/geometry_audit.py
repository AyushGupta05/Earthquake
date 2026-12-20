"""P28. Attribution, equal-network controls and strict waveform replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.coverage_audit import study_sample,load
from experiments.decision import CUTOFF
from experiments.directional import load as directions
from experiments.geometry_fit import auxiliary,identity
from experiments.geometry_policy import fit,matrices,FREE,POOL
from experiments.ledger import context,record
from experiments.projection import UniformBins
from experiments.replay import median,DURATIONS
from experiments.single_audit import panel


def models(name):
    if name.startswith("path_"):
        return 0
    return 15 if name.startswith("P28_pool") else 3


def evaluate(tag,stage,values,ctx,folder,dest):
    suffix = "" if stage=="archive" else "_"+stage
    rows = []
    r = values["mix"]
    for key,a in values.items():
        if key=="mix":
            continue
        if a.shape!=r.shape or not np.isfinite(a).all():
            raise ValueError("Missing geometry scores")
        if key.endswith(("_up","_two")):
            t = CUTOFF[tag]
            if any(((a>=z)!=(r>=z)).any() for z in (3.95,t-.05,t)):
                raise ArithmeticError("Threshold crossed")
            if key.endswith("_up") and (a<r).any():
                raise ArithmeticError("Tail protection missing")
        for j,d in enumerate(DURATIONS[:a.shape[1]]):
            row = record(tag,key,d,a[:,j],r[:,j],ctx)
            row["models"] = models(key)
            rows.append(row)
    save(folder,"geometry"+suffix,**values)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"ledger_{tag}_geometry{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,table.groupby("method").agg(passed=("point_pass","sum"),
        worst=("d_MAE","max"),avg=("pct_all","mean"),high=("pct_high","mean"),
        profile=("profile_pass","sum"),bands=("band_pass","sum")).round(6).to_string(),flush=True)


def run(tag,root,dest,stages):
    if not stages or len(stages)!=len(set(stages)):
        raise ValueError("Check requested stages")
    ctx = context(tag,root)
    t = CUTOFF[tag]
    src = tag.split("_")[0]
    base,folder = root/src,root/tag
    y,fold,seq = (ctx[k] for k in ("y","fold","seq"))
    spec,station = study_sample(tag,root,ctx)
    u = directions(base,len(y))
    stamp = identity(base,src=="chile")
    data,out = {},{}
    for stage in stages:
        pool,ref,features = load(tag,root,stage,station,len(y),spec)
        name = "mix_identity.npy" if stage=="archive" else f"check_mix_{stage}.npy"
        mix = np.load(folder/name,mmap_mode="r")
        np.testing.assert_array_equal(median(mix),ref)
        q = directions(base,len(y),True) if stage=="trigger" else u
        data[stage] = pool,ref,features,mix,q
        out[stage] = {"mix":ref}
    notes = []
    for k in range(5):
        tr,w,r,p = panel(folder,k,fold,tag.endswith("_local"))
        with np.load(folder/"pricing"/f"panel{k}.npz") as q:
            h = q["p"]
        te = np.flatnonzero(fold==k)
        if np.intersect1d(seq[tr],seq[te]).size:
            raise ValueError("Calibration leakage")
        for j in range(max(v[1].shape[1] for v in data.values())):
            d = DURATIONS[j]
            with np.load(base/"geometry"/f"f{k}_s{d}.npz") as q:
                if str(q["stamp"])!=stamp or int(q["fold"])!=k or int(q["seconds"])!=d:
                    raise ValueError("Inconsistent geometry signatures")
                for key,values in (("tr",tr),("te",te),("w",w)):
                    np.testing.assert_array_equal(values,q[key])
                cal = q["cal"]
                estimates = {stage:q["trigger" if stage=="trigger" else "deploy"]
                             for stage,v in data.items() if j<v[1].shape[1]}
            learned = {}
            for is_pool,raw in ((False,p),(True,h)):
                f = UniformBins(raw[:,j])
                x = matrices(f,r[:,j],t,spec[tr,j],station[tr],u[tr,j],cal,is_pool)
                for name in (POOL if is_pool else FREE):
                    model = fit(name,f,r[:,j],t,x[name],y[tr],w,seq[tr])
                    for key,(mode,(i,l,a)) in model.decisions.items():
                        notes.append(dict(catalogue=tag,fold=k,seconds=d,method=key,mode=mode,
                            first=i,second=l,rate=a,abstain=i==-1 and (l==-1 or a==0.)))
                    learned[name] = model
            for stage,a in estimates.items():
                pool,ref,features,mix,clocks = data[stage]
                for start in range(0,len(te),8192):
                    part = slice(start,start+8192)
                    ix = te[part]
                    b,s,c = ref[ix,j],features[ix,j],clocks[ix,j]
                    pts = {"path_"+name:v[:,-1] for name,v in auxiliary(c,s,a[part]).items()}
                    for is_pool,raw in ((False,mix[ix,j]),(True,pool(ix,j))):
                        f = UniformBins(raw)
                        vectors = matrices(f,b,t,s,station[ix],c,a[part],is_pool)
                        for name,view in vectors.items():
                            pts.update(learned[name].apply(f,b,view))
                    for key,z in pts.items():
                        if key not in out[stage]:
                            out[stage][key] = np.full(ref.shape,np.nan)
                        out[stage][key][ix,j] = z
            print(tag,"geometry",k,d,flush=True)
    suffix = "" if "archive" in stages else "_"+"_".join(stages)
    pd.DataFrame(notes).to_csv(dest/f"geometry_{tag}_choice{suffix}.csv",index=False)
    for stage,values in out.items():
        evaluate(tag,stage,values,ctx,folder,dest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",default=["archive"],choices=("archive","prefix","trigger"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
