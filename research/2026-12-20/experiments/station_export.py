"""Save fold-specific decision files, then verify their action on held-out posteriors."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.decision import CUTOFF,load_decision
from experiments.metrics import metadata,summarize
from experiments.ordered_budget import fit_rule
from experiments.projection import UniformBins
from experiments.quantile_rule import calibration
from experiments.replay import DURATIONS
from experiments.screen import read
from experiments.station import Rules


def raw_features(folder):
    with np.load(folder/"meta.npz") as z:
        st=z["static"]
        if "sta_lat" in z:
            st=np.column_stack([st,z["sta_lat"],z["sta_lon"]])
        return torch.from_numpy(np.nan_to_num(st.astype("f4")))


def export(tag,study,root,dest):
    t=CUTOFF[tag]
    src=tag.split("_")[0]
    folder=root/tag
    y,fold,_,_=metadata(root/src,src,full=src!="ceed")
    sta=raw_features(root/src)
    scheme="3.4" if tag=="geofon_local" else "3.0"
    hashes={n:sha256((study/n).read_bytes()).hexdigest() for n in ("models.py","common.py")}
    hashes["std"]=sha256((study.parent/"train_std_full.npy").read_bytes()).hexdigest()
    cfg=dict(version=1,catalogue=tag,threshold=t,distance_maxlog=scheme,study=hashes,folds={})
    for f in range(5):
        tr=fold!=f
        mean=sta[tr].mean(0)
        std=sta[tr].std(0).clamp_min(1.e-3)
        entry=dict(mean=mean.tolist(),std=std.tolist(),train_prior=float(((y[tr]>=t).sum()+.5)/(tr.sum()+1.)),
                   seconds={})
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            ix,w,r,p=[z[k] for k in ("ix","weight","r","p")]
        if (fold[ix]==f).any():
            raise ArithmeticError("Unexpected evaluation row")
        for j,sec in enumerate(DURATIONS):
            evidence=calibration(UniformBins(p[:,j]),r[:,j].astype(float),t)
            params,_=fit_rule(evidence,y[ix],w)
            entry["seconds"][str(sec)]=dict(policy=asdict(load_decision(dest,tag,f,sec)),
                P11=asdict(params.nominal),P13=asdict(params.rank) if params.active else None)
        cfg["folds"][str(f)]=entry
    path=dest/f"station_{tag}.json"
    path.write_text(json.dumps(cfg,default=lambda v:v.tolist(),allow_nan=False,indent=2)+"\n")
    return path


def check(path,tag,root,dest):
    src=tag.split("_")[0]
    folder=root/tag
    y,fold,event,seq=metadata(root/src,src,full=src!="ceed")
    heads=read(folder)
    with np.load(folder/"order_budget.npz") as z:
        expected={name:z[name] for name in ("P11","P13")}
    if src!="ceed" and not tag.endswith("_local"):
        with np.load(folder/"actions.npz") as z:
            expected.update(mix=z["mix"],P1=z["P1"])
    for k in ("P3","P5"):
        expected[k]=np.load(folder/f"{k}.npy",mmap_mode="r")
    rows=[]
    for f in range(5):
        rule=Rules(path,tag,f)
        ids=np.flatnonzero(fold==f)
        for j,sec in enumerate(DURATIONS):
            worst={k:0. for k in expected}
            for i in range(0,len(ids),8192):
                take=ids[i:i+8192]
                a=rule.correct({k:v[take,j] for k,v in heads.items()},sec)
                for key,v in expected.items():
                    worst[key]=max(worst[key],float(np.max(abs(a[key]-v[take,j]))))
            if max(worst.values())>2.e-8:
                raise ArithmeticError((tag,f,sec,worst))
            rows.append(dict(catalogue=tag,fold=f,seconds=sec,n=len(ids),**worst))
        print(tag,"checked",f,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(dest/f"station_check_{tag}.csv",index=False)
    print(df[list(expected)].max().to_dict())


def strict(path,tag,root,dest):
    """Read only the saved strict reference and probability pool after replay."""
    t=CUTOFF[tag]
    folder=root/tag
    y,fold,event,seq=metadata(folder,tag)
    from experiments.quantile_rule import apply
    from experiments.guard_audit import cvar_band
    records=[]
    for stage in (["prefix","trigger"] if tag=="chile" else ["prefix"]):
        pool=np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r")
        with np.load(folder/f"check_{stage}_extended.npz") as z:
            r=z["mix"].astype(float)
        out=np.full_like(r,np.nan)
        for f in range(5):
            rules=Rules(path,tag,f)
            ids=np.flatnonzero(fold==f)
            for j,sec in enumerate(DURATIONS[:r.shape[1]]):
                entry=rules.tables[sec][1]
                for i in range(0,len(ids),8192):
                    take=ids[i:i+8192]
                    a=r[take,j]
                    out[take,j]=apply(UniformBins(pool[take,j]),a,t,entry) if entry is not None else a
        np.save(folder/f"strict_{stage}_P13.npy",out)
        for j,sec in enumerate(DURATIONS[:r.shape[1]]):
            a,b=out[:,j],r[:,j]
            if (a<b).any() or any(((a>=z)!=(b>=z)).any() for z in (3.95,t-.05,t)):
                raise ArithmeticError("Protected boundary")
            metrics=summarize(y,event,seq,t,a,b)
            band=cvar_band(abs(y-a),abs(y-b))
            records.append(dict(catalogue=tag,stage=stage,seconds=sec,method="P13",**metrics,**band,
                                point_pass=metrics["d_MAE"]<=0 and metrics["d_tail"]<0))
    pd.DataFrame(records).to_csv(dest/f"strict_budget_{tag}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stage",choices=("all","export","strict"),default="all")
    a=p.parse_args()
    for tag in a.catalogues:
        if a.stage!="strict":
            file=export(tag,a.study,a.root,a.dest)
            check(file,tag,a.root,a.dest)
        if a.stage!="export" and not tag.endswith("_local"):
            strict(a.dest/f"station_{tag}.json",tag,a.root,a.dest)
