"""P67. Fit only on the disjoint calibration panel, predict all outer rows, then score."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact,keys,train,write
from experiments.connectivity import fit,policy
from experiments.connectivity_audit import ordinary
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.fresh_fit import artifact,read,token
from experiments.fresh_split import BUDGETS,prepare,source_id
from experiments.ledger import context,record
from experiments.paired_profiles import comparisons
from experiments.peer import motion
from experiments.replay import DURATIONS,THRESHOLDS,median
from experiments.replay_identity import file_id
from experiments.screen import HEADS


MAIN = ("P58","P66")
CONTROLS = ("mix","pool","eqdgr","ordinary","mixdgr","free15")


def check(run,tag,scale,roles,base):
    cfg = read(run/"run.json")
    if (cfg["protocol"]!=67 or cfg["tag"]!=tag or cfg["scale"]!=scale
            or token(cfg["budget"])!=token(asdict(BUDGETS[scale]))
            or cfg["assignment"]!=[r.describe() for r in roles]
            or cfg["source"]!=source_id(base)):
        raise ValueError("Disagreement about folds, inputs or training scale")
    return token(cfg)


def masses(folder,uid,budget,role,free):
    n = len(role.panel)+len(role.test)
    records,bank = [],{}
    for label in (*HEADS,"free15") if free else HEADS:
        seeds = budget.seeds+budget.more if label=="free15" else budget.seeds
        q,info = artifact(folder,label,uid,n,seeds)
        bank[label] = q
        for seed in seeds:
            if label=="free15" and seed in budget.seeds:
                continue
            a = info["models"][str(seed)]
            if len(a["losses"])!=budget.epochs or not np.isfinite(a["losses"]).all():
                raise ValueError("Incomplete likelihood history")
            records.append(dict(fold=role.testfold,head="mix" if label=="free15" else label,
                    seed=seed,rows=len(role.train),epochs=budget.epochs,parameters=a["parameters"],
                    start=a["losses"][0],end=a["losses"][-1],sha256=a["sha256"],
                    ensemble=label,outputs=info["sha256"]))
    return bank,records


def calibrate(tag,role,draws,data,cache):
    """The caller restricts both distributions and features to the panel."""
    k = role.testfold
    y,w,seq,event,site,station,spec,u = data
    t = THRESHOLDS[tag]
    meta = train(tag,k,draws,y,w,seq,event,site,station,spec,u)
    links = {a:fit(event,site,y>=t,w,a) for a in (.5,1.,2.)}
    meta.update(protocol=67,connectivity=links[1.].c)
    path = cache/f"fold{k}"/"compact.json.gz"
    write(path,meta)
    model = Compact(path,tag,k,(Path(".cache/station_trees.dylib").exists() or
                              Path(".cache/station_trees.so").exists()))
    p = np.mean([draws[name] for name in HEADS],axis=0,dtype=float).astype("f4")
    r = median(draws["mix"])
    students,rows = {},[]
    for j,d in enumerate(DURATIONS):
        students[d],step = ordinary(p[:,j],r[:,j],t,y,w,seq,None)
        first,second,rate = meta["seconds"][str(d)]["choice"]
        c = links[1.].c
        rows.append(dict(fold=k,part=role.calfold,seconds=d,panel=len(y),
                  high=int((y>=t).sum()),high_seq=len(np.unique(seq[y>=t])),
                  g=model.g,c=c,gamma=max(model.g,c*c),step=step,first=first,second=second,
                  share=rate,site_count=len(model.epochs[d].moves),rule_sha256=file_id(path)))
    return model,links,students,rows


def points(model,links,students,signals,bank,n,ids,begin,end,j):
    site,station,spec,u = signals
    d = DURATIONS[j]
    row = ids[begin:end]
    part = slice(n+begin,n+end)
    masses = {key:q[part,j] for key,q in bank.items()}
    r = median(masses["mix"]).astype(float)
    pool = np.mean([masses[h] for h in HEADS],axis=0,dtype=float)
    controls = {key:median(q).astype(float) for key,q in masses.items()}
    controls.update(pool=median(pool).astype(float),ordinary=students[d](pool,r))
    places = site[row]
    z = model.pooled(pool,r,d,station[row],spec[row,j],u[row,j],places,True)
    offsets = model.epochs[d].moves
    a = np.array([offsets.get(v,0.) for v in places])
    graph = policy(z["P58_anchor"],z["P58_tilt"],model.g,a,places,links,r,THRESHOLDS[model.tag])
    controls.update(z)
    controls.update({key:graph[key] for key in ("P66","P66_alarm","P66_site","P66_weight",
                                                   "P66_direct","P66_local","P66_heavy")})
    return controls


def score(tag,scale,ctx,decisions,dest):
    if scale=="smoke":
        raise ValueError("No benchmark estimates for smoke tests")
    y = ctx["y"]
    high = ctx["high"]
    refs = [k for k in CONTROLS if k in decisions]
    rows = []
    for key,q in decisions.items():
        for j,d in enumerate(DURATIONS):
            r = decisions["mix"][:,j]
            row = record(tag,key,d,q[:,j],r,ctx)
            row.update(historical=False,scale=scale,models=3 if key in HEADS else 15)
            joint = True
            for name in refs:
                err = abs(q[:,j]-y)-abs(decisions[name][:,j]-y)
                dm,dh = err.mean(),err[high].mean()
                row["d_"+name+"_MAE"],row["d_"+name+"_tail"] = dm,dh
                if name in ("mix","pool","eqdgr","ordinary"):
                    joint = bool(joint and dm<=0. and dh<0.)
            row.update(all_four=joint)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"{tag}_ledger.csv",index=False,float_format="%.16g")
    pair = {k:decisions[k] for k in (*MAIN,*refs)}
    tests = pd.DataFrame(comparisons(tag,ctx,pair,MAIN,[*refs,*MAIN]))
    tests.to_csv(dest/f"{tag}_paired.csv",index=False)
    print(table[table.method.isin((*MAIN,"pool","eqdgr","free15","ordinary"))][
          ["method","seconds","MAE","tail_MAE","d_MAE","d_tail","point_pass","all_four"]
          ].round(7).to_string(index=False),flush=True)


def run(tag,scale,root,out,dest,free):
    cache = out/scale/tag
    stage = ("matched" if free else "primary")
    dest = dest/scale/stage
    if scale!="smoke":
        dest.mkdir(exist_ok=True,parents=True)
    roles,splits,good = prepare(root,tag,scale)
    uid = check(cache,tag,scale,roles,root/tag)
    ctx = context(tag,root)
    ctx["keep"] = good
    spec,station = study_sample(tag,root,ctx)
    u,_ = motion(root/tag,len(station))
    with np.load(root/tag/"meta.npz") as z:
        site = keys(ctx["station"],z["family"])
    signals = site,station,spec,u
    y,group,ev = (ctx[name] for name in ("y","seq","ev"))
    banklog,fitlog,arrays = [],[],{}
    seen = np.zeros(len(y),np.int8)
    for role in roles:
        k,ix,test = role.testfold,role.panel,role.test
        bank,info = masses(cache/f"fold{k}",uid,BUDGETS[scale],role,free)
        banklog.extend(info)
        draws = {name:bank[name][:len(ix)] for name in HEADS}
        data = (y[ix],role.weights,group[ix],ev[ix],site[ix],station[ix],spec[ix],u[ix])
        model,support,trees,rows = calibrate(tag,role,draws,data,cache)
        fitlog.extend(rows)
        seen[test] += 1
        for j in range(3):
            for b in range(0,len(test),8192):
                a = points(model,support,trees,signals,bank,len(ix),test,b,b+8192,j)
                for key,value in a.items():
                    if key not in arrays:
                        arrays[key] = np.full((len(y),3),np.nan)
                    arrays[key][test[b:b+8192],j] = value
        print(tag,scale,stage,"fold",k,"test rows",len(test),flush=True)
    mask = seen>0
    if ((seen>1).any() or (not mask.all() and scale!="smoke")
            or any(not np.isfinite(a[mask]).all() for a in arrays.values())):
        raise ArithmeticError("Missing, nonfinite or duplicated fresh scores")
    for name in MAIN:
        t = THRESHOLDS[tag]
        if ((arrays[name+"_alarm"][mask]>=t)!=(arrays["mix"][mask]>=t)).any():
            raise ArithmeticError("Alarm side changed")
    save(cache,"forecasts_"+stage,**arrays)
    if scale=="smoke":
        print("Smoke only. No scientific comparisons recorded.",flush=True)
        return
    splits.to_csv(dest/f"{tag}_splits.csv",index=False)
    pd.DataFrame(banklog).to_csv(dest/f"{tag}_network.csv",index=False)
    pd.DataFrame(fitlog).to_csv(dest/f"{tag}_decisions.csv",index=False)
    score(tag,scale,ctx,arrays,dest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(THRESHOLDS))
    p.add_argument("--scale",choices=tuple(BUDGETS),required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--out",type=Path,default=Path(".cache/fresh"))
    p.add_argument("--dest",type=Path,default=Path("results/fresh"))
    p.add_argument("--primary-only",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in a.tags:
            run(name,a.scale,a.root,a.out,a.dest,not a.primary_only)
