"""P71. Fit the time game on training panels only, then evaluate every held-out row."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fresh_fit import read,token
from experiments.fresh_score import check,masses
from experiments.fresh_split import BUDGETS,prepare
from experiments.head_panel import read_heads
from experiments.ledger import context,record
from experiments.paired_profiles import comparisons
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,THRESHOLDS,median
from experiments.replay_identity import file_id
from experiments.screen import HEADS,read as historical
from experiments.stopping_users import inputs,evaluate
from experiments.time_bank import MODES,apply,train
from experiments.triplet_run import archive_roles


STAGES = ("prefix","pilot","full","archive","three-prefix","three-pilot","three-full")


def pool(bank,ix):
    sl = np.asarray(bank["mix"][ix],float).copy()
    for h in HEADS[1:]:
        sl += bank[h][ix]
    return sl/len(HEADS)


def pool_reference(p,tag):
    """Match the archived comparator. California P03 stored an unrounded quantile."""
    if tag != "ceed_local":
        return median(p)
    flat = p.reshape(-1,p.shape[-1])
    out = np.empty(len(flat))
    for start in range(0,len(flat),8192):
        ix = slice(start,start+8192)
        out[ix] = UniformBins(flat[ix]).quantile(.5)
    return out.reshape(p.shape[:-1])


def assignments(root,tag,ctx,t,scale):
    if scale=="archive":
        return archive_roles(root/tag,ctx,t),None
    roles,_,good = prepare(root,tag,scale)
    ctx["keep"] = good
    return roles,check(root/"fresh"/scale/tag,tag,scale,roles,root/tag)


def triplet(root,tag,scale,role):
    base = root/"three"/scale/tag
    k = role.testfold
    folder = base/f"fold{k}"
    run = token(read(base/"run.json"))
    path = folder/"single_mix.npz"
    info = read(folder/"single_mix.json")
    if (info["k"]!=k or info["run"]!=run or info["sha256"]!=file_id(path)):
        raise ValueError("Unrecognized single-member calibration")
    with np.load(path) as z:
        if z["run"].item()!=run or z["fold"].item()!=k:
            raise ValueError("Different member")
        np.testing.assert_array_equal(z["ix"],role.panel)
        mix = z["mass"]
    q = np.load(folder/"pooled.npy",mmap_mode="r")
    with np.load(folder/"members.npz") as z:
        r,e = z["r"],z["e"]
    n = len(role.panel)
    total = n+len(role.test)
    if (q.shape!=(total,3,101) or r.shape!=(total,3) or e.shape!=r.shape
            or mix.shape!=(n,3,101)):
        raise ValueError("Incomplete three-member replay")
    return (q[:n],mix,r[:n],e[:n]),(q[n:],r[n:],e[n:])


def bank_data(root,tag,role,scale,r,eq,uid):
    k,te = role.testfold,role.test
    path = root/tag
    if scale=="archive":
        bank,ix,w = read_heads(path,k,tag=="ceed_local")
        np.testing.assert_array_equal(ix,role.panel)
        np.testing.assert_array_equal(w,role.weights)
        if tag=="ceed_local":
            pred = pool(historical(path),te)
        else:
            pred = np.load(path/"check_pool_prefix.npy",mmap_mode="r")[te]
    else:
        folder = root/"fresh"/scale/tag/f"fold{k}"
        raw,_ = masses(folder,uid,BUDGETS[scale],role,False)
        n = len(role.panel)
        bank = {h:raw[h][:n] for h in HEADS}
        pred = pool(raw,slice(n,None))
        np.testing.assert_array_equal(r[te],median(raw["mix"][n:]))
        np.testing.assert_array_equal(eq[te],median(raw["eqdgr"][n:]))
    return (pool(bank,slice(None)),bank["mix"],median(bank["mix"]),median(bank["eqdgr"])),(
            pred,r[te],eq[te])


def fit(root,tag,stage,ctx,t,r,controls,dest):
    three = stage.startswith("three-")
    scale = stage.removeprefix("three-")
    if scale=="prefix":
        scale = "archive"
    roles,uid = assignments(root,tag,ctx,t,scale)
    folder = root/tag/("game_"+stage)
    folder.mkdir(parents=True,exist_ok=True)
    y = ctx["y"]
    out = {key:np.full((len(y),3),np.nan) for key in (*MODES,"internal")}
    seen = np.zeros(len(y),int)
    fits = []
    for role in roles:
        k,ix,te = role.testfold,role.panel,role.test
        if ((ctx["fold"][te]!=k).any() or np.intersect1d(ctx["seq"][ix],ctx["seq"][te]).size
                or np.unique(te).size!=len(te)):
            raise ValueError("Invalid training and testing assignments")
        if three:
            cal,test = triplet(root,tag,scale,role)
        else:
            cal,test = bank_data(root,tag,role,scale,r,controls["eqdgr"],uid)
        logs,coeff,certs = train(*cal,t,y[ix],role.weights)
        rows = [dict(catalogue=tag,stage=stage,fold=k,**row) for row in logs]
        fits.extend(rows)
        save(folder,f"witness{k}",**certs)
        np.testing.assert_array_equal(pool_reference(test[0],tag),controls["pool"][te])
        pred = apply(*test,t,coeff)
        out["internal"][te] = test[1]
        for name,q in pred.items():
            out[name][te] = q
        seen[te] += 1
        print(tag,stage,k,"iterations",[(a["method"],a["iterations"],round(a["gap"],6))
                                       for a in logs],flush=True)
        del cal,test,certs
    if np.any(seen!=1) or any(not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Incomplete or duplicated decisions")
    if not three:
        np.testing.assert_array_equal(out.pop("internal"),r)
    pd.DataFrame(fits).to_csv(dest/f"{tag}_fits.csv",index=False,float_format="%.16g")
    save(folder,"predictions",mix=r,**out)
    return out,folder


def score(tag,stage,ctx,r,controls,out,dest):
    three = stage.startswith("three-")
    prior = "P69" if three else "P58"
    refs = dict(mix=r,pool=controls["pool"],eqdgr=controls["eqdgr"])
    refs[prior] = controls[prior]
    if "internal" in out:
        refs["internal"] = out["internal"]
    if "free15" in controls:
        refs["free15"] = controls["free15"]
    table = []
    for name in MODES:
        for j,d in enumerate(DURATIONS):
            row = record(tag,name,d,out[name][:,j],r[:,j],ctx)
            row.update(stage=stage,models=3 if three else 15,historical="prefix" in stage)
            table.append(row)
    ledger = pd.DataFrame(table)
    ledger.to_csv(dest/f"{tag}_ledger.csv",index=False,float_format="%.16g")
    pairs = pd.DataFrame(comparisons(tag,ctx,{**refs,**out},list(MODES),list(refs)))
    pairs.insert(1,"stage",stage)
    pairs.to_csv(dest/f"{tag}_paired.csv",index=False,float_format="%.16g")
    print(ledger.groupby("method").agg(passed=("point_pass","sum"),band=("band_pass","sum"),
               mean=("d_MAE","mean"),tail=("d_tail","mean")),flush=True)


def run(root,dest,tag,stage):
    t = CUTOFF[tag]
    ctx = context(tag,root)
    r,controls,criteria = inputs(root,tag,t,stage)
    dest = dest/stage
    dest.mkdir(parents=True,exist_ok=True)
    out,folder = fit(root,tag,stage,ctx,t,r,controls,dest)
    score(tag,stage,ctx,r,controls,out,dest)
    policies,rows = {},[]
    prior = "P69" if stage.startswith("three-") else "P58"
    bank = {prior:controls[prior],**out}
    for which,ix in (("high",ctx["high"]),("all",slice(None))):
        rows.extend(evaluate(ctx["y"][ix],ctx["ev"][ix],r[ix],{k:v[ix] for k,v in bank.items()},
                       {k:v[ix] for k,v in criteria.items()},which,policies))
    save(folder,"users",**policies)
    pd.DataFrame(rows).assign(catalogue=tag,stage=stage).to_csv(
               dest/f"{tag}_users.csv",index=False,float_format="%.16g")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/game"))
    p.add_argument("--stage",choices=STAGES,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(a.root,a.dest,tag,a.stage)
