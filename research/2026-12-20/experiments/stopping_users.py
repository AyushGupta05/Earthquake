"""P70. Empirical worst case over common monotone users of a stream of forecasts."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.metrics import metadata
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS,median
from experiments.stop_policy import Family


METHODS = dict(surplus="P18",tilt="P19_min",uncross="P36",revision="P41",
               vote="P49",compact="P58",connections="P66",cuts="P68")


def features(mass,t):
    if mass.ndim!=3 or mass.shape[1:]!=(3,101):
        raise ValueError("Expected three prefix histograms")
    p = np.empty((len(mass),2))
    width = np.empty_like(p)
    for j in (0,1):
        for b in range(0,len(p),16384):
            s = slice(b,b+16384)
            dist = UniformBins(mass[s,j])
            p[s,j] = 1.-dist.prob(t)
            width[s,j] = dist.quantile(.1)-dist.quantile(.9)
    return p,width


def scores(ref,p,w):
    return dict(estimate=ref[:,:2],negative=-ref[:,:2],probability=p,
                sharpness=w,certainty=np.abs(p-.5))


def old(root,tag,t):
    local = tag=="ceed_local"
    part = root/tag
    suffix = "" if local else "_prefix"
    pmf = np.load(part/("mix_identity.npy" if local else "check_mix_prefix.npy"),mmap_mode="r")
    with np.load(part/("actions_m5.npz" if local else "check_prefix_extended.npz")) as z:
        r = z["mix"].astype(float)
        bank = {key:z[key].astype(float) for key in ("P2","eqdgr")}
        if local:
            bank["pool"] = z["pool"].astype(float)
    np.testing.assert_array_equal(r,median(pmf))
    if not local:
        bank["pool"] = median(np.load(part/"check_pool_prefix.npy",mmap_mode="r")).astype(float)
    for name,key in METHODS.items():
        with np.load(part/(name+suffix+".npz")) as z:
            np.testing.assert_array_equal(r,z["mix"])
            bank[key] = z[key].astype(float)
    return r,bank,scores(r,*features(pmf,t))


def fresh(root,tag,t,scale):
    from experiments.fresh_fit import artifact
    from experiments.fresh_split import BUDGETS,prepare
    from experiments.fresh_score import check

    part = root/"fresh"/scale/tag
    roles,_,_ = prepare(root,tag,scale)
    uid = check(part,tag,scale,roles,root/tag)
    with np.load(part/"forecasts_matched.npz") as z:
        r = z["mix"].astype(float)
        bank = {k:z[k].astype(float) for k in ("eqdgr","pool","P58","P66","free15","ordinary")}
    p = np.full((len(r),2),np.nan)
    w = p.copy()
    for role in roles:
        k = role.testfold
        m = len(role.panel)
        q,_ = artifact(part/f"fold{k}","mix",uid,m+len(role.test),BUDGETS[scale].seeds)
        np.testing.assert_array_equal(r[role.test],median(q[m:]))
        p[role.test],w[role.test] = features(q[m:],t)
    return r,bank,scores(r,p,w)


def inputs(root,tag,t,stage):
    three = stage.startswith("three-")
    mode = stage.removeprefix("three-")
    scale = "archive" if mode=="prefix" else mode
    if tag=="ceed_local" and stage!="archive" or tag!="ceed_local" and stage=="archive":
        raise ValueError("Use archive only inside the corrected California workspace")
    if scale=="archive":
        r,bank,z = old(root,tag,t)
    else:
        r,bank,z = fresh(root,tag,t,scale)
    if three:
        from experiments.triplet_score import load_results
        _,x,_,_ = load_results(root,root/"three"/scale/tag,tag,scale)
        # P69 tests generic replays of individually extracted members. Hold the
        # score system fixed even for tiny reconstruction differences in mix.
        if x["mix"].shape!=r.shape:
            raise ValueError("Mismatched three-member bank")
        r = x["mix"]
        bank = {k:x[k] for k in ("pool","eqdgr","free_corrected","P69","P69_graph")}
    return r,bank,z


def hindsight(weighted,inv):
    sums = np.column_stack([np.bincount(inv,weights=d) for d in weighted.T])
    return float(sums.max(1).sum())


def witness(x1,x3,cut):
    """Piecewise-constant minimum 3s score. -inf signals a stop at 1s."""
    if len(cut)!=len(x1):
        raise ArithmeticError("Inconsistent one-second threshold")
    starts = np.r_[0,1+np.flatnonzero(cut[1:]!=cut[:-1])]
    return np.column_stack([x1[starts],np.r_[np.inf,x3[::-1],-np.inf][cut[starts]]])


def apply(rule,s):
    i = np.searchsorted(rule[:,0],s[:,0],side="right")-1
    t = np.where(i<0,np.inf,rule[i,1])
    return np.where(t==-np.inf,0,np.where(s[:,1]>=t,1,2))


def evaluate(target,event,reference,bank,criteria,which,witnesses):
    n = len(target)
    if (not n or target.shape!=(n,) or event.shape!=(n,) or not np.isfinite(target).all()
            or not bank or not criteria):
        raise ValueError("Incomplete study")
    for v in [reference,*bank.values()]:
        if v.shape!=(n,3) or not np.isfinite(v).all():
            raise ValueError("Incomplete forecast")
    _,inv,count = np.unique(event,return_inverse=True,return_counts=True)
    loss = np.abs(reference-target[:,None])
    delta = {name:np.abs(x-target[:,None])-loss for name,x in bank.items()}
    rows = []
    for label,s in criteria.items():
        family = Family(s)
        f,t = np.unique(s[:,0]),np.unique(s[:,1])
        for weighting,w in (("record",np.full(n,1./n)),("event",1./(len(count)*count[inv]))):
            for name,d in delta.items():
                cost = w[:,None]*d
                report = family.solve(cost,True)
                family.confirm(report,cost)
                fixed = cost.sum(0)
                rule = witness(f,t,report.cut)
                np.testing.assert_array_equal(apply(rule,s),report.steps)
                witnesses[f"{name}_{which}_{label}_{weighting}"] = rule
                ct = np.bincount(report.steps,minlength=3)
                row = dict(endpoint=which,weighting=weighting,score=label,method=name,
                       records=n,events=len(count),d1=fixed[0],d3=fixed[1],d5=fixed[2],
                       fixed=fixed.max(),adaptive=report.regret,dual=report.dual,
                       refinement=report.regret-fixed.max(),prophet=cost.max(1).sum(),
                       event_prophet=hindsight(cost,inv),positive=report.positive,flow=report.sent,
                       paths=report.paths,steps=len(rule),stop1=ct[0],stop3=ct[1],stop5=ct[2],
                       rule_sha256=sha256(rule.astype("<f8").tobytes()).hexdigest())
                rows.append(row)
        print(which,label,len(rows),flush=True)
    return rows


def run(root,dest,tag,stage):
    local = tag=="ceed_local"
    src = tag.split("_")[0]
    t = 5 if local else THRESHOLDS[tag]
    y,_,ev,_ = metadata(root/src,src,full=not local)
    r,bank,z = inputs(root,tag,t,stage)
    if r.shape!=(len(y),3):
        raise ValueError("Incorrect number of rows")
    policies,rows = {},[]
    for which,s in (("high",y>=t),("all",slice(None))):
        rows.extend(evaluate(y[s],ev[s],r[s],{k:h[s] for k,h in bank.items()},
                    {k:h[s] for k,h in z.items()},which,policies))
    table = pd.DataFrame(rows)
    table.insert(0,"catalogue",tag)
    table.insert(1,"stage",stage)
    folder = dest/stage
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(root/tag/f"stopping_{stage}.npz",**policies)
    table.to_csv(folder/f"{tag}.csv",index=False,float_format="%.16g")
    print(table[table.weighting=="record"].groupby(["method","endpoint"])[
           ["fixed","adaptive","prophet"]].max().round(7).to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/stopping"))
    p.add_argument("--stage",required=True,choices=("prefix","pilot","full","archive",
                   "three-prefix","three-pilot","three-full"))
    a = p.parse_args()
    for tag in a.tags:
        run(a.root,a.dest,tag,a.stage)
