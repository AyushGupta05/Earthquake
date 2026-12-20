"""P66. Matched ordinary booster, compact replay and graph support on both calibrations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact,filename,keys
from experiments.compact_split import roles
from experiments.connectivity import fit,policy
from experiments.cost_audit import save
from experiments.coverage_audit import load,study_sample
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.peer import motion
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.residual import refit,select,predict
from experiments.residual_audit import predictors
from experiments.screen import read
from experiments.single_sequence import partitions
from experiments.stops_audit import pool_estimate
from experiments.training_panel import stratify


def parts(tag,ctx,folder,dest,independent):
    y,t = ctx["y"],CUTOFF[tag]
    group,fold = ctx["seq"],ctx["fold"]
    if not independent:
        for k in range(5):
            with np.load(folder/"pricing"/f"panel{k}.npz") as z:
                ix,w,p,r = [z[key] for key in ("ix","weight","p","r")]
            test = np.flatnonzero(fold==k)
            if (np.unique(ix).size!=len(ix) or ix.min()<0 or ix.max()>=len(fold)
                    or np.intersect1d(group[test],group[ix]).size):
                raise ValueError("Invalid shared training calibration panel")
            yield k,-1,test,ix,w,p,r,filename(dest,tag,k)
        return

    def split():
        if tag!="instance":
            yield from roles(fold,group,y,t)
            return
        part = partitions(fold,group)
        for k in range(5):
            for j in np.unique(part[fold==k]):
                test = np.flatnonzero((fold==k)&(part==j))
                cal = np.flatnonzero((fold==k)&(part!=j))
                ix,w = stratify(cal,y[cal],t,24000,86000+3*k+j) if j>=0 else (None,None)
                yield k,j,test,cal,ix,w

    heads = read(folder)
    for k,j,test,cal,ix,w in split():
        if ix is None:
            if len(cal):
                raise ValueError("Unexpected unsupported subset")
            yield k,j,test,None,None,None,None,None
            continue
        if (np.intersect1d(group[ix],group[test]).size or (fold[ix]!=k).any()
                or not np.isclose(len(cal),w.sum())):
            raise ValueError("Contaminated calibration subpanel")
        p = np.mean([a[ix] for a in heads.values()],axis=0,dtype=float).astype("f4")
        r = median(heads["mix"][ix])
        yield k,j,test,ix,w,p,r,folder/"held_compact"/f"f{k}_p{j}.json.gz"


def ordinary(pool,r,t,y,w,group,step):
    f = UniformBins(pool)
    r = r.astype(float)
    x = predictors(f,r,t)
    if step is None:
        def split(tr,va):
            return x[tr],r[tr],x[va],r[va]
        step = select(y,t,group,w,1.,split,True)["ordinary"][1]
    if step not in (0.,.25,.5,.75,1.):
        raise ValueError("Ordinary residual step is missing")
    settings = dict(ordinary=("ordinary",step,False))
    bank = refit(x,y,r,w,t,1.,settings)
    def serve(a,b):
        return predict(bank,settings,predictors(UniformBins(a),b,t),b,t,True)["ordinary"]
    return serve,step


def score(tag,dest,root,ctx,stage,independent,out):
    folder = root/tag
    y,high,t = ctx["y"],ctx["high"],CUTOFF[tag]
    suffix = "" if stage=="archive" else "_"+stage
    stem = "compact" if not independent else "calonly"
    # Trigger P60 is optional, and not run unless its source file exists.
    base = "P58" if not independent else "P63_pool" if tag=="instance" else "P60"
    with np.load(folder/f"{stem}{suffix}.npz") as z:
        np.testing.assert_allclose(out["P58"],z[base],atol=1.e-10,rtol=0.)
    if not independent and not suffix:
        with np.load(folder/"students.npz") as z:
            np.testing.assert_allclose(out["ordinary"],z["ordinary"],atol=1.e-10,rtol=0.)
    source = "actions_m"+str(t) if tag.endswith("_local") else "actions"
    source = "check_"+stage+"_extended" if suffix else source
    with np.load(folder/(source+".npz")) as z:
        np.testing.assert_array_equal(z["mix"],out["mix"])
        eq = z["eqdgr"]
    p = pool_estimate(tag,folder,stage,t)
    stem = "connections_held" if independent else "connections"
    if any(a.shape!=p.shape or not np.isfinite(a).all() for a in out.values()):
        raise ArithmeticError("Incomplete connectivity comparison")
    save(folder,stem+suffix,**out)
    logs = []
    for name,point in out.items():
        if name=="mix":
            continue
        for j,d in enumerate(DURATIONS[:p.shape[1]]):
            row = record(tag,name,d,point[:,j],out["mix"][:,j],ctx)
            passed = row["point_pass"]
            for which,a in (("pool",p),("eqdgr",eq),("ordinary",out["ordinary"])):
                delta = abs(point[:,j]-y)-abs(a[:,j]-y)
                m,h = delta.mean(),delta[high].mean()
                row["d_"+which+"_MAE"],row["d_"+which+"_tail"] = m,h
                passed = bool(passed and m<=0. and h<0.)
                if which=="eqdgr":
                    row["all_three"] = passed
            logs.append(dict(**row,all_four=passed))
    df = pd.DataFrame(logs)
    df.to_csv(dest/f"ledger_{tag}_{stem}{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,stem,df.groupby("method").agg(passed=("point_pass","sum"),
          all3=("all_three","sum"),all4=("all_four","sum"),mean=("pct_all","mean"),
          high=("pct_high","mean"),worst_mean=("d_pool_MAE","max"),
          worst_tail=("d_ordinary_tail","max")).round(7).to_string(),flush=True)


def run(tag,root,dest,stages,independent):
    if len(set(stages))!=len(stages):
        raise ValueError("Duplicate stages")
    if independent:
        stages = [s for s in stages if s!="trigger" or (root/tag/"calonly_trigger.npz").exists()]
    if not stages:
        raise ValueError("No supported stages")
    src = root/tag.split("_")[0]
    folder = root/tag
    ctx = context(tag,root)
    y,seq,t = ctx["y"],ctx["seq"],CUTOFF[tag]
    spec,station = study_sample(tag,root,ctx)
    with np.load(src/"meta.npz") as z:
        site = keys(ctx["station"],z["family"])
    data = {s:load(tag,root,s,station,len(y),spec) for s in stages}
    u,_ = motion(src,len(y))
    signals = {s:(motion(src,len(y),True)[0] if s=="trigger" else u) for s in stages}
    counts = np.zeros(len(y),int)
    rows = []
    out = {s:dict(mix=a[1]) for s,a in data.items()}
    if not independent:
        old = pd.read_csv(dest/f"student_settings_{tag}.csv")
        settings = old[old.method=="ordinary"].set_index(["fold","seconds"],verify_integrity=True)
    for k,j,test,ix,w,p,r,path in parts(tag,ctx,folder,dest,independent):
        counts[test] += 1
        if ix is None:
            rows.append(dict(catalogue=tag,fold=k,part=j,test=len(test),supported=False))
            continue
        support = {a:fit(ctx["ev"][ix],site[ix],ctx["high"][ix],w,a) for a in (.5,1.,2.)}
        model = Compact(path,tag,k,True)
        for col,d in enumerate(DURATIONS):
            step = None if independent else settings.loc[(k,d),"step"]
            ordinary_rule,step = ordinary(p[:,col],r[:,col],t,y[ix],w,seq[ix],step)
            c = support[1.].c
            rows.append(dict(catalogue=tag,fold=k,part=j,test=len(test),seconds=d,
                     supported=True,g=model.g,c=c,local_sites=len(support[1.].local),
                     direct=support[1.].direct,light=support[.5].c,heavy=support[2.].c,
                     gamma=max(model.g,c*c),step=step))
            offsets = model.epochs[d].moves
            for stage,(get,ref,spectrum) in data.items():
                if col>=ref.shape[1]:
                    continue
                for start in range(0,len(test),8192):
                    ids = test[start:start+8192]
                    a,b = get(ids,col),ref[ids,col].astype(float)
                    keys_i = site[ids]
                    z = model.pooled(a,b,d,station[ids],spectrum[ids,col],signals[stage][ids,col],
                                     keys_i,True)
                    moves = np.array([offsets.get(key,0.) for key in keys_i])
                    decisions = policy(z["P58_anchor"],z["P58_tilt"],model.g,moves,keys_i,support,b,t)
                    decisions.update(P58=z["P58"],ordinary=ordinary_rule(a,b))
                    for key,value in decisions.items():
                        if key not in out[stage]:
                            out[stage][key] = np.full_like(ref,np.nan,dtype=float)
                        out[stage][key][ids,col] = value
        print(tag,"independent" if independent else "shared",k,j,round(model.g,4),round(c,4),flush=True)
    if not (counts==1).all():
        raise ValueError("Incomplete test partitions")
    suffix = "_held" if independent else ""
    pd.DataFrame(rows).to_csv(dest/f"connectivity_{tag}{suffix}.csv",index=False)
    for stage in stages:
        if tag=="instance" and independent:
            fallback = {q["fold"] for q in rows if not q["supported"]}
            skip = np.isin(ctx["fold"],list(fallback))
            p = pool_estimate(tag,folder,stage,t)
            for name,a in out[stage].items():
                if name!="mix":
                    a[skip] = p[skip]
        score(tag,dest,root,ctx,stage,independent,out[stage])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"))
    p.add_argument("--mode",choices=("shared","held","both"),default="both")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in args.tags:
            default = ["archive"] if tag.endswith("_local") else ["archive","prefix"]
            for held in ([False,True] if args.mode=="both" else [args.mode=="held"]):
                run(tag,args.root,args.dest,args.stages or default+(["trigger"] if tag=="chile" else []),held)
