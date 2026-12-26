"""P72. Evaluate stable tail features and read back single-window CPU outputs."""
import argparse
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact,filename,keys,write
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.decision import CUTOFF
from experiments.fresh_station import FreshStation
from experiments.ledger import context,record
from experiments.paired_profiles import comparisons
from experiments.peer import motion
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.replay_identity import file_id
from experiments.station import Station,Rules
from experiments.station_example import examples
from experiments.stopping_users import inputs
from experiments.survival_station import Revised,anchor
from experiments.survival_tree import MODES,REFITS,COL,EPS,encode,fit,switches
from experiments.three_station import Station as ThreeStation
from experiments.time_audit import assignments,triplet,bank_data,STAGES


def model(a,folder,scale,k):
    tag = a.tag
    if a.stage.startswith("three-"):
        source = a.weights if scale=="archive" else a.root/"fresh"
        op = ThreeStation(a.study,source,a.root/"three"/scale/tag/f"fold{k}",tag,scale,k)
        return op,op.policy,"three"
    if scale=="archive":
        base = a.root if tag=="ceed_local" else a.weights
        op = Station(Rules(a.original/f"station_{tag}.json",tag,k),a.study,base)
        return op,Compact(filename(a.original,tag,k),tag,k),"archive"
    op = FreshStation(a.study,a.root/"fresh"/scale/tag/f"fold{k}",tag,scale,k)
    return op,op.rule,"fresh"


def refit(folder,tag,stage,k,base,t,train,y,w,seq,station,spec):
    meta = dict(tag=tag,stage=stage,fold=k,g=base.g,eps=EPS,protocol=72,epochs={})
    p,_,r,_ = train
    for j,d in enumerate(DURATIONS):
        meta["epochs"][str(d)] = fit(p[:,j],r[:,j],t,y,w,seq,station,spec[:,j])
    out = folder/f"revised{k}.json.gz"
    write(out,meta)
    return file_id(out)


def sample(role,kind,rng,count):
    seed = {"three":20169,"fresh":20167}
    if kind=="archive":
        return rng.choice(len(role.test),count,replace=False)
    return np.random.default_rng(seed[kind]+role.testfold).choice(len(role.test),count,replace=False)


def design_stats(op,d):
    rows = []
    for name,tree in op.epochs[d].tree.items():
        ix = np.empty(0) if tree is None else tree.nodes[tree.nodes[:,0]==COL,1]
        i,j,s = op.epochs[d].choice[name]
        rows.append(dict(mode=name,cuts=len(ix),tiny=int((abs(ix)<=EPS).sum()),
               negative=int((ix<0).sum()),near_one=int((abs(ix-1.)<=EPS).sum()),
               q1=i,q2=j,share=s,g=op.base.g))
    return rows


def branch(log,rev,batch,solo):
    x,s = batch
    v,z = solo
    for name in ("old",*REFITS):
        a,b = x.copy(),v.copy()
        if name!="old":
            a[:,COL],b[:,COL] = encode(s,name),encode(z,name)
        changes,tail = switches(rev.tree[name],a[0],b[0])
        log[name+"_changed"] = changes
        log[name+"_tail"] = tail


def signals(root,tag,ctx,study):
    src = tag.split("_")[0]
    spec,station = study_sample(tag,root,ctx)
    u,sensor = motion(root/src,len(station))
    with np.load(root/src/"meta.npz") as z:
        site,family = z["station"],z["family"]
        places = keys(site,family)
    fold,one = examples(src,study,root)
    np.testing.assert_array_equal(fold,ctx["fold"])
    def sample_one(i,d):
        return (*one(i,d),sensor[i],(site[i],family[i]))
    return station,spec,u,places,sample_one


def evaluate(op,d,j,test,te,signal,bank):
    p,r,_ = test
    station,spec,u,site,_ = signal
    negative = 0
    for a in range(0,len(te),8192):
        sl = slice(a,a+8192)
        ids = te[sl]
        v = p[sl,j],r[sl,j],station[ids],spec[ids,j],u[ids,j],site[ids]
        h = anchor(op.base.epochs[d],*v)
        out,x,_ = op.epochs[d].apply(*v[:4],h,op.base.g)
        negative += int((x[:,COL]<0.).sum())
        for mode,q in out.items():
            bank[mode][ids,j] = q
    return negative


def benchmark(op,slow,d,j,test,te,signal,bank,examples):
    p,r,_ = test
    station,spec,u,sites,one = signal
    logs = []
    for pos in examples:
        i = te[pos]
        args = one(i,d)
        start = perf_counter_ns()
        single = slow.forecast(*args)
        ms = (perf_counter_ns()-start)*1.e-6
        here,v,z,raw = slow.details(args)
        np.testing.assert_allclose(single,here["P72"][0],atol=1.e-10,rtol=0.)
        batch = p[[pos],j],r[[pos],j],station[[i]],spec[[i],j],u[[i],j],sites[[i]]
        h = anchor(op.base.epochs[d],*batch)
        repeated,x,s = op.epochs[d].apply(*batch[:4],h,op.base.g)
        for key,value in repeated.items():
            np.testing.assert_allclose(value[0],bank[key][i,j],atol=1.e-9,rtol=0.)
        reused = (*batch[:2],*raw[2:])
        h = anchor(op.base.epochs[d],*reused)
        same,_,_ = op.epochs[d].apply(*reused[:4],h,op.base.g,("old",))
        delta = {k:abs(vals[0]-bank[k][i,j]) for k,vals in here.items()}
        if not np.isfinite(list(delta.values())).all():
            raise ValueError("Missing station outputs")
        log = dict(ms=ms,**delta,reuse=abs(same["old"][0]-bank["old"][i,j]),
                pool_shift=abs(raw[0]-batch[0]).max(),free_shift=abs(raw[1]-batch[1]).max(),
                survival_shift=abs(s[0]-z[0]),subtracted_shift=abs(x[0,COL]-v[0,COL]),
                spectrum_shift=abs(batch[3]-raw[3]).max(),motion_shift=abs(batch[4]-raw[4]).max())
        branch(log,op.epochs[d],(x,s),(v,z))
        logs.append(log)
    return logs


def folds(a,scale,t,ctx,r,ctrl,folder,dest):
    tag,stage,root = a.tag,a.stage,a.root
    roles,uid = assignments(root,tag,ctx,t,scale)
    signal = signals(root,tag,ctx,a.study)
    station,spec = signal[:2]
    bank = {name:np.full(r.shape,np.nan) for name in MODES}
    design,checks = [],[]
    rng = np.random.default_rng(20049)
    for role in roles:
        k,ix,te = role.testfold,role.panel,role.test
        net,base,kind = model(a,folder,scale,k)
        if np.intersect1d(ctx["seq"][ix],ctx["seq"][te]).size or (ctx["fold"][te]!=k).any():
            raise ValueError("Outer evaluation sequence appeared in fitting")
        if kind=="three":
            train,test = triplet(root,tag,scale,role)
        else:
            train,test = bank_data(root,tag,role,scale,r,ctrl["eqdgr"],uid)
        digest = refit(folder,tag,stage,k,base,t,train,ctx["y"][ix],role.weights,
                       ctx["seq"][ix],station[ix],spec[ix])
        del train
        op = Revised(net,base,folder,tag,stage,k,kind,True)
        slow = Revised(net,base,folder,tag,stage,k,kind,False)
        ids = sample(role,kind,rng,a.samples)
        for j,d in enumerate(DURATIONS):
            key = dict(catalogue=tag,stage=stage,fold=k,seconds=d)
            nneg = evaluate(op,d,j,test,te,signal,bank)
            ds = design_stats(op,d)
            design.extend(dict(**key,**row,rows=len(te),negative_old=nneg,sha256=digest) for row in ds)
            logs = benchmark(op,slow,d,j,test,te,signal,bank,ids)
            checks.extend(dict(**key,**row) for row in logs)
        expected = ctrl["P69" if kind=="three" else "P58"]
        np.testing.assert_allclose(bank["old"][te],expected[te],atol=1.e-9,rtol=0.)
        print(tag,stage,k,"checked",flush=True)
        del op,slow,net,base,test
    if any(not np.isfinite(v).all() for v in bank.values()):
        raise ArithmeticError("Missing decisions")
    save(folder,"predictions",mix=r,**bank)
    table = pd.DataFrame(checks)
    table.to_csv(dest/f"{tag}_station.csv",index=False,float_format="%.16g")
    pd.DataFrame(design).to_csv(dest/f"{tag}_design.csv",index=False,float_format="%.16g")
    print(table.groupby("seconds")[[*MODES,"reuse"]].max())
    return bank


def run(a):
    tag,stage = a.tag,a.stage
    ctx = context(tag,a.root)
    t = CUTOFF[tag]
    r,ctrl,_ = inputs(a.root,tag,t,stage)
    scale = stage.removeprefix("three-")
    scale = "archive" if scale=="prefix" else scale
    folder,dest = a.root/tag/("survival_"+stage),a.dest/stage
    for p in folder,dest:
        p.mkdir(parents=True,exist_ok=True)
    bank = folds(a,scale,t,ctx,r,ctrl,folder,dest)
    rows = []
    for name,z in bank.items():
        for j,d in enumerate(DURATIONS):
            stats = record(tag,name,d,z[:,j],r[:,j],ctx)
            stats.update(stage=stage,historical="prefix" in stage,
                         models=3 if stage.startswith("three-") else 15)
            rows.append(stats)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"{tag}_ledger.csv",index=False,float_format="%.16g")
    ref = {"mix":r,"pool":ctrl["pool"],"eqdgr":ctrl["eqdgr"],"old":bank["old"]}
    if "free15" in ctrl:
        ref["free15"] = ctrl["free15"]
    pairs = pd.DataFrame(comparisons(tag,ctx,{**bank,**ref},list(MODES),list(ref)))
    pairs.insert(1,"stage",stage)
    pairs.to_csv(dest/f"{tag}_paired.csv",index=False,float_format="%.16g")
    print(table.groupby("method").agg(point=("point_pass","sum"),band=("band_pass","sum"),
                                mean=("d_MAE","mean"),high=("d_tail","mean")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tag",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--stage",choices=STAGES,required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--weights",type=Path,default=os.getenv("EEW_WEIGHTS","checkpoints_backup"))
    p.add_argument("--original",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/survival"))
    p.add_argument("--samples",type=int,default=16)
    args = p.parse_args()
    if args.samples<1:
        p.error("Positive sample count required")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
