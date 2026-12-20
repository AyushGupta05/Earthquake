"""P51–52. Transfer a frozen single-station forecast to earlier northern and southern California."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments.external_windows import SEED, YEARS
from experiments.local_fit import PRIMARY
from experiments.replay import median, pmf, DURATIONS
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.station import Rules, Station
from experiments.station_policy import site_name
from experiments.transport_data import signature
from experiments.transport_stats import BASES, METHODS, summarize
from experiments.vote_station import VoteStation
from experiments.weak_motion import describe


TAG = "ceed_local"


def check_model(model,rule):
    if (not model.local or model.rules.fold!=rule.fold or model.rules.tag!=TAG or rule.tag!=TAG
            or set(model.nets)!=set(HEADS) or any(len(v)!=len(PRIMARY) for v in model.nets.values())):
        raise ValueError("A single CEED fold with all fifteen models is required")


@torch.inference_mode()
def mass(model,wave,static,d):
    """The Station.masses implementation for multiple independent CPU rows."""
    if (d not in DURATIONS or wave.shape!=(len(static),3,d*100) or static.shape!=(len(wave),10)
            or not len(wave) or not np.isfinite(wave).all() or not np.isfinite(static).all()):
        raise ValueError("Expected a batch of aligned finite wave and station inputs")
    x = torch.tensor(wave,dtype=torch.float32)
    sta = ((torch.tensor(static,dtype=torch.float32)-model.mean)/model.std).clamp(-10.,10.)
    z = model.features(x-x.mean(-1,keepdim=True))
    dur = torch.full((len(wave),),DURATIONS.index(d),dtype=torch.long)
    p = {}
    for name,nets in model.nets.items():
        v = [pmf([net],*z,sta,dur,model.edges).cpu().numpy().astype("f2") for net in nets]
        p[name] = np.mean(v,axis=0,dtype=np.float32).astype("f2")
    return p


def forecast(model,rule,signal,static,sites,d):
    """No evaluation-time labels, group data, other stations or later deadline."""
    check_model(model,rule)
    x = mass(model,signal,static,d)
    spec = descriptors(signal.astype(float),d).astype("f4")
    motion = describe(signal.astype(float),static[:,0].astype(bool)).astype("f4")
    point = rule.correct(x,d,static,spec,motion,sites)
    base = model.rules.rules[d](x)
    point.update(P2=base["P2"],P5_margin_both=base["P5_margin_both"],
                 eqdgr=median(x["eqdgr"]).astype(float))
    silent = rule.correct(x,d,static,spec,motion)
    point["P49_nosite"] = silent["P49"]
    table = rule.policy.epochs[d].pooled.lookup
    known = np.array([site_name(*item) in table for item in sites],bool)
    np.testing.assert_array_equal(point["P49"][~known],silent["P49"][~known])
    return {key:point[key] for key in (*BASES,*METHODS)},known


def check_example(model,portable,wave,static,site,d,points):
    """Compare the native-accelerated batch pipeline to portable single-record evaluation."""
    out = portable.forecast(model,wave,np.ones(3),static,d,bool(static[0]),site)
    x = model.masses(wave,np.ones(3),static,d)
    extras = model.rules.correct(x,d)
    out.update(P2=extras["P2"][0],P5_margin_both=extras["P5_margin_both"][0],
               eqdgr=float(median(x["eqdgr"])[0]))
    out["P49_nosite"] = portable.forecast(model,wave,np.ones(3),static,d,bool(static[0]))["P49"]
    diffs = {key:abs(out[key]-points[key]) for key in points}
    if not all(np.isfinite(list(diffs.values()))):
        raise ArithmeticError("Nonfinite comparison")
    return dict(single=out["P49"],batch=points["P49"],**{"abs_"+k:v for k,v in diffs.items()})


def run_region(a,code,k,model,rule,portable,inputs,out):
    root = a.root/"transfer_ceed"/code
    ts = time.monotonic()
    sig = signature(root)
    if set(inputs.loc[inputs.region==code,"sha256"])!={sig}:
        raise ValueError("Unexpected external waveform or metadata")
    with np.load(root/"meta.npz") as f:
        meta = dict(f)
    raw = np.load(root/"wave.npy",mmap_mode="r")
    n = len(meta["static"])
    if raw.shape!=(n,3,500) or raw.dtype!=np.float32:
        raise ValueError("Supply CEED physical float32 waveforms")
    sites = list(zip(meta["station"],meta["family"]))
    values = {key:np.zeros((n,len(DURATIONS))) for key in (*BASES,*METHODS)}
    known = np.zeros((n,len(DURATIONS)),bool)
    logs = []
    for j,d in enumerate(DURATIONS):
        for start in range(0,n,a.batch):
            ix = slice(start,min(start+a.batch,n))
            part = raw[ix,:,:100*d].copy()
            z,h = forecast(model,rule,part,meta["static"][ix],sites[ix],d)
            for key,x in z.items():
                values[key][ix,j] = x
            known[ix,j] = h
        for year in YEARS:
            ids = np.flatnonzero(meta["year"]==year)
            if len(ids)<3:
                raise ValueError("Too few rows to verify the year")
            for i in ids[[0,len(ids)//2,-1]]:
                check = check_example(model,portable,raw[i,:,:100*d].copy(),
                    meta["static"][i],sites[i],d,{v:x[i,j] for v,x in values.items()})
                logs.append(dict(fold=k,region=code,year=year,row=i,seconds=d,**check))
        print(code,k,d,"seconds checked",n,round(time.monotonic()-ts,2),flush=True)
    stem = f"transfer_{code}_fold{k}"
    cache = root/a.version
    cache.mkdir(exist_ok=True)
    np.savez(cache/f"{stem}.npz",**values,known=known,sig=sig)
    output = summarize(code,k,meta,values)
    output.to_csv(out/(stem+".csv"),index=False)
    pd.DataFrame(logs).to_csv(out/(stem+"_checks.csv"),index=False)
    match = []
    for j,d in enumerate(DURATIONS):
        for t in (0,4,5):
            pick = meta["mag"]>=t if t else np.ones(n,bool)
            match.append(dict(region=code,fold=k,seconds=d,threshold=t,n=pick.sum(),
                      seen=known[pick,j].sum(),g=rule.g,weight=meta["weight"][pick].sum(),
                      seen_weight=meta["weight"][pick&known[:,j]].sum()))
    pd.DataFrame(match).to_csv(out/(stem+"_sites.csv"),index=False)
    print(output.query("population=='all' & threshold==5 & method=='P49'")[
          ["seconds","reference","mae","tail","all_d","high_d","point_pass"]].to_string(index=False))


def run(a):
    inputs = pd.read_csv(a.dest/"transfer_inputs.csv")
    net,folder = a.root,a.dest
    if a.version=="verified":
        net,folder = net/"verified"/".cache",folder/"verified"
    with threadpool_limits(limits=1):
        for k in a.folds:
            model = Station(Rules(folder/f"station_{TAG}.json",TAG,k),a.study,net,"cpu")
            rule = VoteStation(folder,TAG,k,True)
            portable = VoteStation(folder,TAG,k,False)
            hashes = []
            for head in HEADS:
                for seed in PRIMARY:
                    f = net/TAG/head/f"f{k}_s{seed}.pt"
                    hashes.append(dict(fold=k,head=head,seed=seed,sha256=sha256(f.read_bytes()).hexdigest()))
            out = a.dest/"transfer"/a.version
            out.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(hashes).to_csv(out/f"models_fold{k}.csv",index=False)
            for region in a.regions:
                run_region(a,region,k,model,rule,portable,inputs,out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("version",choices=("initial","verified"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--regions",nargs="+",choices=tuple(SEED),default=tuple(SEED))
    p.add_argument("--folds",type=int,nargs="+",choices=range(5),default=[0])
    p.add_argument("--batch",type=int,default=512)
    a = p.parse_args()
    if a.batch<1:
        raise ValueError("Supply positive batch size")
    torch.set_num_threads(1)
    run(a)
