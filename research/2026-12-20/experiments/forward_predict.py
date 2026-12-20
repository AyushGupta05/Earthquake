"""P59. Direct chronological testing of the corrected 2019–23 Northern California fits.

The histograms can be computed from the checkpoints before fitting the
decisions. They are cached separately for the subsequent fixed-policy replay.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact,filename,keys
from experiments.cost_audit import save
from experiments.forward_stats import summary,table,impacts
from experiments.local_fit import PRIMARY,EXTRA,build
from experiments.replay import DURATIONS,median
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.station import Rules,Station
from experiments.station_export import raw_features
from experiments.transport_data import signature
from experiments.transport_predict import TAG,mass,check_example,forecast
from experiments.transport_stats import BASES,METHODS,summarize
from experiments.vote_station import VoteStation
from experiments.weak_motion import describe


PERIODS = dict(forward="next",transfer="transfer_ceed")


def load_base(study,net,k,free):
    """Construct exactly the station normalization used by P03."""
    x = raw_features(net/"ceed")
    with np.load(net/"ceed"/"meta.npz") as z:
        tr = x[z["fold"]!=k]
    mean = tr.mean(0)
    std = tr.std(0).clamp_min(.001)
    checksums = {k:sha256((study/k).read_bytes()).hexdigest() for k in ("common.py","models.py")}
    checksums["std"] = sha256((study.parent/"train_std_full.npy").read_bytes()).hexdigest()
    header = SimpleNamespace(tag=TAG,fold=k,logr="3.0",checksums=checksums,
                             data=dict(mean=mean.tolist(),std=std.tolist()))
    model = Station(header,study,net)
    if free:
        model.nets = {"mix":model.nets["mix"]}
        for s in EXTRA:
            file = net/TAG/"mix"/f"f{k}_s{s}.pt"
            m = build("mix",len(mean),.5)
            m.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"),strict=True)
            model.nets["mix"].append(m.eval())
    return model


def info(net,base,k,free):
    names = ("mix",) if free else HEADS
    seeds = PRIMARY+EXTRA if free else PRIMARY
    rows = []
    for h in names:
        for s in seeds:
            path = net/TAG/h/f"f{k}_s{s}.pt"
            rows.append(dict(fold=k,head=h,seed=s,sha256=sha256(path.read_bytes()).hexdigest()))
    h = sha256()
    for value in (base.mean,base.std):
        h.update(value.numpy().tobytes())
    for value in (*base.rules.checksums.values(),*(r["sha256"] for r in rows)):
        h.update(value.encode())
    return pd.DataFrame(rows),h.hexdigest()


def probabilities(model,wave,station,batch,free):
    start = time.monotonic()
    n = len(station)
    names = ("mix",) if free else HEADS
    if (set(model.nets)!=set(names) or wave.shape!=(n,3,500) or wave.dtype!=np.float32
            or station.shape!=(n,10) or batch<1 or not n):
        raise ValueError("Unexpected models or waveforms")
    out = {h:np.empty((n,3,101),"f2") for h in names}
    for j,d in enumerate(DURATIONS):
        for offset in range(0,n,batch):
            ix = slice(offset,min(n,offset+batch))
            x = mass(model,wave[ix,:,:100*d].copy(),station[ix],d)
            for h in names:
                out[h][ix,j] = x[h]
        print("histograms",model.rules.fold,d,n,round(time.monotonic()-start,2),flush=True)
    return {"free15":median(out["mix"]).astype(float)} if free else out


def verify_npz(folder,stem,sig,token):
    with np.load(folder/(stem+".npz")) as z:
        if str(z["data"])!=sig or str(z["model"])!=token:
            raise ValueError("Transfer run does not match the requested inputs")
        return {k:z[k] for k in z.files if k not in ("data","model")}


def from_heads(model,vote,compact,signal,station,place,d,mass_values):
    """All inputs are from one deadline. Station keys use the training vocabulary."""
    spec = descriptors(signal.astype(float),d).astype("f4")
    u = describe(signal.astype(float),station[:,0].astype(bool)).astype("f4")
    point = vote.correct(mass_values,d,station,spec,u,place)
    small = compact.correct(mass_values,d,station,spec,u,keys(*zip(*place)),True)
    point.update(small)
    silent = vote.correct(mass_values,d,station,spec,u)
    point["P49_nosite"] = silent["P49"]
    point["P58_nosite"] = compact.correct(mass_values,d,station,spec,u)["P58"]
    base = model.rules.rules[d](mass_values)
    point.update(P2=base["P2"],P5_margin_both=base["P5_margin_both"])
    for head in HEADS:
        estimate = median(mass_values[head]).astype(float)
        if head=="mix":
            np.testing.assert_array_equal(point["mix"],estimate)
        point[head] = estimate
    seen = np.array([name in compact.epochs[d].moves for name in keys(*zip(*place))])
    for key in ("P49","P58"):
        np.testing.assert_array_equal(point[key][~seen],point[key+"_nosite"][~seen])
    names = dict.fromkeys((*BASES,*METHODS,*HEADS,*small,"P58_nosite","P32","P32_open","P18"))
    return {key:point[key] for key in names},seen


def decisions(raw,meta,heads,code,model,folder,batch):
    n,k = len(raw),model.rules.fold
    vote = VoteStation(folder,TAG,k,True)
    portable = VoteStation(folder,TAG,k)
    path = filename(folder,TAG,k)
    compact = Compact(path,TAG,k,True)
    single = Compact(path,TAG,k)
    if abs(vote.g-compact.g)>1.e-12:
        raise ValueError("Different blend calibration")
    sites = list(zip(meta["station"],meta["family"]))
    static = meta["static"]
    values,logs,matches = {},[],[]
    known = np.zeros((n,3),bool)
    for j,d in enumerate(DURATIONS):
        for start in range(0,n,batch):
            ix = slice(start,min(n,start+batch))
            wave = raw[ix,:,:100*d].copy()
            x = {h:heads[h][ix,j] for h in HEADS}
            z,seen = from_heads(model,vote,compact,wave,static[ix],sites[ix],d,x)
            if not start:
                check,where = forecast(model,vote,wave,static[ix],sites[ix],d)
                for key in check:
                    np.testing.assert_array_equal(z[key],check[key])
                np.testing.assert_array_equal(seen,where)
            for key,v in z.items():
                if key not in values:
                    values[key] = np.full((n,3),np.nan)
                values[key][ix,j] = v
            known[ix,j] = seen
        for yr in sorted(np.unique(meta["year"])):
            ids = np.flatnonzero(meta["year"]==yr)
            if len(ids)<3:
                raise ValueError("Need at least three verification examples")
            for i in ids[[0,len(ids)//2,-1]]:
                inp = raw[i,:,:100*d].copy()
                check = check_example(model,portable,inp,static[i],sites[i],d,
                                      {name:values[name][i,j] for name in (*BASES,*METHODS)})
                p58 = single.forecast(model,inp,np.ones(3),static[i],d,bool(static[i,0]),sites[i])
                logs.append(dict(region=code,fold=k,year=yr,row=i,seconds=d,
                            abs_P58=abs(p58-values["P58"][i,j]),P58=p58,**check))
        for t in (0,4,5):
            m = meta["mag"]>=t if t else np.ones(n,bool)
            matches.append(dict(region=code,fold=k,seconds=d,threshold=t,n=m.sum(),
                         seen=known[m,j].sum(),g=vote.g,weight=meta["weight"][m].sum(),
                         seen_weight=meta["weight"][m&known[:,j]].sum()))
        print("decisions",k,code,d,flush=True)
    return values,known,pd.DataFrame(logs),pd.DataFrame(matches)


def region(a,period,code,base,net,out,token,folder):
    data = a.root/PERIODS[period]/code
    k = base.rules.fold
    sig = signature(data)
    identity = pd.read_csv(a.dest/f"{period}_inputs.csv")
    if set(identity.loc[identity.region==code,"sha256"])!={sig}:
        raise ValueError("Wrong input version")
    with np.load(data/"meta.npz") as z:
        meta = dict(z)
    raw = np.load(data/"wave.npy",mmap_mode="r")
    cache = data/"chronological"
    cache.mkdir(exist_ok=True)
    stem = f"{period}_{code}_fold{k}"
    key = stem+("_free" if a.action=="free" else "_heads")
    if a.action in ("heads","free","both"):
        values = probabilities(base,raw,meta["static"],a.batch,a.action=="free")
        save(cache,key,**values,data=sig,model=token)
        del values
    if a.action=="heads":
        return
    if a.action=="free":
        _,primary = info(net,base,k,False)
        values = verify_npz(cache,stem+"_values",sig,primary)
        values.update(verify_npz(cache,key,sig,token))
    else:
        heads = verify_npz(cache,key,sig,token)
        ready = Station(Rules(folder/f"station_{TAG}.json",TAG,k),a.study,net,"cpu")
        torch.testing.assert_close(ready.mean,base.mean,rtol=0.,atol=0.)
        torch.testing.assert_close(ready.std,base.std,rtol=0.,atol=0.)
        values,known,logs,sites = decisions(raw,meta,heads,code,ready,folder,a.batch)
        save(cache,stem+"_values",**values,data=sig,model=token)
        logs.to_csv(out/f"{stem}_checks.csv",index=False)
        sites.to_csv(out/f"{stem}_sites.csv",index=False)
        if period=="transfer":
            legacy = data/"verified"
            legacy.mkdir(exist_ok=True)
            save(legacy,stem,**{k:values[k] for k in (*BASES,*METHODS)},sig=sig,known=known)
            summarize(code,k,meta,values).to_csv(out/(stem+".csv"),index=False)
        events,alerts = impacts(code,k,meta,values)
        events.to_csv(out/(stem+"_events.csv"),index=False)
        alerts.to_csv(out/(stem+"_alerts.csv"),index=False)
    report = summary(code,k,meta,values)
    both = pd.concat([table(report,t) for t in (5,4)],ignore_index=True)
    if a.action=="free":
        both = both[both.reference.eq("free15")|both.method.eq("free15")]
        name = "_free.csv"
    else:
        name = "_comparison.csv"
    both.to_csv(out/(stem+name),index=False)
    print(period,code,k,both.query("population=='all' & method=='P58' & threshold==5")[
          ["seconds","reference","all_d","high_d","point_pass"]].to_string(index=False))


def run(a):
    net = a.root/"verified"/".cache"
    folder = a.dest/"verified"
    for k in a.folds:
        base = load_base(a.study,net,k,a.action=="free")
        files,token = info(net,base,k,a.action=="free")
        for period in a.periods:
            out = a.dest/period/"verified"
            out.mkdir(exist_ok=True,parents=True)
            files.to_csv(out/(("free_" if a.action=="free" else "")+f"models_fold{k}.csv"),index=False)
            for code in a.regions:
                print("Testing",a.action,k,period,code,flush=True)
                region(a,period,code,base,net,out,token,folder)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--periods",nargs="+",choices=tuple(PERIODS),default=tuple(PERIODS))
    p.add_argument("--regions",nargs="+",choices=("nc","sc"),default=["nc","sc"])
    p.add_argument("--folds",nargs="+",type=int,choices=range(5),default=[0])
    p.add_argument("--action",choices=("heads","score","both","free"),default="both")
    p.add_argument("--batch",type=int,default=512)
    a = p.parse_args()
    if a.batch<1:
        raise ValueError("Expected a positive batch size")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(a)
