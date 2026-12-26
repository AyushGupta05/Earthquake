"""P58 end-to-end refit and held-out predictions from frozen histograms and prefix features."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact, filename, keys, train, write
from experiments.cost_audit import save
from experiments.coverage_audit import load, study_sample
from experiments.decision import CUTOFF
from experiments.head_panel import read_heads
from experiments.ledger import context, record
from experiments.peer import motion
from experiments.replay import DURATIONS
from experiments.station import Rules, Station
from experiments.station_example import examples
from experiments.stops_audit import pool_estimate


def refit(tag,folder,dest,ctx,site,station,spec,u):
    logs = []
    for k in range(5):
        heads,ix,w = read_heads(folder,k,tag.endswith("_local"))
        if (np.unique(ix).size!=len(ix) or ix.min()<0 or ix.max()>=len(station)
                or np.intersect1d(ctx["seq"][ix],ctx["seq"][ctx["fold"]==k]).size):
            raise ValueError("Training panel overlaps or is invalid")
        meta = train(tag,k,heads,ctx["y"][ix],w,ctx["seq"][ix],ctx["ev"][ix],
                     site[ix],station[ix],spec[ix],u[ix])
        path = filename(dest,tag,k)
        write(path,meta)
        sha = sha256(path.read_bytes()).hexdigest()
        for d in DURATIONS:
            i,j,q = meta["seconds"][str(d)]["choice"]
            logs.append(dict(catalogue=tag,fold=k,seconds=d,bytes=path.stat().st_size,
                             file=path.name,sha256=sha,first=i,second=j,s=q,g=meta["g"]))
        print(tag,"fitted",k,flush=True)
    pd.DataFrame(logs).to_csv(dest/f"compact_{tag}_manifest.csv",index=False)


def evaluate(tag,root,dest,ctx,stage,station,site,old):
    folder = root/tag
    t = CUTOFF[tag]
    pool,r,spec = load(tag,root,stage,station,len(station),old)
    u,_ = motion(root/tag.split("_")[0],len(station),stage=="trigger")
    out = {}
    for k in range(5):
        a = filename(dest,tag,k)
        fast = Compact(a,tag,k,True)
        portable = Compact(a,tag,k)
        ix = np.flatnonzero(ctx["fold"]==k)
        for j,d in enumerate(DURATIONS[:r.shape[1]]):
            for start in range(0,len(ix),8192):
                ids = ix[start:start+8192]
                inputs = pool(ids,j),r[ids,j],d,station[ids],spec[ids,j],u[ids,j],site[ids]
                z = fast.pooled(*inputs,controls=True)
                if not start:
                    mini = [v[:4] if isinstance(v,np.ndarray) else v for v in inputs]
                    np.testing.assert_allclose(z["P58"][:4],portable.pooled(*mini)["P58"],atol=1.e-11,rtol=0.)
                for name,v in z.items():
                    if name not in out:
                        out[name] = np.full(r.shape,np.nan)
                    out[name][ids,j] = v
        print(tag,stage,"predicted",k,flush=True)
    suffix = "" if stage=="archive" else "_"+stage
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Incomplete compact decisions")
    save(folder,"compact"+suffix,mix=r,**out)
    base = ("actions_m"+str(t) if tag.endswith("_local") else "actions")
    stem = base if stage=="archive" else "check_"+stage+"_extended"
    with np.load(folder/(stem+".npz")) as z:
        np.testing.assert_array_equal(z["mix"],r)
        eq = z["eqdgr"]
    p = pool_estimate(tag,folder,stage,t)
    rows = []
    y = ctx["y"]
    high = y>=t
    for name,a in out.items():
        if name=="P58_fixed" and any(((r>=v)!=(a>=v)).any() for v in (3.95,4.,t-.05,t)):
            raise ArithmeticError("Alarm changed")
        for j,d in enumerate(DURATIONS[:r.shape[1]]):
            row = record(tag,name,d,a[:,j],r[:,j],ctx)
            ok = row["point_pass"]
            for desc,baseline in (("pool",p),("eqdgr",eq)):
                change = abs(a[:,j]-y)-abs(baseline[:,j]-y)
                dm,dh = change.mean(),change[high].mean()
                row[f"d_{desc}_MAE"],row[f"d_{desc}_tail"] = dm,dh
                ok = ok and dm<=0. and dh<0.
            rows.append(dict(**row,all_three=ok))
    df = pd.DataFrame(rows)
    df.to_csv(dest/f"ledger_{tag}_compact{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,df.groupby("method").agg(point=("point_pass","sum"),all3=("all_three","sum"),
        mean=("pct_all","mean"),high=("pct_high","mean")).round(6).to_string(),flush=True)


def compare(tag,root,dest,ctx,stage):
    """Optional: reproduce the earlier 26-candidate choices from archived fits."""
    from experiments.price_audit import calibration
    from experiments.price_core import Market
    from experiments.ordered_pool import sources,choose,readout
    from experiments.vote_station import fraction
    folder = root/tag
    suffix = "" if stage=="archive" else "_"+stage
    with np.load(folder/f"compact{suffix}.npz") as z:
        expected = z["P58"]
    with np.load(folder/f"steps{suffix}.npz") as z:
        anchor = z["P45_peer"]
    rows = []
    for k in range(5):
        ix = np.flatnonzero(ctx["fold"]==k)
        g = fraction(dest/f"vote_{tag}_fits.csv",tag,k)
        for j,d in enumerate(DURATIONS[:expected.shape[1]]):
            stem = f"f{k}_s{d}"
            first,raw,r,t,w,y,h = calibration(folder/"prices",stem,ctx,CUTOFF[tag],k)
            costs = Market(h,t,y,w).costs(sources(first,raw,r,t,"open",False))
            rule = choose(costs,costs[:,0],True)
            with np.load(folder/"prices"/f"{stem}_{stage}.npz") as a:
                np.testing.assert_array_equal(a["ix"],ix)
                bank = sources(a["first"],a["raw"],a["r"],t,"open",False)
                right = readout(bank,a["r"],rule)
            left = anchor[ix,j]
            diff = abs(expected[ix,j]-(left+g*(right-left)))
            rows.append(dict(catalogue=tag,stage=stage,fold=k,seconds=d,n=len(ix),
                        first=rule[0],second=rule[1],s=rule[2],g=g,worst=diff.max(),
                        total=diff.sum(),different=(diff>1.e-8).sum()))
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/f"compact_{tag}_{stage}_comparison.csv",index=False)
    print(tag,stage,"max vs 26",frame.worst.max(),"different",frame.different.sum(),flush=True)


def time_raw(tag,root,dest,study,weights,n):
    src = tag.split("_")[0]
    if tag.endswith("_local"):
        weights = root
    fold,one = examples(src,study,root)
    with np.load(root/src/"meta.npz") as z:
        site,family = z["station"],z["family"]
    with np.load(root/src/"motion.npz") as z:
        sensor = z["acc"]
    key = "compact.npz" if tag.endswith("_local") else "compact_prefix.npz"
    with np.load(root/tag/key) as z:
        expected = z["P58"]
    logs = []
    rng = np.random.default_rng(20049)
    for k in range(5):
        ids = rng.choice(np.flatnonzero(fold==k),n,replace=False)
        start = perf_counter_ns()
        a = Compact(filename(dest,tag,k),tag,k)
        model = Station(Rules(dest/f"station_{tag}.json",tag,k),study,weights)
        setup = (perf_counter_ns()-start)*1.e-6
        def sample(i,d):
            return (*one(i,d),sensor[i],(site[i],family[i]))
        for j,d in enumerate(DURATIONS):
            a.forecast(model,*sample(ids[0],d))
            for i in ids:
                data = sample(i,d)
                start = perf_counter_ns()
                point = a.forecast(model,*data)
                elapsed = (perf_counter_ns()-start)*1.e-6
                error = abs(point-expected[i,j])
                if not np.isfinite(error):
                    raise ValueError("Incomplete station prediction")
                logs.append(dict(catalogue=tag,fold=k,seconds=d,row=i,load_ms=setup,elapsed_ms=elapsed,
                            P58=point,reference_replay=expected[i,j],abs_error=error))
        print(tag,"timed fold",k,flush=True)
    df = pd.DataFrame(logs)
    df.to_csv(dest/f"compact_{tag}_timing.csv",index=False)
    print(df.groupby("seconds").agg(n=("row","size"),ms=("elapsed_ms","median"),
              p95=("elapsed_ms",lambda a:a.quantile(.95)),worst=("abs_error","max")))


def main(a):
    tag,root,dest = a.catalogue,a.root,a.dest
    src = tag.split("_")[0]
    if a.mode=="time":
        if a.study is None or a.samples<1 or (not tag.endswith("_local") and a.weights is None):
            raise ValueError("Timing requires the study, checkpoint path and positive sample size")
        return time_raw(tag,root,dest,a.study,a.weights,a.samples)
    ctx = context(tag,root)
    if a.mode=="compare":
        for stage in a.stages:
            compare(tag,root,dest,ctx,stage)
        return
    spec,station = study_sample(tag,root,ctx)
    with np.load(root/src/"meta.npz") as z:
        site = keys(ctx["station"],z["family"])
    if a.mode in ("both","fit"):
        u,_ = motion(root/src,len(station))
        refit(tag,root/tag,dest,ctx,site,station,spec,u)
        del u
    if a.mode in ("both","score"):
        for stage in a.stages:
            evaluate(tag,root,dest,ctx,stage,station,site,spec)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--mode",choices=("fit","score","both","compare","time"),default="both")
    p.add_argument("--study",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--samples",type=int,default=16)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main(p.parse_args())
