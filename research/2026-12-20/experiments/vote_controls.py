"""P56. Compare equally selected raw and ordered actions, simpler models and alarm constraints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments.census_sanity import BASE, scores
from experiments.decision import CUTOFF
from experiments.frontier import wmed
from experiments.ledger import context
from experiments.local_direction import snap
from experiments.ordered_pool import choose,readout,sources
from experiments.price_audit import calibration
from experiments.price_core import Market,bracket
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.screen import read
from experiments.station_policy import site_name
from experiments.vote_station import VoteStation


FIX = (1,2,4,8,16,32)
TILTS = (2,4,8)
BANK = dict(vote=["P49"],uncross=["P36_binary_mean","P36_mean"],steps=["P45_peer"],
            resolution=["P42_quarter"],localdir=["P37_sensor"],
            landmark=["P21_probe",*["P21_fixed"+str(c) for c in FIX]],cost=["P23_independent"])


def retain(origin,action,levels):
    """Projection onto the reference bin with the correct floating-point ties."""
    out = action.copy()
    if (origin.shape!=out.shape or origin.ndim!=1 or not np.isfinite([origin,out]).all()
            or out.dtype!=np.float64):
        raise ValueError("Expected aligned finite float64 forecasts")
    for t in levels:
        out = np.where(origin>=t,np.maximum(t,out),np.minimum(out,np.nextafter(float(t),-np.inf)))
    return out


def maps(x,epoch):
    raw = np.einsum("nk,dk->nd",x,epoch.weights,optimize=False)
    equal = np.ones(raw.shape[1])
    return dict(raw=raw,sorted=np.sort(raw,axis=1),pava=bracket(raw,epoch.t,equal,equal),
                binary=epoch.gates["binary"].predict(raw),
                linear=epoch.gates["interpolate"].predict(raw),experts=x)


def choices(cache,ctx,epoch,k,d):
    first,trees,r,t,w,y,h = calibration(cache,f"f{k}_s{d}",ctx,epoch.t,k)
    m = Market(h,t,y,w)
    x = sources(first,trees,r,t,"open",False)
    z = maps(x,epoch)
    ref = m.costs(x)[:,0]
    actions = {key:choose(m.costs(v),ref,True) for key,v in z.items()}
    for key,method in (("binary","P36_binary_mean"),("linear","P36_mean")):
        np.testing.assert_allclose(actions[key],epoch.select[method][1],atol=1.e-10,rtol=0.)
    return actions


def endpoints(data,p,epoch,x,actions,offset,t,g):
    r = data["mix"]
    paths = maps(x,epoch)
    val = {k:readout(paths[k],r,a) for k,a in actions.items()}
    val["raw_matched"] = readout(paths["raw"],r,actions["binary"])
    for key,method in (("binary","P36_binary_mean"),("linear","P36_mean")):
        np.testing.assert_allclose(val[key],data[method],atol=1.e-8,rtol=0.)
    for name in BANK["landmark"]+BANK["cost"]:
        val[name] = data[name]
    tilts = wmed(UniformBins(p),t,TILTS)
    for j,c in enumerate(TILTS):
        val[f"pool{c}"] = tilts[:,j]
    u,v = data["P45_peer"],data["P36_binary_mean"]
    s = data["pool"]+.25*(data["P37_sensor"]-data["pool"])
    grid = epoch.pooled.grid
    out = {name:u+g*(z-u) for name,z in val.items()}
    np.testing.assert_allclose(out["binary"],data["P49"],rtol=0.,atol=1.e-8)
    np.testing.assert_allclose(snap(s,grid),data["P42_quarter"],rtol=0.,atol=1.e-8)
    np.testing.assert_allclose(snap(s+.25*offset,grid),u,rtol=0.,atol=1.e-8)
    left = dict(no_site=data["P42_quarter"],no_site_cont=s,
                site_only=snap(data["pool"]+.25*offset,grid),no_round=s+.25*offset)
    out.update({k:a+g*(v-a) for k,a in left.items()})
    for k,cut in (("fixed_T",[float(t)]),("fixed_bins",[3.95,t-.05]),
                  ("fixed_all",[3.95,4.,t-.05,float(t)])):
        out[k] = retain(r,data["P49"],cut)
    return out


def estimate(tag,folder,stage,points,ctx,station,family,dest):
    cache = folder/"prices"
    heads = read(folder) if stage=="archive" else None
    pool = None if heads else np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r")
    t = CUTOFF[tag]
    shape = points["mix"].shape
    out = {}
    for k in range(5):
        ix = np.flatnonzero(ctx["fold"]==k)
        rule = VoteStation(dest,tag,k,True)
        for j,d in enumerate(DURATIONS[:shape[1]]):
            epoch = rule.policy.epochs[d]
            a = choices(cache,ctx,epoch,k,d)
            with np.load(cache/f"f{k}_s{d}_{stage}.npz") as flags:
                np.testing.assert_array_equal(ix,flags["ix"])
                r,first,trees = [flags[key] for key in ("r","first","raw")]
                np.testing.assert_array_equal(points["mix"][ix,j],r)
                if t!=float(flags["t"]):
                    raise ArithmeticError("Incorrect cutoff")
            for start in range(0,len(ix),8192):
                sl = slice(start,start+8192)
                rows = ix[sl]
                x = sources(first[sl],trees[sl],r[sl],t,"open",False)
                local = epoch.pooled
                si = [local.lookup.get(site_name(station[i],family[i]),-1) for i in rows]
                off = local.moves[si,0]
                p = (np.mean([h[rows,j] for h in heads.values()],axis=0,dtype=float)
                     if heads else np.asarray(pool[rows,j],float))
                batch = {key:z[rows,j].astype(float) for key,z in points.items()}
                pred = endpoints(batch,p,epoch,x,a,off,t,rule.g)
                for name,z in pred.items():
                    if name not in out:
                        out[name] = np.full(shape,np.nan)
                    out[name][rows,j] = z
        print(tag,stage,"matched",k,flush=True)
    return out


def measure(tag,stage,y,base,out,t):
    high = y>=t
    if not high.any():
        raise ValueError("No high subgroup")
    records = []
    for j,d in enumerate(DURATIONS[:base["mix"].shape[1]]):
        refs = {k:abs(base[k][:,j]-y) for k in (*BASE,"P49")}
        for name,action in out.items():
            x = action[:,j]
            if not np.isfinite(x).all():
                raise ValueError("Missing forecast")
            err = abs(x-y)
            u = base["P49"][:,j]
            r = base["mix"][:,j]
            row = dict(catalogue=tag,stage=stage,seconds=d,method=name,mae=err.mean(),tail=err[high].mean(),
                       differences=(abs(x-u)>1.e-7).sum(),largest=abs(x-u).max(),
                       new_false=((r<t)&(x>=t)&~high).sum(),lost_true=((r>=t)&(x<t)&high).sum(),
                       threshold_flips=((x>=t)!=(r>=t)).sum(),bin_flips=((x>=3.95)!=(r>=3.95)).sum(),
                       four_flips=((x>=4.)!=(r>=4.)).sum(),high_bin_flips=((x>=t-.05)!=(r>=t-.05)).sum())
            for label,b in refs.items():
                gap = err-b
                m,h = gap.mean(),gap[high].mean()
                row.update({"all_"+label:m,"high_"+label:h,"pass_"+label:m<=0. and h<0.})
            row["all_three"] = all(row["pass_"+k] for k in BASE)
            records.append(row)
    return pd.DataFrame(records)


def main(a):
    for tag in a.tags:
        folder = a.root/tag
        ctx = context(tag,a.root)
        with np.load(a.root/tag.split("_")[0]/"meta.npz") as z:
            station,family = z["station"],z["family"]
        for stage in a.stages:
            points = scores(folder,tag,stage,BANK)
            out = estimate(tag,folder,stage,points,ctx,station,family,a.dest)
            result = measure(tag,stage,ctx["y"],points,out,CUTOFF[tag])
            result.to_csv(a.dest/f"short_{tag}_{stage}.csv",index=False)
            print(result.groupby("method")[["pass_mix","all_three","pass_P49"]].sum(),flush=True)
            del out,points


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main(p.parse_args())
