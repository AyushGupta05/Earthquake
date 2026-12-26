"""Relative loss, paired cluster resampling, shift sensitivity and subgroup audits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from experiments.decision import CUTOFF
from experiments.metrics import metadata, jackknife
from experiments.replay import DURATIONS

BASE = ("mix","mixgr","mixdgr","eqgr","eqdgr","pool","free15","P1")
ORDERED = ("P7","P7_projected","midpoint_w2","P2_static","P6_static","static_median")


def read_actions(cat,folder,ordered=False):
    t=CUTOFF[cat]
    local=cat.endswith("_local")
    file=folder/(f"actions_m{t}.npz" if local else "actions.npz")
    with np.load(file) as z:
        if ordered:
            out={"mix":z["mix"]}
            with np.load(folder/"ordered_full.npz") as p:
                if not np.array_equal(out["mix"],p["mix"]):
                    raise ValueError("Inconsistent reference")
                out.update({k:p[k] for k in ORDERED})
            return out
        out={k:z[k] for k in BASE if k in z}
    with np.load(file if local else folder/"actions2.npz") as z:
        out["P2"]=z["P2"]
    for name in ["P3","P5","P6"]:
        out[name]=np.load(folder/(name+".npy"),mmap_mode="r")
    for name,archive,key in [("P4","anchor_actions","anchored_0.25"),
                             ("F","sign_actions","free_no_price"),
                             ("ordinary","students","ordinary"),
                             ("weighted_protected","students","weighted_protected")]:
        with np.load(folder/(archive+".npz")) as z:
            out[name]=z[key]
    return out


def group_risk(diff,group):
    """Descriptive change under arbitrary multiplicative weights on observed groups."""
    n=np.bincount(group)
    s=np.bincount(group,weights=diff)
    s,n=s[n>0],n[n>0]
    if not len(n):
        raise ValueError("No groups")
    improve=-np.minimum(0.,s).sum()
    harm=np.maximum(0.,s).sum()
    ratio=improve/harm if harm>0 else (np.inf if improve>0 else np.nan)
    return dict(n_groups=len(n),n_eff=n.sum()**2/np.sum(n.astype(float)**2),
                largest_share=n.max()/n.sum(),unweighted_delta=np.mean(s/n),
                wins=int((s<0).sum()),losses=int((s>0).sum()),weight_ratio=ratio,
                top_gain_share=-s.min()/improve if improve>0 else np.nan)


def resample(matrix,group,iters,seed):
    """Shared resamples across all columns within one endpoint.

    Multinomial resampling of the occupied clusters (fixed out-of-fold fits).
    Each group carries its original record count. No refits. Use draws in
    blocks to bound peak memory when there are many catalogue sequences.
    """
    units, ids, counts = np.unique(group,return_inverse=True,return_counts=True)
    n=len(units)
    if n<2:
        raise ValueError("Too few independent units")
    sums=np.column_stack([np.bincount(ids,weights=x) for x in matrix.T])
    rng=np.random.default_rng(seed)
    ratios=np.empty((iters,sums.shape[1]))
    # Each row is an independent sample of n sequence IDs with replacement.
    block = min(2048,max(1,2500000//n))
    den = counts.astype(float)
    for i in range(0,iters,block):
        m = min(block,iters-i)
        picks = rng.integers(n,size=(m,n))
        weights=np.bincount((picks+np.arange(m)[:,None]*n).ravel(),minlength=m*n)
        w=weights.reshape(m,n).astype(float)
        with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
            values=(w@sums)/(w@den)[:,None]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite bootstrap draw")
        ratios[i:i+m]=values
    return ratios


def infer(tag,y,t,fold,ev,seq,sta,pts,major):
    cols,records,by_group = [],[],[]
    for key in major:
        if key not in pts:
            continue
        for j,s in enumerate(DURATIONS):
            cols.append((key,j,s))
    for label,mask in [("all",np.ones(len(y),bool)),("high",y>=t)]:
        units=seq[mask]
        diffs=np.empty((len(units),len(cols)))
        for b,(k,j,sec) in enumerate(cols):
            diffs[:,b]=abs(pts[k][mask,j]-y[mask])-abs(pts["mix"][mask,j]-y[mask])
        iters=9999 if label=="high" else 1999
        boot=resample(diffs,units,iters,21411+int(label=="high"))
        for i,(key,j,sec) in enumerate(cols):
            info=dict(catalogue=tag,endpoint=label,method=key,seconds=sec)
            d=diffs[:,i]
            for name,group in (("record",None),("sequence",units),("event",ev[mask]),
                               ("station",sta[mask]),("fold",fold[mask])):
                g=group if group is not None else np.arange(len(d))
                by_group.append(dict(**info,unit=name,**group_risk(d,g)))
            stats=jackknife(d,units)
            q=np.quantile(boot[:,i],[.025,.975,.95])
            upper=stats["delta"]+student.ppf(.95,stats["groups"]-1)*stats["se"]
            records.append(dict(**info,**stats,one_sided_upper=upper,
                                draws=iters,boot_lower=q[0],boot_upper=q[1],boot95=q[2],
                                fraction_nonnegative=np.mean(boot[:,i]>=0.)))
        del diffs
    return pd.DataFrame(records),pd.DataFrame(by_group)


def stratified(cat,t,y,fold,ev,seq,sta,family,kind,dist,pts):
    masks=[("all",np.ones(len(y),bool)),("below_T",y<t),("last_unit",(y>=t-1)&(y<t))]
    for cut in sorted(set([4,t-1,t,t+1])):
        masks.append((f"M{cut}plus",y>=cut))
    for f in range(5):
        masks.append((f"fold_{f}",fold==f))
    for key,values in (("channel",family),("magnitude_scale",kind)):
        for v in np.unique(values):
            if (values==v).sum()>=50:
                masks.append((key+"_"+str(v),values==v))
    if cat=="cwa":
        masks.append(("velocity",np.isin(family,["EH","HH"])))
    for a,b in [(0,50),(50,150),(150,500),(500,np.inf)]:
        masks.append((f"distance_{a}_{b}",(dist>=a)&(dist<b)))
    unseen=np.zeros(len(y),bool)
    for f in range(5):
        banned=np.unique(sta[fold!=f])
        unseen[fold==f]=~np.isin(sta[fold==f],banned)
    masks.append(("new_station",unseen))
    rows=[]
    for key,mask in masks:
        ix=np.flatnonzero(mask)
        if not len(ix):
            continue
        a=y[ix]
        tail=a>=t
        num=dict(n=len(a),events=np.unique(ev[ix]).size,groups=np.unique(seq[ix]).size,
                 high_records=int(tail.sum()),high_sequences=np.unique(seq[ix][tail]).size)
        for j,sec in enumerate(DURATIONS):
            r=pts["mix"][ix,j]
            base=abs(r-a)
            for name,x in pts.items():
                z=x[ix,j]
                err=abs(z-a)
                if not np.isfinite(err).all():
                    raise ValueError("Nonfinite stratum")
                d=err-base
                rows.append(dict(catalogue=cat,stratum=key,method=name,seconds=sec,**num,
                                 MAE=err.mean(),d_MAE=d.mean(),bias=(z-a).mean(),
                                 helped=(d< -1.e-7).sum(),harmed=(d>1.e-7).sum(),
                                 high_MAE=err[tail].mean() if tail.any() else np.nan,
                                 d_tail=d[tail].mean() if tail.any() else np.nan,
                                 high_harmed=(d[tail]>1.e-7).sum()))
    return pd.DataFrame(rows)


def family_info(folder,cat):
    # Only locally generated metadata from our preparation pipeline.
    with np.load(folder/"meta.npz",allow_pickle=True) as z:
        sta,kind,dist = z["station"],z["mag_type"],z["hyp_km"]
        family=z["family"]
        if cat=="instance":
            values=np.unique(pd.read_csv(folder/"metadata.csv",usecols=["station_channels"],
                                         keep_default_na=False).station_channels.to_numpy(str))
            family=values[family]
        elif "families" in z:
            family=z["families"][family]
    return sta,family.astype(str),kind.astype(str),dist


def run(tag,root,dest,ordered):
    folder=root/tag
    src=tag.split("_")[0]
    y,f,ev,seq=metadata(root/src,src,full=src!="ceed")
    sta,family,kind,dist=family_info(root/src,src)
    t=CUTOFF[tag]
    pts=read_actions(tag,folder,ordered)
    suffix=tag+("_ordered" if ordered else "")
    if any(v.shape!=(len(y),3) for v in pts.values()):
        raise ValueError("Record dimensions differ")
    major=ORDERED if ordered else ("P1","P2","P3","P4","P5","P6","F","eqdgr","ordinary")
    estimates,stress=infer(tag,y,t,f,ev,seq,sta,pts,major)
    estimates.to_csv(dest/f"paired_{suffix}.csv",index=False,float_format="%.12g")
    stress.to_csv(dest/f"weighting_{suffix}.csv",index=False,float_format="%.12g")
    print(tag,"bootstrap and reweighting done",flush=True)
    scores=stratified(tag,t,y,f,ev,seq,sta,family,kind,dist,pts)
    scores.to_csv(dest/f"subgroups_{suffix}.csv",index=False,float_format="%.12g")
    print(tag,"subgroups done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",choices=CUTOFF,nargs="+")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--ordered",action="store_true")
    args=p.parse_args()
    for cat in args.catalogues:
        run(cat,args.root,args.dest,args.ordered)
