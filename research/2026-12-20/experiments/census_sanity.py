"""P55. Station alert accounting, actual record labels and separate overlap screens."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.event_matches import CUT
from experiments.metrics import event_avg, metadata
from experiments.replay import DURATIONS
from experiments.stops_audit import pool_estimate


BANK = dict(vote=["P49"],revision=["P41","P41_open"],uncross=["P36","P36_binary_mean"],
            tilt=["P19_min"],stops=["P32"],surplus=["P18"])
BASE = ("mix","pool","eqdgr")


def scores(folder,tag,stage,bank):
    suffix = "" if stage=="archive" else "_"+stage
    out = {}
    for key,fields in bank.items():
        with np.load(folder/f"{key}{suffix}.npz") as src:
            if "mix" in out:
                np.testing.assert_array_equal(out["mix"],src["mix"])
            else:
                out["mix"] = src["mix"]
            for name in fields:
                out[name] = src[name]
    if stage=="archive":
        stem = "actions_m"+str(CUTOFF[tag]) if tag.endswith("_local") else "actions"
    else:
        stem = f"check_{stage}_extended"
    with np.load(folder/(stem+".npz")) as z:
        np.testing.assert_array_equal(out["mix"],z["mix"])
        out["eqdgr"] = z["eqdgr"]
    out["pool"] = pool_estimate(tag,folder,stage,CUTOFF[tag])
    if any(a.shape!=out["mix"].shape or not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Inconsistent forecasts")
    return out


def expand(mask,group):
    return (np.bincount(group,weights=mask)>0)[group]


def exclusions(folder,screen,src,fold,ev):
    mask = dict(none=np.zeros(len(ev),bool))
    with np.load(folder/"overlap.npz") as z:
        np.testing.assert_array_equal(z["fold"],fold)
        mask["zero"] = z["zero"].any(1)
        mask["wave_cross"] = z["exclude"].any(1)
    with np.load(screen/"shared_origins.npz") as z:
        if set(z["catalogues"])!=set(CUT):
            raise ValueError("Missing catalogue")
        mask["origin_cross"] = z["broad_"+src][ev]
        mask["other_sources"] = np.logical_or.reduce([z["broad_"+k] for k in CUT if k!=src])[ev]
        mask["california"] = z["broad_ceed"][ev]
    mask["internal"] = mask["zero"]|mask["wave_cross"]|mask["origin_cross"]
    if src=="ceed":
        with np.load(folder/"meta.npz") as z:
            t = pd.read_csv(folder/"events.csv").t.to_numpy()
            mask["lag"] = z["time"]*1.e-9<=t[ev]
            mask["internal"] |= mask["lag"]
    mask["internal_event"] = expand(mask["internal"],ev)
    mask["combined"] = mask["internal"]|mask["other_sources"]
    mask["combined_event"] = expand(mask["combined"],ev)
    if src=="stead":
        with np.load(folder/"location_screen.npz") as z:
            np.testing.assert_array_equal(z["ei"],ev)
            for k in ("wide","repeat","multi"):
                mask[k] = expand(z[k],ev)
        mask["all_flags"] = mask["combined_event"]|mask["wide"]|mask["repeat"]|mask["multi"]
    return mask


def alarms(y,x,r,t,ev):
    high = y>=t
    result = []
    for level in (4.,float(t)):
        for cut in (level,level-.05):
            u = y>=level
            old,new = r>=cut,x>=cut
            up,down = new&~old,old&~new
            result.append(dict(boundary=cut,target=level,rows=len(y),high=int(u.sum()),
                 true_before=(old&u).sum(),true_after=(new&u).sum(),
                 false_before=(old&~u).sum(),false_after=(new&~u).sum(),
                 new_false=(up&~u).sum(),removed_false=(down&~u).sum(),
                 new_true=(up&u).sum(),removed_true=(down&u).sum()))
    tail = y[high]
    harm = abs(x[high]-tail)-abs(r[high]-tail)
    a,b = x-y,r-y
    return result,dict(high_n=len(harm),harmed=(harm>1.e-7).sum(),helped=(harm< -1.e-7).sum(),
                  worst_increase=harm.max(),large_harm=(harm>=.5).sum(),large_help=(harm<=-.5).sum(),
                  under_high_before=(b[high]<=-1.).sum(),under_high_after=(a[high]<=-1.).sum(),
                  event_one_before=event_avg(abs(b)>=1.,ev),event_one_after=event_avg(abs(a)>=1.,ev),
                  event_tail_before=event_avg(abs(b[high]),ev[high]),
                  event_tail_after=event_avg(abs(a[high]),ev[high]),
                  abs_one_before=(abs(b)>=1.).sum(),abs_one_after=(abs(a)>=1.).sum(),
                  large_over_before=(b>=1.).sum(),large_over_after=(a>=1.).sum())


def summary(y,ev,x,ref,t,idx):
    high = y>=t
    delta = abs(x-y)-abs(ref-y)
    mass = np.bincount(ev)
    by = np.bincount(ev,weights=delta)
    nh = np.bincount(ev,weights=high)
    bh = np.bincount(ev,weights=delta*high)
    d = delta.mean()
    h = delta[high].mean() if high.any() else np.nan
    hs = bh[nh>0]/nh[nh>0]
    return dict(records=len(ev),high_records=int(high.sum()),events=(mass>0).sum(),
                high_events=(nh>0).sum(),event_delta=(by[mass>0]/mass[mass>0]).mean(),
                high_event_delta=hs.mean() if len(hs) else np.nan,events_harmed=(hs>1.e-7).sum(),
                events_helped=(hs< -1.e-7).sum(),all_delta=d,high_delta=h,
                point_pass=bool(d<=0. and h<0.) if len(hs) else None,exclude=idx)


def run(tag,root,dest,screen,stages):
    src = tag.split("_")[0]
    t = CUTOFF[tag]
    y,fold,ev,_ = metadata(root/src,src,full=src!="ceed")
    y = y.astype(float)
    drop = exclusions(root/src,screen/src,src,fold,ev)
    paths = [(k,~m,y) for k,m in drop.items()]
    targets = {"catalogue":y}
    if src=="stead":
        with np.load(root/src/"meta.npz") as z:
            alt = z["source_mag"].astype(float)
        if not np.isfinite(alt).all():
            raise ValueError("Missing per-record labels")
        targets["record"] = alt
        paths.extend((f"record_{k}",~drop[k],alt) for k in ("none","combined","all_flags"))
    for stage in stages:
        table = scores(root/tag,tag,stage,BANK)
        rows,signs,health = [],[],[]
        for j,d in enumerate(DURATIONS[:table["mix"].shape[1]]):
            print(tag,stage,"audit",d,flush=True)
            for method,p in table.items():
                if method in BASE:
                    continue
                meta = dict(catalogue=tag,stage=stage,seconds=d,method=method,threshold=t)
                x = p[:,j].astype(float)
                for baseline in BASE:
                    b = table[baseline][:,j].astype(float)
                    for labels,outcome in targets.items():
                        records,harm = alarms(outcome,x,b,t,ev)
                        signs.extend(dict(meta,reference=baseline,labels=labels,**row) for row in records)
                        health.append(dict(meta,reference=baseline,labels=labels,**harm))
                    # Empty and identical screens are common.
                    cached = {}
                    for key,keep,target in paths:
                        sig = id(target),keep.tobytes()
                        if sig not in cached:
                            cached[sig] = summary(target[keep],ev[keep],x[keep],b[keep],t,key)
                        rows.append(dict(meta,reference=baseline,**{**cached[sig],"exclude":key}))
        for name,content in [("alarm",signs),("impact",health),("exclusion",rows)]:
            pd.DataFrame(content).to_csv(dest/f"{name}_{tag}_{stage}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--screen",type=Path,default=Path(".cache/verified/.cache"))
    a = p.parse_args()
    for tag in a.tags:
        run(tag,a.root,a.dest,a.screen,a.stages)
