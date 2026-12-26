"""P39. Paired forecast comparisons retaining both sequence and station variation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.enrichment import NAMES as ENRICHED
from experiments.exposure import dense_pair
from experiments.ledger import context,component_p
from experiments.metrics import jackknife,event_avg
from experiments.paired import read_actions
from experiments.replay import DURATIONS
from experiments.revisions import sensitivity
from experiments.stress import relabel
from experiments.useful_vote import NAMES as VOTE


GRAPH=["P66","P66_site","P66_weight","P66_alarm","P66_direct","P66_local"]
BANKS={"vote":list(VOTE),"enrich":list(ENRICHED),
       "connections":GRAPH,"connections_held":GRAPH,
       "compact":["P58","P58_unwarped","P58_half","P58_anchor","P58_tilt","P58_alarm","P58_fixed"],
       "calonly":["P60","P60_fallback","P60_half","P60_anchor","P60_tilt","P60_alarm","P60_fixed"],
       "probe":["P15"],"surplus":["P18"],"tilt":["P19_min"],"landmark":["P21","P21_probe"],
       "cost":["P23","P23_independent"],"price24":["P24","P24_mean"],
       "gain":["P26"],"stops":["P32","P32_open","P32_light"],
       "uncross":["P36","P36_raw","P36_binary","P36_mean","P36_binary_mean"],
       "centered":["P35","P35_three","P35_both","P35_motion","P35_original"],
       "localdir":["P37","P37_sensor","P37_three","P37_split"],
       "revision":["P41","P41_open","P41_up","P41_zero","P41_wide","P41_end",
                   "P41_row","P41_split"],
       "resolution":["P42","P42_continuous","P42_first","P42_share","P42_double",
                     "P42_eighth","P42_quarter","P42_half","P42_full"],
       "site":["P43","P43_label","P43_both","P43_three","P43_three_base",
               "P43_three_cont","P43_three_eighth","P43_three_label","P43_three_both"],
       "steps":["P45","P45_peer","P45_both","P45_cont","P45_half","P45_half_site","P45_site",
                "P45_three","P45_three_quarter","P45_three_label","P45_three_site","P45_three_both",
                "P45_three_small","P45_three_cont","P45_three_half_site","P45_station"]}
SOURCES={"vote":("vote",),"enrich":("enrich",),
         "connections":("connections",),"connections_held":("connections_held",),
         "compact":("compact",),"calonly":("calonly",),
         "core":("probe","surplus","tilt","landmark","cost","price24","gain","stops","uncross"),
         "centered":("centered",),"localdir":("localdir",),"revision":("revision",),
         "resolution":("resolution",),"site":("site",),"steps":("steps",)}
CONTROLS=("mix","pool","eqdgr","mixdgr","ordinary","P21_probe","P23_independent","P36_raw")
LEVELS=(0.,.005,.01,.025,.05,.1,.2)


def read(folder,tag,group):
    base=read_actions(tag,folder)
    controls=[*CONTROLS]
    if group in ("compact","calonly"):
        controls.append("P49")
    if group=="connections":
        controls.append("P58")
    if tag.endswith("_local"):
        controls.append("free15")
    targets=["P2","P3"] if group=="core" else []
    points={k:base[k] for k in targets+controls if k in base}
    for key,fields in BANKS.items():
        if key=="calonly" and tag=="instance":
            fields=["P63_pool","P63_mix"]
        names=fields if key in SOURCES[group] else [k for k in fields if k in controls]
        if not names:
            continue
        with np.load(folder/(key+".npz")) as z:
            if "mix" in z:
                np.testing.assert_array_equal(z["mix"],points["mix"])
            if key=="connections_held":
                # Both the booster and the compact rule here use the same
                # independent panel, with the same fallback for Italy.
                points["ordinary"]=z["ordinary"]
                alt="P63_pool" if tag=="instance" else "P60"
                points[alt]=z["P58"]
                controls.append(alt)
            for name in names:
                points[name]=z[name]
                if key in SOURCES[group]:
                    targets.append(name)
    if any(v.shape!=points["mix"].shape or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Incomplete forecasts")
    if set(controls+targets)!=set(points):
        raise ValueError("Missing reference forecasts")
    return points,targets,controls


def resample(total,n,iterations,seed):
    """Multinomial sequence bootstrap operating only on cluster sums."""
    if (n.ndim!=1 or total.ndim!=2 or len(n)!=len(total) or len(n)<2 or
            not np.isfinite(total).all() or (n<=0).any() or iterations<1):
        raise ValueError("Expected occupied clusters and finite sums")
    m=len(n)
    rng=np.random.default_rng(seed)
    out=np.empty((iterations,total.shape[1]))
    block=max(1,min(2048,2500000//m))
    for i in range(0,iterations,block):
        size=min(block,iterations-i)
        draw=rng.integers(m,size=(size,m))
        indices=(draw+m*np.arange(size)[:,None]).ravel()
        w=np.bincount(indices,minlength=size*m).reshape(size,m).astype(float)
        out[i:i+size]=np.dot(w,total)/np.dot(w,n.astype(float))[:,None]
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite bootstrap estimates")
    return out


def crossed(delta,seq,station,pair):
    """Variance of a centered first-order ratio perturbation, conditional on the rows."""
    centered=(delta-delta.mean())/len(delta)
    def variance(x):
        a=np.bincount(x,weights=centered)
        return float(np.dot(a,a))
    s,t,p=map(variance,(seq,station,pair))
    v=s+t-p
    return dict(se_sequence=np.sqrt(s),se_station=np.sqrt(t),se_intersection=np.sqrt(p),
                variance_union=v,se_union=np.sqrt(v) if v>=0. else np.nan,
                se_product=np.sqrt(s+t+p))


def comparisons(tag,ctx,points,targets,controls,counts=(1999,9999)):
    y,ev,seq,sta,clean=(ctx[k] for k in ("y","ev","seq","station","keep"))
    for endpoint,mask,iters in (("all",np.ones_like(y,bool),counts[0]),("high",ctx["high"],counts[1])):
        event,sensor,keep=ev[mask],sta[mask],clean[mask]
        _,units,n=np.unique(seq[mask],return_inverse=True,return_counts=True)
        pair=dense_pair(units,sensor)
        labels=y[mask]
        n_events=len(np.unique(event))
        for j,seconds in enumerate(DURATIONS):
            keys=list(points)
            errors={key:abs(points[key][mask,j].astype(float)-labels) for key in keys}
            total=np.column_stack([np.bincount(units,weights=errors[a]) for a in keys])
            sample=resample(total,n,iters,21411+int(endpoint=="high"))
            bootstrap=dict(zip(keys,sample.T))
            for name in targets:
                for ref in controls:
                    if name==ref:
                        continue
                    delta=errors[name]-errors[ref]
                    stats=jackknife(delta,units)
                    draws=bootstrap[name]-bootstrap[ref]
                    lo,hi=np.quantile(draws,[.025,.975])
                    yield dict(catalogue=tag,endpoint=endpoint,method=name,reference=ref,
                             seconds=seconds,n=len(labels),events=n_events,
                             candidate_MAE=errors[name].mean(),base_MAE=errors[ref].mean(),
                             **stats,**crossed(delta,units,sensor,pair),boot_lower=lo,boot_upper=hi,
                             iterations=iters,boot_better=(draws<0.).mean(),
                             p=component_p(stats["delta"],stats["se"],stats["groups"]),
                             event=event_avg(delta,event),clean_count=int(keep.sum()),
                             clean=delta[keep].mean() if keep.any() else np.nan)


def shifts(tag,ctx,points,targets,t):
    y,e=ctx["y"],ctx["ev"]
    rows,more=[],[]
    for name in targets:
        for j,d in enumerate(DURATIONS):
            r,a=points["mix"][:,j].astype(float),points[name][:,j].astype(float)
            changes=abs(a-y)-abs(r-y)
            info=dict(catalogue=tag,seconds=d,method=name)
            panel=sensitivity(y,e,a,r,t,LEVELS)
            np.testing.assert_allclose([panel[0]["worst_all"],panel[0]["worst_high"]],
                   [changes.mean(),changes[y>=t].mean()],atol=1.e-10,rtol=1.e-8)
            rows.extend(dict(**info,**q) for q in panel)
            for u in sorted({4.,t-1.,t,t+1.}):
                mask=y>=u
                more.append(dict(**info,cutoff=u,n=int(mask.sum()),events=len(np.unique(e[mask])),
                         high_delta=changes[mask].mean() if mask.any() else np.nan,
                         event_delta=event_avg(changes[mask],e[mask]) if mask.any() else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(more)


def run(tag,group,root,dest,chile):
    folder=root/tag
    if tag=="chile" and not chile:
        raise ValueError("Provide the independent Chile labels")
    ctx=context(tag,root)
    pts,names,refs=read(folder,tag,group)
    stem=dest/f"paired_profiles_{tag}_{group}"
    table=pd.DataFrame(comparisons(tag,ctx,pts,names,refs))
    table.to_csv(stem.with_suffix(".csv"),index=False)
    print(tag,group,"paired measurements",len(table),flush=True)
    if tag=="chile":
        relabel(chile,folder,pts,ctx["y"],ctx["ev"],ctx["seq"]).to_csv(
                         dest/f"paired_chile_labels_{group}.csv",index=False)
    check,cuts=shifts(tag,ctx,pts,names,CUTOFF[tag])
    check.to_csv(dest/(stem.name+"_revisions.csv"),index=False)
    cuts.to_csv(dest/(stem.name+"_thresholds.csv"),index=False)
    print(tag,group,"revision and threshold checks",len(check),len(cuts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--chile-source",type=Path)
    p.add_argument("--groups",nargs="+",default=["core"],choices=tuple(SOURCES))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    arg=p.parse_args()
    with threadpool_limits(limits=1):
        for tag in arg.tags:
            for group in arg.groups:
                run(tag,group,arg.root,arg.dest,arg.chile_source)
