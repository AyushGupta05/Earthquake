"""Evaluate all reported actions against common retrospective control sets."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.blend_oracle import interval
from experiments.decision import CUTOFF
from experiments.oracle_audit import SETS
from experiments.price_frontier import support_path
from experiments.replay import DURATIONS


SOURCES = ("coverage","surplus","tilt","lattice","landmark","menu","cost",
           "price24","student","gain","geometry")
RIVALS = ("mix","pool","eqdgr","mixdgr","free15","ordinary","P21_probe","P23_independent")
COLUMNS = ["seconds","family","ratio","d_MAE","d_tail"]


def table(tag,dest,extra=()):
    stem = dest/f"ledger_{tag}"
    main = stem.with_suffix(".csv")
    if not main.exists():
        main = dest/f"ledger_{tag}_base.csv"
    frames = []
    for source in ("base",*SOURCES,*extra):
        path = main if source=="base" else dest/f"ledger_{tag}_{source}.csv"
        if not path.exists() and source in SOURCES:
            continue
        x = pd.read_csv(path)
        if set(x.catalogue)!={tag} or set(x.seconds)!=set(DURATIONS):
            raise ValueError(f"Misidentified catalogue at {path}")
        x["bank"] = source
        frames.append(x)
    a = pd.concat(frames,ignore_index=True)
    a.set_index(["method","seconds"],verify_integrity=True)
    if (a.method.value_counts()!=3).any():
        raise ValueError("Missing ledger cells")
    for d in DURATIONS:
        s = a[a.seconds==d]
        for ref,key,delta in [("reference_MAE","MAE","d_MAE"),("reference_tail","tail_MAE","d_tail")]:
            v = s.loc[s.method=="mix",key].item()
            np.testing.assert_allclose(s[ref],v,atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(s[key]-s[delta],v,atol=1.e-10,rtol=0.)
    return a


def curves(tag,dest):
    t = CUTOFF[tag]
    label = f"{tag}_m{t}" if tag.endswith("_local") else tag
    orig = pd.read_csv(dest/f"frontier_{label}.csv",usecols=COLUMNS)
    files = [dest/f"{s}_curves_{tag}.csv" for s in ("midpoint","moment")]
    mid,static = (pd.read_csv(p,usecols=COLUMNS) if p.exists() else
                  pd.DataFrame([],columns=COLUMNS) for p in files)
    controls = {"mix3":orig[orig.family.str.startswith(("mix_","constant","protected_constant"))],
                "single_head":orig[~orig.family.str.startswith(("free15_","pool_","blend_","protected_"))],
                "pool":orig[orig.family.str.startswith(("pool_","blend_"))],"sweep":orig}
    if len(mid):
        old = mid[~mid.family.str.startswith("static_")]
        controls["previous"] = pd.concat((orig,old),ignore_index=True)
        if len(static):
            controls["including_static"] = pd.concat((orig,mid,static),ignore_index=True)
    path = dest/f"price_hull_{tag}.csv"
    if path.exists():
        p = pd.read_csv(path)
        p = p[p.power=="union"].assign(family="union",ratio=1.)
        controls["price_path"] = p[COLUMNS]
    if tag.endswith("_local"):
        controls["free15"] = orig[orig.family.str.startswith("free15_")]
    for key,v in controls.items():
        if (set(v.seconds)!=set(DURATIONS)
                or not np.isfinite(v[["d_MAE","d_tail","ratio"]].values).all()):
            raise ValueError("Incomplete controls "+key)
    return controls


def compare(measured,b,*,hull_only=False):
    m,h = b.d_MAE.to_numpy(),b.d_tail.to_numpy()
    section,_ = support_path(np.stack((m,h)))
    x,y = m[section],h[section]
    a,z = measured.d_MAE.to_numpy(),measured.d_tail.to_numpy()
    # Keep unsupported Pareto points for the deterministic, single-rule rival.
    ordered = np.lexsort((h,m))
    running = np.minimum.accumulate(h[ordered])
    efficient = ordered[np.r_[True,running[1:]<running[:-1]]]
    idx = np.searchsorted(m[efficient],a+1.e-11,side="right")-1
    cheap = idx<0
    best_row = b.iloc[efficient[np.maximum(idx,0)]]
    coin = np.interp(a+1.e-11,x,y,left=np.inf)
    price = np.interp(z+1.e-11,y[::-1],x[::-1],left=np.inf)
    data = measured[["catalogue","method","seconds","models","d_MAE","d_tail"]].copy()
    data["points"] = len(b)
    data["cheaper"] = cheap
    data["minimum"] = x[0]
    data["minimum_high"] = y[-1]
    data["best_high"] = np.where(cheap,np.nan,best_row.d_tail.to_numpy())
    data["best_family"] = np.where(cheap,"",best_row.family.to_numpy())
    data["ratio"] = np.where(cheap,np.nan,best_row.ratio.to_numpy())
    data["interpolated_high"] = np.where(cheap,np.nan,coin)
    data["mean_needed"] = price
    data["extra_mean_to_match"] = price-a
    data["wins_single"] = cheap|(z<best_row.d_tail.to_numpy()-1.e-11)
    data["has_single"] = not hull_only
    if hull_only:
        # A lower hull may omit any number of unsupported deterministic choices.
        for name in ("best_high","best_family","ratio","wins_single"):
            data[name] = np.nan
    for key,s in (("wins",0.),("wins_100",.0001),("wins_500",.0005)):
        opt = np.interp(a+s+1.e-11,x,y,left=np.inf)
        data[key] = z<opt-1.e-11
    return data


def match_blend(tag,d,kind,measured,dest):
    stem = f"oracle_{tag}_{kind}"
    mix = pd.read_csv(dest/f"{stem}_mixtures.csv",float_precision="round_trip")
    br = pd.read_csv(dest/f"{stem}_bounds.csv",float_precision="round_trip")
    if (set(mix.catalogue)!={tag} or set(br.catalogue)!={tag}
            or set(br.rival)!={kind} or set(mix.rival)!={kind}):
        raise ValueError("Mismatched envelope inputs")
    a = mix[mix.seconds==d].sort_values("index")
    b = br[br.seconds==d].sort_values("index")
    risk = np.array([a.d_MAE,a.d_tail])
    edge,bound = b.price.to_numpy(),b.lower.to_numpy()
    rows = []
    for row in measured.itertuples():
        base = np.array([row.reference_MAE,row.reference_tail])
        goal = np.array([row.d_MAE,row.d_tail])
        rec = interval(risk,edge,bound,goal,base)
        rows.append(dict(catalogue=tag,seconds=d,method=row.method,models=row.models,
                    rival=kind,d_MAE=row.d_MAE,d_tail=row.d_tail,**rec))
    return rows


def run(tag,dest,extra):
    data = table(tag,dest,extra)
    controls = curves(tag,dest)
    coins,convex,fixed = [],[],[]
    for d in DURATIONS:
        measured = data[data.seconds==d]
        for key,grid in controls.items():
            less = compare(measured,grid[grid.seconds==d],hull_only=key=="price_path")
            coins.append(less.assign(rival=key))
        for kind in SETS:
            if (dest/f"oracle_{tag}_{kind}_bounds.csv").is_file():
                convex.extend(match_blend(tag,d,kind,measured,dest))
        for name in RIVALS:
            target = measured[measured.method==name]
            if not len(target):
                continue
            comp = measured[["catalogue","method","seconds","models"]].copy()
            comp["reference"] = name
            for x in ("MAE","tail_MAE","non_tail_MAE","event_MAE","event_tail","CVaR95","CVaR99"):
                comp["d_"+x] = measured[x]-target[x].item()
            comp["point"] = (comp.d_MAE<=0.)&(comp.d_tail_MAE<0.)
            fixed.append(comp)
    for what,frames in (("sweeps",coins),("controls",fixed)):
        pd.concat(frames,ignore_index=True).to_csv(dest/f"bench_{tag}_{what}.csv",index=False)
    if convex:
        pd.DataFrame(convex).to_csv(dest/f"bench_{tag}_blend.csv",index=False)
    out = pd.concat(coins)
    print(tag,"randomized sweep wins",out[(out.rival=="sweep")&out.method.isin(
            ["P11","P18","P19_min","P21","P23","P24","P25","P26","P28"])].groupby(
            "method")[["cheaper","wins","wins_100","wins_500"]].sum().to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--extra",nargs="*",default=[])
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    for tag in a.tags:
        run(tag,a.dest,a.extra)
