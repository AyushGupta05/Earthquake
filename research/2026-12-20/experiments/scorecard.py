"""Recalculate the scorecard directly from cached out-of-fold point forecasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize,event_avg
from experiments.paired import read_actions
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.stress import both_preserved

P = tuple("P"+str(i) for i in range(1,12))
BOOK = {
    "mix":(3,"Free mixture"),
    "mixgr":(3,"Free amplitude with prior"),
    "mixdgr":(3,"Free with distance training"),
    "eqgr":(3,"Equivariant prior"),
    "eqdgr":(3,"Equivariant distance model"),
    "pool":(15,"Average probability, median"),
    "F":(9,"Free pool, protected 47th percentile"),
    "ordinary":(15,"Ordinary boosted residual"),
    "weighted_protected":(15,"Protected fitted tilt"),
    "P1":(15,"Local loss constraint"),
    "P2":(15,"Robust tail price"),
    "P3":(15,"Price with worst-error constraint"),
    "P4":(15,"Calibrated residual sign"),
    "P5":(15,"Agreement with a free-model floor"),
    "P6":(15,"Conditional tail objective"),
    "P7":(6,"Ordered amplitude blend"),
    "P8":(6,"Ordered amplitude with grouped steps"),
    "P9":(9,"Amplitude and distance blend"),
    "P10":(6,"Ranked allocation of corrections"),
    "P11":(15,"Rank-to-quantile rule"),
    "P11_static":(6,"Rank-to-quantile rule on ordered response"),
    "P11_joint":(18,"Rank-to-quantile rule with both sources"),
    "P11_probability":(15,"Probability allocation at the same budget"),
    "P11_uniform":(15,"Equal priority at the same budget"),
    "P11_reverse":(15,"Reversed order at the same budget"),
    "P11_median":(15,"Clipped median with the P11 ceiling"),
    "P11_triple":(15,"Clipped threefold tilt with the P11 ceiling"),
    "P11_zero":(15,"No spending with the P11 ceiling"),
    "P10_margin":(6,"Ranked allocation with rounding margin"),
    "P10_pool":(15,"Ranked allocation on the original pool"),
    "P10_uniform":(6,"Allocation without priority"),
    "P10_calibrated":(6,"Allocation by probability"),
    "P5_margin_both":(15,"Agreement with rounding margin"),
    "P8_margin_both":(6,"Grouped steps with rounding margin"),
    "P8_pool":(15,"Grouped steps on original pool"),
    "P7_projected":(6,"Protected amplitude blend"),
    "P7_margin_both":(6,"Protected blend with rounding margin"),
    "P9_protected":(9,"Protected distance blend"),
    "static_median":(3,"Ordered amplitude median"),
    "P2_static":(6,"Tail price on ordered response"),
    "P6_static":(6,"Conditional price on ordered response"),
    "midpoint_w1":(6,"Amplitude blend without tilt"),
    "midpoint_w2":(6,"Amplitude blend with 2× tilt"),
    "no_static":(9,"Distance blend without ordered response"),
    "no_distance":(9,"Distance blend without distance training"),
    "likelihood_pool":(9,"Distance and amplitude probability pool"),
    "free15":(15,"Fifteen independent free networks"),
}
PROTECTED = {"P1","P2","P3","P4","P5","P6","P8","P8_pool","P8_margin_both","P7_projected",
             "P10","P10_margin","P10_pool","P10_uniform","P10_calibrated","P5_margin_both",
             "P7_margin_both","P9_protected","F","P2_static","P6_static"}
PROTECTED.update(k for k in BOOK if k.startswith("P11"))


def quantile_name(source,key):
    if source!="pool":
        return "P11_"+source if key=="P11" else "unused_"+source+"_"+key
    return "P11" if key=="P11" else "P11_"+key


def predictions(tag,root,base_only):
    folder = root/tag
    t = CUTOFF[tag]
    pts = read_actions(tag,folder)
    pts["P5_margin_both"] = both_preserved(pts["mix"],pts["P5"],t)
    for source in (["pool"] if base_only else ["pool","static","joint"]):
        path=folder/f"quantile_{source}.npz"
        if base_only and not path.exists():
            continue
        with np.load(path) as z:
            for key in z.files:
                name=quantile_name(source,key)
                if name in BOOK:
                    pts[name]=z[key]
    if base_only:
        return pts
    with np.load(folder/"ordered_full.npz") as z:
        if not np.array_equal(z["mix"],pts["mix"]):
            raise ValueError("Reference changed between experiments")
        pts.update({k:z[k] for k in ("P7","P7_projected","P7_margin_both","static_median",
                                     "P2_static","P6_static","midpoint_w1","midpoint_w2")})
    with np.load(folder/"moment_static.npz") as z:
        pts["P8"] = z["joint"]
        pts["P8_margin_both"] = both_preserved(pts["mix"],pts["P8"],t)
    with np.load(folder/"moment.npz") as z:
        pts["P8_pool"] = z["joint"]
    with np.load(folder/"blend.npz") as z:
        pts.update({k:z[k] for k in ("P9","P9_protected","no_static","no_distance","likelihood_pool")})
    with np.load(folder/"rank_static.npz") as z:
        np.testing.assert_array_equal(pts["P8"],z["P8"])
        pts.update(P10=z["P10"],P10_margin=z["P10_margin"],
                   P10_uniform=z["uniform"],P10_calibrated=z["calibrated"])
    with np.load(folder/"rank_pool.npz") as z:
        pts["P10_pool"] = z["P10"]
    if not set(P)<=set(pts):
        raise ValueError("One or more candidate families missing")
    return pts


def reference_estimates(tag,dest,base_only):
    suffixes = [""] if base_only else ["","_ordered","_moment","_blend"]
    frames = [pd.read_csv(dest/f"paired_{tag}{suffix}.csv") for suffix in suffixes]
    for source in (["pool"] if base_only else ["pool","static","joint"]):
        path=dest/f"paired_quantile_{tag}_{source}.csv"
        if base_only and not path.exists():
            continue
        q=pd.read_csv(path)
        q["method"]=q.method.map(lambda m:quantile_name(source,m))
        frames.append(q[q.method.isin(BOOK)])
    if not base_only:
        frames.append(pd.read_csv(dest/f"paired_rank_{tag}.csv"))
    data = pd.concat(frames,ignore_index=True)
    if set(data.catalogue)!={tag}:
        raise ValueError("Catalogue mismatch")
    return data.set_index(["method","seconds","endpoint"],verify_integrity=True)


def score(tag,root,dest,base_only=False):
    src = tag.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    paired = reference_estimates(tag,dest,base_only)
    pts = predictions(tag,root,base_only)
    t = CUTOFF[tag]
    high = y>=t
    near = (y>=t-1)&~high
    rows = []
    for method in BOOK:
        if method not in pts:
            continue
        if pts[method].shape!=(len(y),3):
            raise ValueError("Forecast shape")
        n,desc = BOOK[method]
        for j,sec in enumerate(DURATIONS):
            ref = pts["mix"][:,j].astype(float)
            a = pts[method][:,j].astype(float)
            old = abs(y-ref)
            err = abs(y-a)
            delta = err-old
            up,down = (ref<t)&(a>=t),(ref>=t)&(a<t)
            bflip = (ref>=t-.05)!=(a>=t-.05)
            stats = summarize(y,ev,seq,t,a,ref)
            band = cvar_band(err,old)
            if method in PROTECTED and (stats["tail_harmed"] or stats["alert_flips"]):
                raise ArithmeticError(("Individual protection failed",tag,method,sec))
            if method.startswith(("P10","P11")) or method in ("P8","P8_pool","P8_margin_both",
                                                        "P7_margin_both","P9_protected","P5_margin_both"):
                if (up|down).any():
                    raise ArithmeticError("High threshold changed")
            if (method.startswith("P11") or method in ("P8_margin_both","P7_margin_both","P9_protected",
                          "P10_margin","P5_margin_both")) and bflip.any():
                raise ArithmeticError(("Rounding boundary changed",tag,method,sec))
            for label,d in (("all",delta),("high",delta[high])):
                key = (method,sec,label)
                if key in paired.index:
                    match = paired.loc[key]
                    if abs(match.delta-d.mean())>1.e-10:
                        raise ArithmeticError(("Different estimates",tag,method,sec,label))
                    stats.update({label+"_"+name:match[name] for name in
                                  ("one_sided_upper","boot_lower","boot_upper","boot95","fraction_nonnegative")})
                elif method in P:
                    raise ValueError(("No paired test",key))
            ok = bool(delta.mean()<=0. and delta[high].mean()<0.)
            # Bonferroni is per fixed method over the original thirty endpoints.
            rows.append(dict(catalogue=tag,seconds=sec,method=method,name=desc,models=n,
                threshold=t,historical=tag in THRESHOLDS,point_pass=ok,
                full_band_pass=ok and band["worst_d_CVaR"]<=0.,
                legacy_tolerance_pass=delta.mean()<=.002 and delta[high].mean()<0.,
                family_pass=ok and stats["all_upper_family"]<=0. and stats["high_upper_family"]<0.,
                reference_MAE=old.mean(),reference_tail=old[high].mean(),
                event_MAE=event_avg(err,ev),d_event_all=event_avg(delta,ev),
                reference_non_tail=old[~high].mean(),d_MAE_low=delta[~high].mean(),
                d_MAE_near=delta[near].mean() if near.any() else np.nan,
                d_M4=delta[y>=4.].mean(),d_Tplus1=delta[y>=t+1].mean() if (y>=t+1).any() else np.nan,
                pct_all=100*delta.mean()/old.mean(),pct_high=100*delta[high].mean()/old[high].mean(),
                new_true=(up&high).sum(),new_false=(up&~high).sum(),lost_true=(down&high).sum(),
                lost_false=(down&~high).sum(),bin_changes=bflip.sum(),
                all_events=np.unique(ev).size,n_changed=int((abs(a-ref)>1.e-7).sum()),
                **stats,**band))
    result = pd.DataFrame(rows)
    name = f"scorecard_{tag}"+("_base" if base_only else "")+".csv"
    result.to_csv(dest/name,index=False,float_format="%.16g")
    print(tag,result[result.method.isin(P)].groupby("method").agg(
          {"point_pass":"sum","full_band_pass":"sum","family_pass":"sum","d_MAE":"max","d_tail":"max"}).round(7))
    return result


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--base-only",action="store_true")
    a = ap.parse_args()
    for tag in a.catalogues:
        score(tag,a.root,a.dest,a.base_only)
