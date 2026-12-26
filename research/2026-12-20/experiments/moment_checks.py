"""P8 deployment checks, out-of-sample bounds, cross-threshold and shift diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.moment import empirical
from experiments.moment_audit import GROUPS,KNOTS,evidence,proposal
from experiments.ordered_decision import load_ordered
from experiments.paired import family_info,infer,stratified
from experiments.projection import UniformBins
from experiments.replay import DURATIONS


def panel(folder,ordered,j,f,fold,y,t):
    with np.load(folder/"pricing"/f"panel{f}.npz") as a:
        ix,r,w = a["ix"],a["r"][:,j].astype(float),a["weight"]
    with np.load(ordered/f"full_panel{f}.npz") as a:
        if (fold[ix]==f).any() or not np.array_equal(ix,a["ix"]) or not np.array_equal(w,a["weight"]):
            raise ValueError("Unsafe training inputs")
        p = a["p"][:,j]
    v = evidence(y[ix],r,t,UniformBins(p),w)
    return v,v.fit("joint")


def diagnostics(y,r,d,g,t,info,sol):
    w,h,p = empirical(KNOTS,y,r,d,g,np.ones(len(y)),GROUPS,t)
    bound,q = info.bounds("joint")
    worst = sol.low_curve
    s = sol.step
    move = d*s[g]
    total = np.maximum(w.sum(),1.e-15)
    def share(z):
        return float(w@z)/total
    measured = abs(y-r)-abs(y-r-move)
    model = np.array([2*np.interp(b,KNOTS,a)-b for a,b in zip(worst,s)])
    part = np.bincount(g,weights=measured,minlength=GROUPS)/len(y)
    actual = float(measured.mean())
    counted = np.bincount(g,minlength=GROUPS)
    used = np.bincount(g,weights=move,minlength=GROUPS)
    return dict(n=len(y),unseen_fraction=np.mean(info.mass[g]==0.),
                test_occupied=int((w>0).sum()),unseen_occupied=int(((w>0)&(info.mass==0)).sum()),
                unseen_movement=share(info.mass==0.),n_changed=int((move>0.).sum()),
                train_model_gain=sol.mean_gain,test_model_gain=w@model,actual_gain=actual,
                gain_gap=actual-w@model,train_model_high=sol.tail_gain,
                test_model_high=(w*q)@s,actual_high=(measured*(y>=t)).mean(),
                tail_floor_violation=share(p<q-1.e-9),
                knot_violation=share((h<bound-1.e-9).any(1)),
                action_violation=share(part<w*model-1.e-11),
                largest_group=counted.max()/len(y),
                largest_move_share=used.max()/max(1.e-15,used.sum()),
                hull_lift=float(np.abs(worst-bound).max()))


def compare(y,ev,seq,t,cat,name,a,ref,key):
    rows = []
    for j,sec in enumerate(DURATIONS):
        r,x = ref[:,j],a[:,j]
        up,down = (x>=t)&(r<t),(x<t)&(r>=t)
        bflip = (x>=t-.05)!=(r>=t-.05)
        near = (y>=t-1.)&(y<t)
        high = y>=t
        stats = summarize(y,ev,seq,t,x,r)
        if name=="P8" and key in ("mix","strict_mix"):
            if (stats["alert_flips"] or stats["tail_harmed"] or up.any() or down.any() or
              (x<r).any() or (x[r>=t]!=r[r>=t]).any()):
                raise AssertionError("Protection failure")
        rows.append(dict(catalogue=cat,method=name,reference=key,seconds=sec,T=t,
                         new_true_crossings=(up&high).sum(),new_false_crossings=(up&~high).sum(),
                         lost_true_crossings=(down&high).sum(),lost_false_crossings=(down&~high).sum(),
                         center_changes=bflip.sum(),bin_false_new=(bflip&~high&(r<t-.05)).sum(),
                         bin_true_new=(bflip&high&(r<t-.05)).sum(),
                         d_MAE_near=(np.abs(x-y)-np.abs(r-y))[near].mean(),
                         **stats,**cvar_band(abs(x-y),abs(r-y))))
    return rows


def run(cat,root,dest):
    src = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    folder,ordered = root/cat,root/(src+"_ordered")
    t = CUTOFF[cat]
    p = np.load(ordered/"full_static.npy",mmap_mode="r")
    b = np.load(folder/"mix_identity.npy",mmap_mode="r")
    with np.load(folder/"ordered_full.npz") as v:
        r = v["mix"].astype(float)
        mid = v["P7"]
        fixed = v["P7_projected"]
        extra = {k:v[k] for k in ("free15","strict_mix") if k in v.files}
    with np.load(folder/"moment_static.npz") as v:
        pts = {"mix":r,"P8":v["joint"],"observed":v["observed"],"nominal":v["nominal"],
               "safe_mean":v["safe_mean"]}
    with np.load(folder/"moment.npz") as v:
        pts["P8_pool"] = v["joint"]
    strict = np.full_like(r,np.nan) if "strict_mix" in extra else None
    detailed = []
    for f in range(5):
        ix = np.flatnonzero(fold==f)
        for j,sec in enumerate(DURATIONS):
            loaded = load_ordered(dest,cat,f,sec)
            info,sol = panel(folder,ordered,j,f,fold,y,t)
            np.testing.assert_allclose(loaded.step,sol.step,rtol=0,atol=1.e-9)
            delta = np.zeros(3)
            groups = np.full(len(ix),-1)
            movement = np.full(len(ix),np.nan)
            for i in range(0,len(ix),8192):
                ids = ix[i:i+8192]
                current = loaded(b[ids,j],p[ids,j])
                for pos,(name,control) in enumerate([("mix",r),("P7",mid),("P8",pts["P8"])]):
                    diff = np.max(np.abs(current[name]-control[ids,j]))
                    if not np.isfinite(diff) or diff>2.e-8:
                        raise ValueError("Deployed and stored decisions disagree")
                    delta[pos] = max(delta[pos],diff)
                d,g = proposal(UniformBins(p[ids,j]),r[ids,j],t)
                groups[i:i+len(ids)],movement[i:i+len(ids)] = g,d
                if strict is not None:
                    strict[ids,j] = loaded.points(extra["strict_mix"][ids,j],p[ids,j])["P8"]
            details = diagnostics(y[ix],r[ix,j],movement,groups,t,info,sol)
            detailed.append(dict(catalogue=cat,fold=f,seconds=sec,diff_mix=delta[0],
                                 diff_P7=delta[1],diff_P8=delta[2],**details))
        print(cat,"audit",f,flush=True)
    pd.DataFrame(detailed).to_csv(dest/f"moment_shift_{cat}.csv",index=False,float_format="%.12g")
    comparisons = []
    for name,x in pts.items():
        comparisons.extend(compare(y,ev,seq,t,cat,name,x,r,"mix"))
    rivals = dict(P7=mid,P7_projected=fixed)
    if "free15" in extra:
        rivals["free15"] = extra["free15"]
    for name,v in rivals.items():
        comparisons.extend(compare(y,ev,seq,t,cat,"P8",pts["P8"],v,name))
    if strict is not None:
        np.save(folder/"strict_P8.npy",strict)
        comparisons.extend(compare(y,ev,seq,t,cat,"P8",strict,extra["strict_mix"],"strict_mix"))
    frame = pd.DataFrame(comparisons)
    frame.to_csv(dest/f"moment_compare_{cat}.csv",index=False,float_format="%.12g")
    print(frame.query("method=='P8'")[["reference","seconds","d_MAE","d_tail","center_changes"]].round(6))
    sta,family,kind,dist = family_info(root/src,src)
    estimates,stress = infer(cat,y,t,fold,ev,seq,sta,pts,tuple(pts)[1:])
    estimates.to_csv(dest/f"paired_{cat}_moment.csv",index=False,float_format="%.12g")
    stress.to_csv(dest/f"weighting_{cat}_moment.csv",index=False,float_format="%.12g")
    subgroup = stratified(cat,t,y,fold,ev,seq,sta,family,kind,dist,pts)
    subgroup.to_csv(dest/f"subgroups_{cat}_moment.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    a = ap.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest)
