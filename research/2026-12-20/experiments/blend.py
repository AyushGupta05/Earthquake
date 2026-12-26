"""Equal-information controls and an explicit nine-network point combination."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.moment_checks import compare
from experiments.paired import family_info,infer,stratified
from experiments.pricing import guarded_cap
from experiments.projection import UniformBins
from experiments.replay import median
from experiments.residual import weighted
from experiments.stress import both_preserved


def act(r,response_tilt,distance_tilt):
    """Each input is a current-time point forecast. No other records are accessed."""
    r,s,d = (np.asarray(v,dtype=float) for v in (r,response_tilt,distance_tilt))
    if r.shape!=s.shape or r.shape!=d.shape or not all(np.isfinite(v).all() for v in (r,s,d)):
        raise ValueError("Invalid points")
    return .5*r+s/3.+d/6.


def from_prob(mix,static,distance,t):
    v = [np.asarray(p) for p in (mix,static,distance)]
    if (v[0].ndim!=2 or v[0].shape[-1]!=101 or not v[0].shape[0] or
        any(p.shape!=v[0].shape for p in v) or not np.isfinite(t) or t<3.95):
        raise ValueError("One complete deadline needed")
    return act(median(v[0]),weighted(UniformBins(v[1]),t,3.),weighted(UniformBins(v[2]),t,3.))


def screen(cat,root,partial=False):
    src = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    t = CUTOFF[cat]
    folder = root/cat
    with np.load(folder/("ordered_one.npz" if partial else "ordered_full.npz")) as z:
        r = z["mix"].astype(float)
        c = z["P7"]
        members = {k:z[k+"_mid_w3"] for k in ("mixdgr","mixgr","eqdgr","eqgr")}
    comparisons = []
    for keys in [("mixdgr",),("eqdgr",),("mixgr","mixdgr"),
                 ("mixgr","mixdgr","eqdgr"),("mixgr","mixdgr","eqdgr","eqgr")]:
        v = np.mean([members[k] for k in keys],axis=0)
        for u in (.5,1/3):
            a = (1-u)*c+u*v
            for row in compare(y,ev,seq,t,cat,"_".join(keys),a,r,"mix"):
                comparisons.append(dict(distance_share=u,static_seeds=1 if partial else 3,**row))
    return pd.DataFrame(comparisons)


def run(cat,root,dest):
    src = cat.split("_")[0]
    t = CUTOFF[cat]
    folder = root/cat
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    v = np.load(root/(src+"_ordered")/"full_static.npy",mmap_mode="r")
    m,d = [np.load(folder/(name+"_identity.npy"),mmap_mode="r") for name in ("mix","mixdgr")]
    with np.load(folder/"ordered_full.npz") as z:
        r = z["mix"].astype(float)
        mid = z["P7"]
        other = z["mixdgr_mid_w3"]
        eq = z["eqdgr_mid_w3"]
        free = z["mixgr_mid_w3"]
        back = z["mix_mid_w3"]
        ref15 = z["free15"] if "free15" in z else None
    pts = {"mix":r,"P9":(2.*mid+other)/3.,
           "no_static":(2.*free+other)/3., "no_distance":(2.*mid+free)/3.,
           "legacy_only":(2.*eq+other)/3.,"tilted_base":(2.*mid+back)/3.}
    cap = np.maximum(r,np.minimum(t,guarded_cap(r)))
    pts["P9_protected"] = both_preserved(r,pts["P9"].clip(r,cap),t)
    for key in ("blend_no_weight","likelihood_pool"):
        pts[key] = np.full_like(r,np.nan)
    for i in range(0,len(y),8192):
        s = slice(i,i+8192)
        for j in range(3):
            a = from_prob(m[s,j],v[s,j],d[s,j],t)
            if not np.allclose(a,pts["P9"][s,j],rtol=0.,atol=2.e-8):
                raise ArithmeticError("Action differs from the single-deadline implementation")
            comb = (2.*v[s,j].astype(float)+d[s,j].astype(float))/3.
            pts["likelihood_pool"][s,j] = .5*(r[s,j]+weighted(UniformBins(comb),t,3.))
            pts["blend_no_weight"][s,j] = act(r[s,j],UniformBins(v[s,j]).quantile(.5),
                                               UniformBins(d[s,j]).quantile(.5))
    np.savez(folder/"blend.npz",**pts)
    rows = []
    for name,x in pts.items():
        rows.extend(compare(y,ev,seq,t,cat,name,x,r,"mix"))
    for name,ref in (("P7",mid),("free15",ref15),("no_static",pts["no_static"])):
        if ref is not None:
            rows.extend(compare(y,ev,seq,t,cat,"P9",pts["P9"],ref,name))
    stats = pd.DataFrame(rows)
    stats.to_csv(dest/f"blend_{cat}.csv",index=False,float_format="%.12g")
    sta,family,kind,dist = family_info(root/src,src)
    interest = ("P9","no_static","P9_protected","likelihood_pool")
    est,stress = infer(cat,y,t,fold,ev,seq,sta,pts,interest)
    est.to_csv(dest/f"paired_{cat}_blend.csv",index=False,float_format="%.12g")
    stress.to_csv(dest/f"weighting_{cat}_blend.csv",index=False,float_format="%.12g")
    sub = stratified(cat,t,y,fold,ev,seq,sta,family,kind,dist,pts)
    sub.to_csv(dest/f"subgroups_{cat}_blend.csv",index=False,float_format="%.12g")
    print(cat,stats.query("method=='P9'")[["reference","seconds","d_MAE","d_tail","worst_d_CVaR"]].round(6))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--development-screen",action="store_true")
    a = p.parse_args()
    if a.development_screen:
        if set(a.catalogues)!={"geofon","geofon_local","chile"}:
            raise ValueError("Only screened these development data")
        df = pd.concat([screen(cat,a.root,cat=="chile") for cat in a.catalogues])
        df.to_csv(a.dest/"blend_screen.csv",index=False,float_format="%.12g")
    else:
        for cat in a.catalogues:
            run(cat,a.root,a.dest)
