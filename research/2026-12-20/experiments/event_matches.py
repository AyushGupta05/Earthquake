"""Screen for the same origin occurring across catalogues, and near-duplicates across folds."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from experiments.metrics import metadata,summarize
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.scorecard import predictions,P


CUT = {**THRESHOLDS,"ceed":5}
EARTH_KM = 6371.
TESTS = (("tight",1.,5.),("broad",5.,50.))


def features(events,seconds,km):
    lat,lon = np.deg2rad(events[["lat","lon"]].to_numpy(float)).T
    if (np.abs(lat)>np.pi/2).any() or km<=0 or seconds<=0:
        raise ValueError("Invalid coordinates or radius")
    unit = np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
    chord = 2.*np.sin(km/(2*EARTH_KM))
    return np.column_stack([events.t.to_numpy(float)/seconds,unit/chord])


def possible(a,b,seconds,km):
    """Include every match, including ties, without a nearest-neighbor shortcut."""
    x,y = features(a,seconds,km),features(b,seconds,km)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Unusable event time or location")
    matches = cKDTree(x).sparse_distance_matrix(cKDTree(y),1.000001,p=np.inf,output_type="coo_matrix")
    i,j = matches.row,matches.col
    near = (np.abs(a.t.to_numpy()[i]-b.t.to_numpy()[j])<=seconds)&(
        np.linalg.norm(x[i,1:]-y[j,1:],axis=1)<=1.+1.e-10)
    if a is b:
        near &= (i<j)&(a.fold.to_numpy()[i]!=b.fold.to_numpy()[j])
    return i[near],j[near]


def origins(cat,root):
    folder = root/cat
    frame = pd.read_csv(folder/"events.csv")
    y,fold,ev,seq = metadata(folder,cat,full=cat!="ceed")
    if (not np.array_equal(frame.fold.to_numpy()[ev],fold)
            or not np.array_equal(frame.cluster.to_numpy()[ev],seq)
            or not np.array_equal(np.bincount(ev),frame.records.to_numpy())
            or not np.allclose(frame.mag.to_numpy()[ev],y,atol=1.e-5,rtol=0)):
        raise ValueError("Event table not aligned to inputs")
    return frame


def pairs(root,dest,cats):
    config = sorted(set(cats))
    events = {c:origins(c,root) for c in config}
    rows = []
    masks = {c:{} for c in config}
    for kind,sec,km in TESTS:
        for ca,cb in combinations_with_replacement(config,2):
            a,b = events[ca],events[cb]
            i,j = possible(a,b,sec,km)
            for left,right,ix in ((ca,cb,i),(cb,ca,j)):
                frame = events[left]
                label = f"{kind}_{right}"
                indicator = masks[left].setdefault(label,np.zeros(len(frame),bool))
                indicator[ix] = True
                if ca==cb:
                    indicator[j] = True
                high = frame.mag.to_numpy()>=CUT[left]
                n = frame.records.to_numpy()
                rows.append(dict(catalogue=left,other=right,criterion=kind,seconds=sec,km=km,
                                pairs=len(i),events=int(indicator.sum()),records=int(n[indicator].sum()),
                                high_events=int((indicator&high).sum()),high_records=int(n[indicator&high].sum())))
                if ca==cb:
                    break
    for cat in config:
        np.savez(root/cat/"shared_origins.npz",catalogues=np.array(config),**masks[cat])
    result = pd.DataFrame(rows)
    result.to_csv(dest/"event_matches.csv",index=False)
    print(result.query("criterion=='broad' & events>0").to_string(index=False))


def exclusion(cat,root,expected):
    src = cat.split("_")[0]
    folder = root/src
    y,fold,ev,seq = metadata(folder,src,full=src!="ceed")
    drop = {}
    with np.load(folder/"shared_origins.npz") as v:
        if set(v["catalogues"])!=set(expected):
            raise ValueError("Refresh all pairwise origin masks first")
        for kind,_,_ in TESTS:
            drop[kind+"_other"] = np.logical_or.reduce([v[kind+"_"+k] for k in expected if k!=src])[ev]
            drop[kind+"_fold"] = v[kind+"_"+src][ev]
            dev = [v[kind+"_"+k] for k in ("geofon","chile") if k!=src and k in expected]
            if dev:
                drop[kind+"_development"] = np.logical_or.reduce(dev)[ev]
    with np.load(folder/"overlap.npz") as v:
        drop["waveform_cross"] = v["exclude"].any(1)
    if src=="ceed":
        frame = pd.read_csv(folder/"events.csv")
        with np.load(folder/"meta.npz") as v:
            dt = v["time"]*1.e-9-frame.t.to_numpy()[ev]
            drop["nonpositive_travel"] = dt<=0.
            drop["overlap_or_time"] = drop["waveform_cross"]|(dt<=0.)
            # These apparent-speed cutoffs are diagnostic, with no physical validity claim.
            drop["timing_stress"] = drop["overlap_or_time"]|(10*dt<v["hyp_km"])|(dt>v["hyp_km"])
    return drop


def removed(tag,root,dest):
    cat = tag.split("_")[0]
    y,fold,ev,seq = metadata(root/cat,cat,full=cat!="ceed")
    t = CUT[cat]
    drop = exclusion(tag,root,list(CUT))
    pts = predictions(tag,root,False)
    rows = []
    for name,mask in drop.items():
        keep = ~mask
        if len(np.unique(seq[(y>=t)&keep]))<2:
            raise ValueError("Too few independent sequences")
        for method in (*P,"F","eqdgr","P11_joint","P5_margin_both"):
            for j,d in enumerate(DURATIONS):
                a,b = pts[method][keep,j],pts["mix"][keep,j]
                result = summarize(y[keep],ev[keep],seq[keep],t,a,b,jack=True)
                rows.append(dict(catalogue=tag,method=method,seconds=d,drop=name,
                                 removed=mask.sum(),removed_high=(mask&(y>=t)).sum(),**result))
    df = pd.DataFrame(rows)
    df.to_csv(dest/f"independent_{tag}.csv",index=False,float_format="%.12g")
    print(tag,df.groupby("drop")[["removed","removed_high"]].first().to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("screen","sensitivity"))
    p.add_argument("--catalogues",nargs="+",choices=tuple(CUT)+("geofon_local","ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args = p.parse_args()
    if args.stage=="screen":
        pairs(args.root,args.dest,args.catalogues or list(CUT))
    else:
        for cat in args.catalogues or [*THRESHOLDS,"geofon_local","ceed_local"]:
            removed(cat,args.root,args.dest)
