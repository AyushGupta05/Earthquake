"""Independent waveform deadline, early trigger and alternative-label checks for P7–P10."""
from pathlib import Path
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from experiments.blend import act
from experiments.guard_audit import cvar_band
from experiments.local_fit import PRIMARY
from experiments.metrics import metadata,summarize
from experiments.ordered_decision import load_ordered,load_ranked
from experiments.prefix_check import provider
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS,DURATIONS,inputs,pmf,load_models
from experiments.residual import weighted
from experiments.response import ResponseModel
from experiments.stress import both_preserved,alternative_chile_labels


@torch.inference_mode()
def supplemental(args,cat,trigger=False):
    """Reuse any saved distance-tilted outputs, and refit no parameters."""
    from common import amplitude_features
    folder = args.root/cat
    stage = "trigger" if trigger else "prefix"
    path = folder/f"distance_w3_{stage}.npy"
    arm = folder/"trigger_static.npy"
    need_dist,need_arm = not path.exists(),trigger and not arm.exists()
    if not (need_dist or need_arm):
        return
    _,_,station,fold,factors = inputs(folder)
    load = provider(folder,cat,args.study,trigger)
    secs = [1] if trigger else DURATIONS
    distance = np.full((len(fold),len(secs)),np.nan)
    static = np.full((len(fold),101),np.nan,"f2") if need_arm else None
    edges = torch.arange(-5,97,dtype=torch.float32,device=args.device)/10-.05
    t = THRESHOLDS[cat]
    for f in range(5):
        te = np.flatnonzero(fold==f)
        tr = station[fold!=f]
        sta = ((station-tr.mean(0))/tr.std(0).clamp_min(.001)).clamp(-10.,10.)
        if need_dist:
            dist = load_models(args.study,args.weights/cat,"mixdgr",station.shape[1],f,args.device)
        if need_arm:
            nets = []
            for seed in PRIMARY:
                source = args.root/(cat+"_ordered")/f"f{f}_s{seed}.pt"
                net = ResponseModel(station.shape[1],.5,torch.zeros(101),"static")
                net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True),strict=True)
                nets.append(net.to(args.device).eval())
        for i in range(0,len(te),args.batch):
            ix = te[i:i+args.batch]
            st = sta[ix].to(args.device)
            for j,d in enumerate(secs):
                x = torch.from_numpy(load(ix,d)).float()
                if x.shape!=(len(ix),3,d*100):
                    raise ValueError("Crop length")
                x = (x-x.mean(-1,keepdim=True))*factors[ix,:,None]
                dur = torch.full((len(ix),),j,device=args.device,dtype=torch.long)
                if need_dist:
                    z = amplitude_features(x.to(args.device))
                    q = pmf(dist,*z,st,dur,edges).cpu().numpy().astype("f2")
                    distance[ix,j] = weighted(UniformBins(q),t,3.)
                if need_arm:
                    z = [v.to(args.device) for v in amplitude_features(x)]
                    pm = np.zeros((len(ix),101),"f4")
                    for net in nets:
                        cdf = net(*z,st,dur).cdf(edges)
                        pm += (cdf[:,1:]-cdf[:,:-1]).clamp_min(0).cpu().numpy().astype("f2")
                    static[ix] = (pm/len(nets)).astype("f2")
        print(cat,stage,f,"additional pass",flush=True)
    for needed,values,target in [(need_arm,static,arm),(need_dist,distance,path)]:
        if needed:
            if not np.isfinite(values).all():
                raise ValueError("Non-finite forecast")
            temp = target.with_suffix(".temp.npy")
            np.save(temp,values)
            temp.replace(target)


def points(args,cat,fold,stage):
    folder = args.root/cat
    t = THRESHOLDS[cat]
    if stage=="archive":
        with np.load(folder/"ordered_full.npz") as a:
            r,p7 = a["mix"],a["P7"]
        with np.load(folder/"moment_static.npz") as a:
            p8 = a["joint"]
        with np.load(folder/"blend.npz") as a:
            p9 = a["P9"]
        with np.load(folder/"rank_static.npz") as a:
            p10 = a["P10"]
    else:
        with np.load(folder/f"check_{stage}_extended.npz") as a:
            r = a["mix"]
        posterior = (np.load(folder/"trigger_static.npy",mmap_mode="r")[:,None,:] if stage=="trigger"
                     else np.load(args.root/(cat+"_ordered")/"full_static.npy",mmap_mode="r"))
        distance = np.load(folder/f"distance_w3_{stage}.npy",mmap_mode="r")
        if posterior.shape[:2]!=r.shape or distance.shape!=r.shape or len(fold)!=len(r):
            raise ValueError("Deadline inputs are misaligned")
        p7,p8,p9,p10 = (np.full_like(r,np.nan,dtype=float) for _ in range(4))
        for f in range(5):
            test = np.flatnonzero(fold==f)
            for j in range(r.shape[1]):
                policy = load_ordered(args.dest,cat,f,DURATIONS[j])
                ranked = load_ranked(args.dest,cat,f,DURATIONS[j])
                for i in range(0,len(test),8192):
                    ix = test[i:i+8192]
                    row = policy.points(r[ix,j],posterior[ix,j])
                    p7[ix,j],p8[ix,j] = row["P7"],row["P8"]
                    static = UniformBins(posterior[ix,j])
                    p10[ix,j] = ranked.corrected(r[ix,j],static)
                    tilt = weighted(static,t,3.)
                    p9[ix,j] = act(r[ix,j],tilt,distance[ix,j])
        if stage=="prefix":
            with np.load(folder/"ordered_full.npz") as a:
                np.testing.assert_allclose(p7,a["P7_strict"],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(p8,np.load(folder/"strict_P8.npy"),atol=1.e-9,rtol=0.)
    return dict(mix=r,P7=p7,P8=p8,P8_margin_both=both_preserved(r,p8,t),P9=p9,
                P10=p10,P10_margin=both_preserved(r,p10,t))


def evaluate(args,cat):
    src = args.root/cat
    y,fold,ev,seq = metadata(src,cat)
    t = THRESHOLDS[cat]
    targets = {"catalogue":y}
    if cat=="chile" and args.chile_source:
        labels = alternative_chile_labels(args.chile_source,src)
        for key in ("M_EXT","MW_SIPPL"):
            targets[key] = labels[key].to_numpy()[ev]
    rows = []
    stages = ("archive","prefix","trigger") if cat=="chile" else ("archive","prefix")
    for stage in stages:
        out = points(args,cat,fold,stage)
        if stage!="archive":
            np.savez(src/f"ordered_{stage}.npz",**out)
        for label,target in targets.items():
            for cut in ([5,6] if label!="catalogue" else [t]):
                keep = np.isfinite(target)
                for name,x in out.items():
                    for j in range(x.shape[1]):
                        a,b,truth = x[keep,j],out["mix"][keep,j],target[keep]
                        high = truth>=cut
                        if np.unique(seq[keep][high]).size<2:
                            raise ValueError("Not enough independent high-label units")
                        row = summarize(truth,ev[keep],seq[keep],cut,a,b)
                        if (name.startswith(("P8","P10")) and label=="catalogue" and
                             (row["tail_harmed"] or row["alert_flips"] or ((a>=t)!=(b>=t)).any())):
                            raise AssertionError("A preserved threshold changed")
                        rows.append(dict(catalogue=cat,stage=stage,seconds=DURATIONS[j],method=name,
                                         label=label,threshold=cut,**row,**cvar_band(abs(a-truth),abs(b-truth))))
    df = pd.DataFrame(rows)
    df.to_csv(args.dest/f"deadlines_{cat}.csv",index=False,float_format="%.12g")
    print(df.query("seconds==1 & label=='catalogue'")[["stage","method","d_MAE","d_tail"]].round(6))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("weights",type=Path)
    ap.add_argument("catalogues",nargs="+",choices=THRESHOLDS)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--chile-source",type=Path)
    ap.add_argument("--stage",choices=("prefill","supplement","audit","all"),default="all")
    ap.add_argument("--batch",type=int,default=1024)
    ap.add_argument("--device",default="cpu")
    a = ap.parse_args()
    sys.path.insert(0,str(a.study.resolve()))
    # The saved GEOFON heads have 26 distance bins, verified from their state shapes.
    os.environ["TAILWORK_MAXLOGR"] = "3.0"
    for cat in a.catalogues:
        if a.stage!="audit":
            supplemental(a,cat)
            if cat=="chile" and a.stage!="prefill":
                supplemental(a,cat,True)
        if a.stage in ("all","audit"):
            evaluate(a,cat)
