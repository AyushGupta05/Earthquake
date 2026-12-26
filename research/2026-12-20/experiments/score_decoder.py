"""Held-out forecast and auxiliary diagnostics for the causal decoder."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decoder import KINDS
from experiments.guard_audit import cvar_band
from experiments.local_fit import PRIMARY
from experiments.metrics import metadata,summarize
from experiments.ordered_audit import readout
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,THRESHOLDS,median


def load(folder,kind,fold,seeds,obs):
    g = np.zeros((len(fold),2,2))
    pmf = np.zeros((len(fold),3,101),"f4")
    checks = []
    for f in range(5):
        te = np.flatnonzero(fold==f)
        for seed in seeds:
            with np.load(folder/kind/f"f{f}_s{seed}.npz") as a:
                if not np.array_equal(te,a["idx"]) or a["n_train"]!=len(fold)-len(te):
                    raise ValueError("Misaligned decoder output")
                if (a["diff"]>2.e-5).any():
                    raise ValueError("Future token deletion failed")
                pmf[te] += a["pmf"]
                g[te] += a["growth"]
                checks.append(dict(kind=kind,fold=f,seed=seed,parameters=int(a["n_params"]),
                                   max_prefix1=float(a["diff"][0]),max_prefix3=float(a["diff"][1]),
                                   training_nll=float(a["losses"][-1,0])))
    pmf = (pmf/len(seeds)).astype("f2")
    g /= len(seeds)
    growth = []
    if kind in ("growth","flat","flexible"):
        for j,d in enumerate(DURATIONS[:2]):
            target = obs[:,2]-obs[:,j]
            m,v = g[:,j,:].T
            sd = np.sqrt(np.maximum(1.e-12,v-m*m))
            growth.append(dict(kind=kind,seconds=d,rms=np.mean((target-m)**2)**.5,mae=np.abs(target-m).mean(),
                               mean_scale=sd.mean(),mean_bias=(m-target).mean(),
                               corr=np.corrcoef(m,target)[0,1]))
    return pmf,checks,growth


def actions(p,r,t):
    mid = np.empty_like(r,dtype=float)
    for i in range(0,len(r),8192):
        s = slice(i,i+8192)
        for j in range(3):
            mid[s,j] = readout(r[s,j],UniformBins(p[s,j]),t)
    return median(p).astype(float),mid


def run(cat,root,dest,folder,kinds,seeds):
    y,fold,ev,seq = metadata(root/cat,cat)
    t = THRESHOLDS[cat]
    tag = cat+("_one" if len(seeds)==1 else "")
    obs = np.load(folder/"observed.npy")
    if obs.shape!=(len(y),3):
        raise ValueError("Observed amplitude change not aligned")
    source = root/(cat+"_local") if cat=="geofon" else root/cat
    with np.load(source/("actions_m7.npz" if cat=="geofon" else "actions2.npz")) as a:
        out = {name:a[name] for name in ("mix","free15") if name in a.files}
    static = root/(cat+"_ordered")/"full_static.npy"
    if static.exists():
        out["conv_static"],out["conv_P7"] = actions(np.load(static,mmap_mode="r"),out["mix"],t)
    checks,aux = [],[]
    for kind in kinds:
        q,c,g = load(folder,kind,fold,seeds,obs)
        checks.extend(c)
        aux.extend(g)
        raw,mid = actions(q,out["mix"],t)
        out[f"decoder_{kind}"] = raw
        out[f"mid_{kind}"] = mid
        del q
    results = []
    for name,x in out.items():
        for baseline in ("mix","free15","conv_P7","decoder_mix",
                         "mid_ordered" if name.startswith("mid_") else "decoder_ordered"):
            if baseline not in out:
                continue
            ref = out[baseline]
            for j,d in enumerate(DURATIONS):
                results.append(dict(catalogue=cat,method=name,reference=baseline,seconds=d,n_seeds=len(seeds),
                                    **summarize(y,ev,seq,t,x[:,j],ref[:,j]),
                                    **cvar_band(abs(x[:,j]-y),abs(ref[:,j]-y))))
    summary = pd.DataFrame(results)
    summary.to_csv(dest/f"decoder_{tag}.csv",index=False,float_format="%.12g")
    pd.DataFrame(checks).to_csv(dest/f"decoder_runs_{tag}.csv",index=False)
    if aux:
        pd.DataFrame(aux).to_csv(dest/f"decoder_growth_{tag}.csv",index=False)
    np.savez(folder/f"actions_{tag}.npz",**out)
    print(summary.query("reference=='mix'")[["method","seconds","d_MAE","d_tail","worst_d_CVaR"]].round(6).to_string(index=False))
    print(pd.DataFrame(aux).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue",choices=THRESHOLDS)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--kinds",nargs="+",choices=KINDS,default=KINDS)
    p.add_argument("--one",action="store_true")
    args = p.parse_args()
    run(args.catalogue,args.root,args.dest,args.root/(args.catalogue+"_decoder"),
        args.kinds,PRIMARY[:1] if args.one else PRIMARY)
