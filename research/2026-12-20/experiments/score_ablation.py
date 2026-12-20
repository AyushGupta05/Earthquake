"""Score the pre-specified amplitude controls against the matched convolutional mixture."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ablation import KINDS
from experiments.guard_audit import cvar_band
from experiments.local_fit import PRIMARY
from experiments.metrics import metadata, summarize
from experiments.replay import DURATIONS
from experiments.response import FAMILIES
from experiments.score_decoder import actions


def collect(root, kind, fold, seeds):
    source = root/("geofon_response" if kind in FAMILIES else "geofon_ablation")
    q = np.zeros((len(fold),3,101),"f4")
    noise = np.zeros((len(fold),3))
    rows = []
    for f in range(5):
        te = np.flatnonzero(fold==f)
        for seed in seeds:
            with np.load(source/kind/f"f{f}_s{seed}.npz") as a:
                if not np.array_equal(te,a["idx"]) or int(a["n_train"])!=len(fold)-len(te):
                    raise ValueError("Wrong record split")
                q[te] += a["pmf"]
                if "background" in a:
                    noise[te] += a["background"]
                else:
                    noise[te] = np.nan
                hist = a["losses"][-1]
                rows.append(dict(kind=kind,fold=f,seed=seed,n_params=int(a["n_params"]),
                                 posterior_nll=hist[0],prior_nll=hist[1],amplitude_nll=hist[2],
                                 noise_loss=hist[3] if kind in ("auxiliary","supervised") else np.nan))
    return (q/len(seeds)).astype("f2"),noise/len(seeds),rows


def likelihood(prob,y,t):
    """Explicit floor on *scoring only*, as all reconstructed probabilities use float16."""
    q = prob.astype(float)
    if not np.isfinite(q).all() or (q<0).any() or (q.sum(-1)<=0).any():
        raise ValueError("Invalid densities")
    q /= q.sum(-1,keepdims=True)
    k = np.rint((y+.5)*10).astype(int).clip(0,100)
    p = q[np.arange(len(k)),k]
    nll = -np.log(p.clip(min=1.e-7))
    obs = y>=t
    curve = (q.cumsum(-1)-(np.arange(101)[None]>=k[:,None]))**2
    return dict(floored=int((p<1.e-7).sum()),NLL=nll.mean(),tail_NLL=nll[obs].mean(),
                RPS=.1*curve.sum(-1).mean(),Brier_T=np.mean((q[:,int(10*t+5):].sum(-1)-obs)**2))


def run(root,dest,kinds=KINDS,seeds=PRIMARY):
    y,fold,ev,seq = metadata(root/"geofon","geofon")
    n = np.load(root/"geofon"/"background_loga.npy")
    t = 7
    free = np.load(root/"geofon_local"/"mix_identity.npy")
    with np.load(root/"geofon_local"/"actions_m7.npz") as a:
        r = a["mix"].copy()
    predictions,table,runs = {"mix":r},[],[]
    for kind in ("mix",*FAMILIES,*kinds):
        if kind=="mix":
            q,bg = free,np.full_like(r,np.nan,dtype=float)
        else:
            q,bg,params = collect(root,kind,fold,seeds)
            runs.extend(params)
        raw,mid = actions(q,r,t)
        if kind=="mix" and not np.array_equal(raw,r):
            raise ValueError("Invalid free reference")
        predictions[kind] = raw
        predictions["mid_"+kind] = mid
        for j,d in enumerate(DURATIONS):
            info = dict(kind=kind,seconds=d,**likelihood(q[:,j],y,t))
            if np.isfinite(bg[:,j]).all():
                info.update(noise_mae=np.mean(np.abs(bg[:,j]-n)),noise_corr=np.corrcoef(bg[:,j],n)[0,1])
            table.append(info)
    rows = []
    for name,a in predictions.items():
        for j,d in enumerate(DURATIONS):
            for ref in ("mix","mid_static" if name.startswith("mid_") else "static"):
                row = dict(method=name,reference=ref,seconds=d,**summarize(y,ev,seq,t,a[:,j],predictions[ref][:,j]))
                row.update(cvar_band(abs(a[:,j]-y),abs(predictions[ref][:,j]-y)))
                rows.append(row)
    tag = "_one" if len(seeds)==1 else ""
    frame = pd.DataFrame(rows)
    for stem,result in (("ablation",frame),("ablation_density",pd.DataFrame(table)),
                        ("ablation_runs",pd.DataFrame(runs))):
        result.to_csv(dest/(stem+"_geofon"+tag+".csv"),index=False,float_format="%.12g")
    np.savez(root/"geofon_ablation"/("actions"+tag+".npz"),**predictions)
    print(frame[(frame.reference=="mix") & frame.method.str.startswith("mid_")]
          [["method","seconds","d_MAE","d_tail","worst_d_CVaR"]].round(6).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--one",action="store_true")
    args = p.parse_args()
    run(args.root,args.dest,KINDS,PRIMARY[:1] if args.one else PRIMARY)
