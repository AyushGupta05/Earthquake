"""Exploratory test of the bidirectional prices and privileged sign estimates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize
from experiments.pricing import price
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, median
from experiments.screen import read
from experiments.signs import features, fit_sign
from experiments.two_sided import Signed, constrained_price

# A small development screen. Keep all choices and data used for selection.
DEV = {
    "raw": ("raw", 1.12, .05, .25),
    "point": ("hard", 1., 0., .25),
    "weak": ("hard", 1., .05, .25),
    "strong": ("hard", 1.04, .05, .25),
    "sym": ("hard", 1., 1., .25),
    "more": ("hard", 1., .05, .6),
    "less": ("hard", 1., .05, .1),
    "guard": ("hard", 1., .01, .25),
    "teacher": ("teacher", 1., .05, .25),
    "soft": ("teacher", 1.04, .05, .25)
}

CONSTRAINED = {k:DEV[k] for k in ("strong","weak","guard","teacher","soft","sym","less")}


def fit_offset(x, q, targets, w):
    """A soft response is equivalent to two hard observations with split weights."""
    n = len(w)
    if not np.all((targets>=0) & (targets<=1)):
        raise ValueError("Invalid soft targets")
    weight = np.r_[w*targets,w*(1-targets)]
    keep = weight > 0
    return fit_sign(np.tile(x, (2,1))[keep], np.tile(q, 2)[keep],
                    (np.arange(2*n)<n)[keep], weight[keep])


def estimate(f, ref, t, y, weights, after):
    x, q = features(f, ref, t)
    observed = y<=ref
    hard = fit_sign(x, q, observed, weights)
    # Use the training record's final posterior for partial supervision only.
    # For the last horizon, the response is the ordinary observed sign.
    teacher = hard if after is None else fit_offset(x, q, .5*(observed+after.prob(ref).clip(0,1)), weights)
    return dict(hard=hard, teacher=teacher)


def responses(f, r, t, fits):
    x, q = features(f, r, t)
    return dict(raw=q, **{k:m.prob(x,q) for k,m in fits.items()})


def run(cat, root, dest, config, label):
    src = cat.split("_")[0]
    folder = root/cat
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    t = CUTOFF[cat]
    p = read(folder)
    r = median(p["mix"]).astype(float)
    out = {s:np.full(r.shape,np.nan) for s in config}
    fit_rows, results = [], []
    for i in range(5):
        with np.load(folder/"pricing"/f"panel{i}.npz") as a:
            ix, weights, tr, joint = [a[k] for k in ["ix","weight","r","p"]]
        if np.any(fold[ix]==i):
            raise ValueError("Training panel contains outer fold")
        test = np.flatnonzero(fold==i)
        normalized = weights/weights.sum()
        after = UniformBins(joint[:,2])
        for j,sec in enumerate(DURATIONS):
            f = UniformBins(joint[:,j])
            z = tr[:,j]
            fits = estimate(f,z,t,y[ix],weights,None if j==2 else after)
            signals = responses(f,z,t,fits)
            ks = {}
            for name,(source,srho,eps,b) in config.items():
                m = Signed(f,z,t,signals[source],RHO,srho,eps)
                fit = constrained_price(m, weights, b) if label == "signed_match" else price(m,weights,b)
                fallback = fit is None
                if fallback:
                    m = Signed(f, z, t, signals[source], RHO, srho, 0.)
                    fit = price(m,weights,b)
                k, minimum, cost = fit
                a = m.action(k)
                c,g,h = [np.sum(normalized*v) for v in m.signed_costs(a)]
                if c > min(0, (1.-b)*minimum)+1.e-9:
                    raise ValueError("Failed model cost constraint")
                fit_rows.append(dict(fold=i,seconds=sec,method=name,k=k,minimum=minimum,cost=c,
                                     high_gain=-g,high_harm=h,budget_slack=-eps*g-h,
                                     fallback=fallback))
                ks[name] = (k, fallback)
            for start in range(0,len(test),8192):
                rows = test[start:start+8192]
                center = UniformBins(np.mean([a[rows,j] for a in p.values()],axis=0,dtype=float))
                ref = r[rows,j]
                signals = responses(center,ref,t,fits)
                for name,(source,srho,eps,b) in config.items():
                    k, fallback = ks[name]
                    m = Signed(center,ref,t,signals[source],RHO,srho,0. if fallback else eps)
                    out[name][rows,j] = m.action(k)
        print(cat,"done fold",i,flush=True)
    for name,x in out.items():
        for j,sec in enumerate(DURATIONS):
            a, ref = x[:,j],r[:,j]
            summary = summarize(y,ev,seq,t,a,ref)
            if summary["alert_flips"] or (not config[name][2] and summary["tail_harmed"]):
                raise ArithmeticError("Broken guard")
            d = (abs(a-y)-abs(ref-y))[y>=t]
            results.append(dict(catalogue=cat,method=name,seconds=sec,
                                lower_rate=(a<ref).mean(),large_gain=-np.minimum(0,d).mean(),
                                large_harm=np.maximum(0,d).mean(),**summary,
                                **cvar_band(abs(a-y),abs(ref-y))))
    df = pd.DataFrame(results)
    df.to_csv(dest/f"{label}_{cat}.csv",index=False,float_format="%.12g")
    pd.DataFrame(fit_rows).to_csv(dest/f"{label}_prices_{cat}.csv",index=False,float_format="%.12g")
    np.savez(folder/f"{label}.npz",**out)
    print(df[["method","seconds","d_MAE","d_tail","tail_harmed","worst_d_CVaR"]].round(6).to_string(index=False))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--constrained",action="store_true")
    args = ap.parse_args()
    for cat in args.catalogues:
        if args.constrained:
            run(cat,args.root,args.dest,CONSTRAINED,"signed_match")
        else:
            run(cat,args.root,args.dest,DEV,"signed_dev")
