"""Assess groupwise correction from directional absolute-loss evidence."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.decision import CUTOFF
from experiments.dominance import Dominance
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.moment import allocate,empirical,check_plan
from experiments.pricing import guarded_cap
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.screen import read


KNOTS = np.r_[0.,.015625,.03125,.0625,.125,.25,.375,.5,.625,.75,.875,1.]
SIGN = np.array([.20,.3,.35,.39,.42,.44,.46,.47,.48,.49,.50,.52,.55,.60,.70,.8])
TAIL = np.array([1.e-5,1.e-4,1.e-3,.01,.05,.2])
GROUPS = (len(SIGN)+1)*(len(TAIL)+1)
MODES = ("joint","nominal","observed","safe_mean","half","no_tail_split")


def proposal(center,r,t,split=True,alert=True):
    width = .5*(center.quantile(.9)-center.quantile(.1))
    top = np.maximum(0.,.95*(t-r))
    if alert:
        top = np.minimum(top,guarded_cap(r)-r)
    d = np.minimum(np.maximum(0.,width),top)
    # Exact right-sided step coding, with sparser bins in the extremes.
    first = np.searchsorted(SIGN,center.prob(r),side="right")
    second = np.searchsorted(TAIL,1-center.prob(t),side="right") if split else 0
    group = first+(len(SIGN)+1)*second
    check_plan(r,d,t)
    return d,group


@dataclass
class Evidence:
    mass: np.ndarray
    emp: np.ndarray
    nom: np.ndarray
    rare: np.ndarray
    rate: np.ndarray
    effective: np.ndarray

    def bounds(self,mode):
        if mode=="nominal":
            return self.nom,self.rare
        if mode=="observed":
            return self.emp,self.rate
        if mode not in MODES:
            raise ValueError("Unknown evidence source")
        # Limit a small group's influence, shrink toward the stressed law.
        w = self.effective/(self.effective+32.)
        b = self.nom+w[:,None]*np.minimum(0.,self.emp-self.nom)
        return b,self.rare

    def fit(self,mode):
        b,p = self.bounds(mode)
        spend = {"safe_mean":0.,"half":.5}.get(mode,.25)
        return allocate(KNOTS,b,p,self.mass,spend)


def evidence(y,r,t,center,w,split=True,alert=True):
    d,g = proposal(center,r,t,split,alert)
    m,emp,rate = empirical(KNOTS,y,r,d,g,w,GROUPS,t)
    risk = Dominance(center,r,t,RHO)
    def aggregate(v):
        return np.bincount(g,weights=v,minlength=GROUPS)
    mass = aggregate(w*d)
    denom = np.where(mass>0.,mass,1.)
    eff = mass**2/np.maximum(1.e-30,aggregate((w*d)**2))
    rare = aggregate(w*d*risk.mass)/denom
    nominal = []
    for s in KNOTS:
        # The stressed lower moment of min((Y-r)+, s*d) equals the survival integral.
        value = (s*d)-(risk.area(r+s*d)-risk.ur)
        nominal.append(aggregate(w*value)/denom)
    nom = np.clip(np.stack(nominal,axis=1),0.,KNOTS)
    return Evidence(m,emp,nom,rare.clip(0.,1.),rate.clip(0.,1.),eff)


def policy(folder,ordered,f,j,fold,y,t,static,modes):
    with np.load(folder/"pricing"/f"panel{f}.npz") as a:
        ix,w,r = a["ix"],a["weight"],a["r"][:,j].astype(float)
        p = None if static else a["p"][:,j]
    if (fold[ix]==f).any():
        raise ValueError("Calibration must be on training records")
    if static:
        with np.load(ordered/f"full_panel{f}.npz") as v:
            if not np.array_equal(ix,v["ix"]) or not np.array_equal(w,v["weight"]):
                raise ValueError("Panels misaligned")
            p = v["p"][:,j]
    c = UniformBins(p)
    ev = evidence(y[ix],r,t,c,w)
    fits,rows = {},[]
    for mode in modes:
        src = evidence(y[ix],r,t,c,w,False) if mode=="no_tail_split" else ev
        sol = src.fit(mode)
        fits[mode] = sol
        rows.append(dict(fold=f,seconds=DURATIONS[j],source="static" if static else "pool",method=mode,
                         mean_gain=sol.mean_gain,best_mean=sol.best_mean,tail_gain=sol.tail_gain,
                         price=sol.marginal_price,positive_groups=int((sol.step>0.).sum()),
                         seen_groups=int((src.mass>0.).sum()),step=sol.step.tolist()))
    return fits,rows


def predict(center,r,t,fits,alert=True):
    d,g = proposal(center,r,t,alert=alert)
    out = {}
    for mode,sol in fits.items():
        group = proposal(center,r,t,False,alert)[1] if mode=="no_tail_split" else g
        out[mode] = r+d*sol.step[group]
    return out


def run(cat,root,dest,static=False):
    source = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/source,source,full=source!="ceed")
    folder,ordered = root/cat,root/(source+"_ordered")
    t = CUTOFF[cat]
    heads = read(folder)
    r = median(heads["mix"]).astype(float)
    p = np.load(ordered/"full_static.npy",mmap_mode="r") if static else None
    tag = f"{cat}_static" if static else cat
    table,rows = [],[]
    pts = {k:np.full_like(r,np.nan) for k in MODES}
    for f in range(5):
        ids = np.flatnonzero(fold==f)
        for j in range(3):
            fits,settings = policy(folder,ordered,f,j,fold,y,t,static,MODES)
            table.extend(settings)
            for i in range(0,len(ids),8192):
                ix = ids[i:i+8192]
                c = UniformBins(p[ix,j] if static else np.mean([v[ix,j] for v in heads.values()],axis=0,dtype=float))
                for mode,value in predict(c,r[ix,j],t,fits).items():
                    pts[mode][ix,j] = value
        print(tag,"fold",f,flush=True)
    for name,values in pts.items():
        for j,sec in enumerate(DURATIONS):
            x,b = values[:,j],r[:,j]
            m = summarize(y,ev,seq,t,x,b)
            if m["tail_harmed"] or m["alert_flips"] or ((b>=t)!=(x>=t)).any():
                raise ArithmeticError("Protection failure")
            rows.append(dict(catalogue=cat,method=name,seconds=sec,reference="mix",**m,
                             **cvar_band(abs(x-y),abs(b-y))))
    path = dest/f"moment_fit_{tag}.json"
    path.write_text(json.dumps(table,allow_nan=False)+"\n")
    scores = pd.DataFrame(rows)
    scores.to_csv(dest/f"moment_{tag}.csv",index=False,float_format="%.12g")
    np.savez(folder/("moment_static.npz" if static else "moment.npz"),**pts)
    print(scores[["method","seconds","d_MAE","d_tail","worst_d_CVaR"]].round(6).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--static",action="store_true")
    a = p.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest,a.static)
