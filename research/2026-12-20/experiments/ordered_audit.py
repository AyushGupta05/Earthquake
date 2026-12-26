"""Protocol 07. Fit P2/P6 on the static likelihood and test fixed midpoint competitors."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.conditional import Conditional
from experiments.confirm import RHO,SPEND
from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.local_fit import PRIMARY, EXTRA
from experiments.metrics import metadata,summarize
from experiments.pricing import choose,price
from experiments.projection import UniformBins
from experiments.replay import median, DURATIONS
from experiments.residual import protect,weighted
from experiments.screen import read
from experiments.stress import both_preserved


def readout(r,f,t,ratio=3.):
    """Frozen P7 act. f is the static likelihood posterior available at this deadline."""
    return .5*(r+weighted(f,t,ratio))


def assemble(root,cat,y,fold,seeds,stub):
    folder = root/(cat+"_ordered")
    path = folder/(stub+"_static.npy")
    full = np.lib.format.open_memmap(path.with_suffix(".partial.npy"),"w+","f2",(len(y),3,101))
    rows = []
    for f in range(5):
        test = np.flatnonzero(fold==f)
        q,ix,w = None,None,None
        for seed in seeds:
            with np.load(folder/f"f{f}_s{seed}.npz") as a:
                if int(a["n_test"])!=len(test) or int(a["n_train"])!=len(y)-len(test):
                    raise ValueError("Wrong training or evaluation size")
                if q is None:
                    ix,w = a["idx"],a["weight"]
                    if not np.array_equal(ix[:len(test)],test) or (fold[ix[len(test):]]==f).any():
                        raise ValueError("Misaligned test rows")
                    q = np.zeros((len(ix),3,101),dtype="f4")
                if not np.array_equal(ix,a["idx"]) or not np.array_equal(w,a["weight"]):
                    raise ValueError("Seed mismatch")
                v = a["pmf"]
                if not np.isfinite(v).all() or (v<0).any() or (v.sum(2,dtype=float)<=0).any():
                    raise ValueError("Bad seed output")
                q += v
                row = a["losses"][-1]
                rows.append(dict(fold=f,seed=seed,n_train=len(y)-len(test),n_params=int(a["n_params"]),
                                 posterior_nll=row[0],prior_nll=row[1],amplitude_nll=row[2]))
        q = (q/len(seeds)).astype("f2")
        full[test] = q[:len(test)]
        np.savez(folder/f"{stub}_panel{f}.npz",p=q[len(test):],ix=ix[len(test):],weight=w)
    full.flush()
    path.with_suffix(".partial.npy").replace(path)
    return np.load(path,mmap_mode="r"),pd.DataFrame(rows)


def fit(ordered,folder,t,stub):
    rows,settings = [],{}
    for i in range(5):
        with np.load(ordered/f"{stub}_panel{i}.npz") as a, np.load(folder/"pricing"/f"panel{i}.npz") as b:
            if not np.array_equal(a["ix"],b["ix"]) or not np.array_equal(a["weight"],b["weight"]):
                raise ValueError("Wrong pricing panel alignment")
            p,r,w = a["p"],b["r"],a["weight"]
        for j,sec in enumerate(DURATIONS):
            m = Conditional(UniformBins(p[:,j]),r[:,j],t,RHO)
            k,_,cost = price(m.base,w,SPEND)
            sol = m.fit(w,SPEND)
            if not sol.converged:
                sol = m.fit(w,SPEND,limit=25,price_steps=33)
            rows.append(dict(fold=i,seconds=sec,p2_price=k,p2_cost=cost,**asdict(sol)))
            settings[i,j] = k,sol
        print(folder,"static price fold",i,flush=True)
    return settings,pd.DataFrame(rows)


def extra_free(folder,fold):
    """A separate three-seed free replica, using no seed present in the reference."""
    out = np.lib.format.open_memmap(folder/"replica.npy","w+","f2",(len(fold),3,101))
    for f in range(5):
        te = np.flatnonzero(fold==f)
        z = np.zeros((len(te),3,101),"f4")
        for s in EXTRA[:3]:
            with np.load(folder/"mix"/f"f{f}_s{s}.npz") as a:
                if not np.array_equal(a["idx"][:len(te)],te):
                    raise ValueError("Bad independent ensemble")
                z += a["pmf"][:len(te)]
        out[te] = (z/3.).astype("f2")
    out.flush()
    return out


def compare(folder,q,t,fold,settings,local,full_precision):
    refpath = f"actions_m{t}.npz" if local else "actions2.npz"
    with np.load(folder/refpath) as a:
        r = a["mix"]
        free15 = a["free15"] if "free15" in a.files else None
    strict = None
    if full_precision:
        with np.load(folder/"check_prefix_extended.npz") as v:
            strict = v["mix"]
    heads = read(folder)
    if free15 is not None:
        heads["replica"] = extra_free(folder,fold)
    if not np.array_equal(median(heads["mix"]),r):
        raise ValueError("Reference PMF changed")
    out = {"mix":r}
    if free15 is not None:
        out["free15"] = free15
    if strict is not None:
        out["strict_mix"] = strict
    for f in range(5):
        te = np.flatnonzero(fold==f)
        for i in range(0,len(te),8192):
            ids = te[i:i+8192]
            for j in range(3):
                z = r[ids,j]
                p = UniformBins(q[ids,j])
                a = readout(z,p,t)
                items = dict(P7=a, static_median=p.quantile(.5), static_w3=weighted(p,t,3.),
                             midpoint_w1=readout(z,p,t,1.), midpoint_w2=readout(z,p,t,2.))
                items["P7_projected"] = protect(z,a,t,True)
                items["P7_margin_both"] = both_preserved(z,items["P7_projected"],t)
                if strict is not None:
                    items["P7_strict"] = readout(strict[ids,j],p,t)
                for name,prob in heads.items():
                    member = UniformBins(prob[ids,j])
                    items[name+"_mid_w3"] = readout(z,member,t)
                if settings:
                    k,sol = settings[f,j]
                    model = Conditional(p,z,t,RHO)
                    items["P2_static"] = choose(model.base,k)
                    items["P6_static"] = model.act(sol.gain,sol.price)
                for name,b in items.items():
                    if name not in out:
                        out[name] = np.full_like(r,np.nan,dtype=float)
                    out[name][ids,j] = b
    return out


def score(cat,pts,t,data):
    y,fold,ev,seq = data
    rows = []
    for key in ("mix","free15","strict_mix"):
        if key not in pts:
            continue
        for name,v in pts.items():
            if (key=="strict_mix") != (name in ("strict_mix","P7_strict")):
                continue
            for j,sec in enumerate(DURATIONS):
                x,ref = v[:,j],pts[key][:,j]
                stats = summarize(y,ev,seq,t,x,ref)
                if (key=="mix" and name in ("P7_projected","P7_margin_both","P2_static","P6_static")
                        and (stats["alert_flips"] or stats["tail_harmed"])):
                    raise ValueError("Protected action invalid")
                shifted=(x>=t)&(ref<t)
                missed=(x<t)&(ref>=t)
                high = y>=t
                near = (y>=t-1)&(y<t)
                rows.append(dict(catalogue=cat,T=t,method=name,seconds=sec,reference=key,
                                 new_false_crossings=(shifted&~high).sum(),
                                 new_true_crossings=(shifted&high).sum(),
                                 lost_false_crossings=(missed&~high).sum(),lost_true_crossings=(missed&high).sum(),
                                 d_MAE_near=(np.abs(x-y)-np.abs(ref-y))[near].mean(),**stats,
                                 **cvar_band(np.abs(x-y),np.abs(ref-y))))
    return pd.DataFrame(rows)


def run(cat,root,dest,seeds,quick):
    src = cat.split("_")[0]
    data = metadata(root/src,src,full=src!="ceed")
    y,fold,ev,seq = data
    local = cat.endswith("_local")
    t = CUTOFF[cat]
    stub = "one" if len(seeds)==1 else "full"
    tag = cat+("_one" if quick else "")
    ordered = root/(src+"_ordered")
    folder = root/cat
    q,runs = assemble(root,src,y,fold,seeds,stub)
    runs.to_csv(dest/f"ordered_runs_{tag}.csv",index=False)
    settings = {}
    if not quick:
        settings,params = fit(ordered,folder,t,stub)
        params.to_csv(dest/f"ordered_fit_{tag}.csv",index=False,float_format="%.16g")
    strict = not local and (folder/"check_prefix_extended.npz").exists()
    out = compare(folder,q,t,fold,settings,local,strict)
    frame = score(cat,out,t,data)
    frame.to_csv(dest/f"ordered_{tag}.csv",index=False,float_format="%.12g")
    np.savez(folder/f"ordered_{stub}.npz",**out)
    print(cat,frame.query("method in ['P7','P7_strict','P2_static','P6_static']")[
        ["reference","method","seconds","d_MAE","d_tail","worst_d_CVaR","tail_harmed"]].round(6).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",choices=CUTOFF,nargs="+")
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--one",action="store_true")
    a=ap.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest,PRIMARY[:1] if a.one else PRIMARY,a.one)
