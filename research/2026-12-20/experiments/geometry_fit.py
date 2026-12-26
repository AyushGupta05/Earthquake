"""P27–28. Fit strict waveform geometry and path regressions without test sequences."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.directional import POWER,COUPLED,NAMES,load
from experiments.landmark import block_split
from experiments.metrics import metadata
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.replay_identity import file_id
from experiments.strict_probe import aligned
from experiments.training_panel import stratify


TAGS = (*THRESHOLDS,"ceed")
VARIANTS = ("full","marginal","scalar")
TARGETS = ("full_d","full_b","marginal_d","marginal_b","scalar_d","scalar_b","direct")
HEAD = 2+len(POWER)


def stable(u):
    # A cumulative single Fourier bin has rank at most two. Roundoff in its
    # null direction can otherwise be split by a tree as if it were signal.
    out = np.array(u,dtype=float,copy=True)
    out[:,HEAD:] = np.round(out[:,HEAD:],6)
    return out


def shapes(u,z,station,variant):
    if (len(z)!=len(station) or z.ndim!=2 or station.ndim!=2 or u.shape!=(len(z),len(NAMES))
            or not np.isfinite(u).all() or not np.isfinite(station).all()
            or not np.isfinite(z).all()):
        raise ValueError("Invalid station or waveform features")
    if variant=="scalar":
        return np.column_stack((station,z[:,1:],u[:,2:HEAD])),z[:,0].astype(float)
    if variant not in VARIANTS:
        raise ValueError("Unknown shape model")
    amp = np.where(u[:,0]==3,u[:,1],z[:,0]).astype(float)
    end = len(NAMES)-(len(COUPLED) if variant=="marginal" else 0)
    return np.column_stack((station,u[:,0],stable(u)[:,HEAD:end])),amp


def regress(x,y):
    return HistGradientBoostingRegressor(loss="squared_error",learning_rate=.08,
        max_iter=100,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=2.,
        early_stopping=False,random_state=1823).fit(x,y)


def fit(u,z,station,y,logd):
    if not (y.shape==logd.shape==(len(u),) and np.isfinite(y).all() and np.isfinite(logd).all()):
        raise ValueError("Missing calibration labels")
    models = {}
    for variant in VARIANTS:
        x,a = shapes(u,z,station,variant)
        models[variant+"_d"] = regress(x,logd)
        models[variant+"_b"] = regress(x,y-a-logd)
        if variant=="full":
            models["direct"] = regress(x,y-a)
    return models


def apply(models,u,z,station):
    result = {}
    for variant in VARIANTS:
        x,_ = shapes(u,z,station,variant)
        for key in ("_d","_b"):
            target = variant+key
            result[target] = models[target].predict(x)
        if variant=="full":
            result["direct"] = models["direct"].predict(x)
    return np.column_stack([result[key] for key in TARGETS])


def auxiliary(u,z,vals):
    if (u.shape!=(len(z),len(NAMES)) or vals.shape!=(len(z),len(TARGETS))
            or not np.isfinite(vals).all()):
        raise ValueError("Unaligned auxiliary predictions")
    a = np.where(u[:,0]==3,u[:,1],z[:,0]).astype(float)
    data = dict(zip(TARGETS,vals.T))
    out = {"direct":(a+data["direct"])[:,None]}
    for k in VARIANTS:
        amp = z[:,0].astype(float) if k=="scalar" else a
        d = data[k+"_d"]
        out[k] = np.column_stack((d,amp+d,amp+d+data[k+"_b"]))
    return out


def sample(ids,seq,excluded,seed,cap=98304):
    if cap<=0:
        raise ValueError("Sample size must be positive")
    omit = np.unique(seq[excluded])
    ids = ids[~np.isin(seq[ids],omit)]
    if not len(ids):
        raise ValueError("No eligible auxiliary training sequences")
    if len(ids)>cap:
        ids = np.sort(np.random.default_rng(seed).choice(ids,cap,replace=False))
    return ids


def locations(fold,k,y,t):
    train = np.flatnonzero(fold!=k)
    test = np.flatnonzero(fold==k)
    panel,w = stratify(train,y[train],t,24000,88243+k)
    return train,panel,w,test


def identity(folder,trigger):
    files = ["meta.npz","spectra.npy","direction.npy"]
    if trigger:
        files.append("direction_trigger.npy")
    root = Path(__file__).parent
    items = [file_id(folder/k) for k in files]
    items += [file_id(root/(p+".py")) for p in ("geometry_fit","directional","spectral",
               "strict_probe","training_panel","landmark","metrics")]
    return sha256(repr((items,sklearn.__version__,np.__version__)).encode()).hexdigest()


def calculate(k,j,tr,te,outer,seq,y,logd,station,clocks,spec,trigger,trigger_spec):
    inner = block_split(seq[tr])
    result = {a:np.full((n,len(TARGETS)),np.nan)
              for a,n in (("cal",len(tr)),("deploy",len(te)))}
    for c in range(4):
        test = te if c==3 else tr[inner==c]
        ids = sample(outer,seq,test,[39117,k,c])
        if np.intersect1d(seq[ids],seq[te]).size or np.intersect1d(seq[ids],seq[test]).size:
            raise ArithmeticError("Auxiliary training leakage")
        models = fit(clocks[ids,j],spec[ids,j],station[ids],y[ids],logd[ids])
        def infer(ix,data,x,h):
            return apply(models,data[ix,h],x[ix,h],station[ix])
        if c<3:
            result["cal"][inner==c] = infer(test,clocks,spec,j)
        else:
            if trigger is not None and not j:
                result["trigger"] = np.empty_like(result["deploy"])
            for start in range(0,len(te),32768):
                r = slice(start,start+32768)
                result["deploy"][r] = infer(te[r],clocks,spec,j)
                if "trigger" in result:
                    result["trigger"][r] = infer(te[r],trigger,trigger_spec,0)
    return result


def run(src,root,dest):
    folder = root/src
    y,fold,ev,seq = metadata(folder,src,full=src!="ceed")
    t = THRESHOLDS.get(src,5.)
    with np.load(folder/"meta.npz") as m:
        station = m["static"]
        if "sta_lat" in m:
            station = np.column_stack((station,m["sta_lat"],m["sta_lon"]))
        distances = m["hyp_km"].astype(float)
    if station.shape[0]!=len(y) or (distances<0.).any() or not np.isfinite(distances).all():
        raise ValueError("Check training metadata")
    logd = np.log10(np.maximum(.1,distances))
    cache = folder/"geometry"
    cache.mkdir(exist_ok=True)
    stamp = identity(folder,src=="chile")
    clocks = load(folder,len(y))
    spec = aligned(folder,False,"prefix",src,station,len(y))
    trigger,trigger_spec = None,None
    if src=="chile":
        trigger = load(folder,len(y),True)
        trigger_spec = aligned(folder,True,"trigger",src,station,len(y))
    rows = []
    start = time.monotonic()
    for k in range(5):
        outer,tr,w,te = locations(fold,k,y,t)
        for j,d in enumerate(DURATIONS):
            stem = f"f{k}_s{d}"
            old = cache/(stem+".npz")
            if not old.is_file():
                result = calculate(k,j,tr,te,outer,seq,y,logd,station,clocks,spec,trigger,trigger_spec)
                if not all(np.isfinite(q).all() for q in result.values()):
                    raise ArithmeticError("Nonfinite forecast")
                save(cache,stem,stamp=stamp,fold=k,seconds=d,tr=tr,w=w,te=te,**result)
            with np.load(old) as q:
                if str(q["stamp"])!=stamp or int(q["fold"])!=k or int(q["seconds"])!=d:
                    raise ValueError(f"Stale inputs or code for {old}")
                np.testing.assert_array_equal(q["tr"],tr)
                np.testing.assert_array_equal(q["te"],te)
                vals = q["deploy"]
            predictions = auxiliary(clocks[te,j],spec[te,j],vals)
            for name,outputs in predictions.items():
                errors = {"magnitude":outputs[:,-1]-y[te]}
                if name!="direct":
                    errors["log10_distance"] = outputs[:,0]-logd[te]
                for target,delta in errors.items():
                    if not np.isfinite(delta).all():
                        raise ArithmeticError("Missing auxiliary results")
                    high = y[te]>=t
                    rows.append(dict(catalogue=src,fold=k,seconds=d,variant=name,target=target,
                            n=len(te),high=high.sum(),absolute=abs(delta).sum(),
                            absolute_high=abs(delta[high]).sum(),square=np.square(delta).sum(),
                            square_high=np.square(delta[high]).sum()))
            print(src,"paths",k,d,round(time.monotonic()-start,2),flush=True)
    pd.DataFrame(rows).to_csv(dest/f"geometry_{src}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=TAGS)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest)
