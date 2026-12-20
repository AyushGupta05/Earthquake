"""P34. Predict cross-instrument projection coefficients using one sensor."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.event_matches import CUT
from experiments.geometry_fit import locations,sample
from experiments.landmark import block_split
from experiments.metrics import metadata
from experiments.replay import DURATIONS
from experiments.strict_probe import aligned
from experiments.weak_motion import TRANSFORMS,METRICS,NAMES


SUPPORTED = ("instance","cwa","ceed")
NAMES_OUT = ("direct","rotated")
LIMIT = 49152


def motion(folder,n,trigger=False):
    key = "motion_trigger" if trigger else "motion"
    with np.load(folder/(key+".npz")) as data:
        a,flags = data["x"],data["acc"]
        secs = (1,) if trigger else DURATIONS
        if tuple(data["names"])!=NAMES or tuple(data["seconds"])!=tuple(secs):
            raise ValueError("Motion descriptors have changed")
    if (a.shape!=(n,len(secs),len(NAMES)) or flags.shape!=(n,) or flags.dtype!=bool
            or not np.isfinite(a).all() or not np.array_equal(a[:,:,-1],np.broadcast_to(
            flags[:,None],a.shape[:2]))):
        raise ValueError("Invalid motion measurements")
    return a,flags


def agreement(left,right,metrics,event,station,acc):
    n = len(event)
    for k in (left,right):
        if (not np.issubdtype(k.dtype,np.integer) or k.ndim!=1 or
                (k<0).any() or (k>=n).any()):
            raise ValueError("Invalid pair index")
    if (right.shape!=left.shape or metrics.shape!=(len(left),len(METRICS))
            or not np.array_equal(event[left],event[right])
            or not np.array_equal(station[left],station[right])
            or not acc[left].all() or acc[right].any()):
        raise ValueError("Only genuine co-located cross-unit pairs are allowed")
    valid = np.isfinite(metrics).all(1)
    records = np.r_[left[valid],right[valid]]
    S = metrics[valid].astype(float)
    b = S[:,[METRICS.index("signed"),METRICS.index("aligned")]]
    ratio = 10.**S[:,METRICS.index("signed_gap")]
    raw = np.vstack((b/ratio[:,None],b*ratio[:,None]))
    if not np.isfinite(raw).all():
        raise ArithmeticError("Invalid relative gains")
    count = np.bincount(records,minlength=n)
    target = np.full((n,len(NAMES_OUT)),np.nan)
    rows = count>0
    stats = []
    for j,kind in enumerate(NAMES_OUT):
        z = raw[:,j]
        total = np.bincount(records,weights=z.clip(0.,1.),minlength=n)
        target[rows,j] = total[rows]/count[rows]
        for flag in (False,True):
            take = acc[records]==flag
            stats.append(dict(target=kind,acceleration=flag,total_pairs=len(left),valid=take.sum(),
                below=int((z[take]<0.).sum()),above=int((z[take]>1.).sum())))
    return target,stats


def design(x,st,z):
    if (not len(x) or x.shape!=(len(z),len(NAMES)) or len(st)!=len(x)
            or st.ndim!=2 or z.ndim!=2):
        raise ValueError("Incomplete single-sensor input")
    out = np.column_stack((x,st,z))
    if not np.isfinite(out).all():
        raise ValueError("Missing single-sensor feature")
    return out


def fit(x,target):
    if target.shape!=(len(x),len(NAMES_OUT)) or not np.isfinite(target).all():
        raise ValueError("Incomplete agreement supervision")
    return [HistGradientBoostingRegressor(loss="squared_error",learning_rate=.08,
            max_iter=80,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=2.,
            early_stopping=False,random_state=1823).fit(x,y) for y in target.T]


def predict(models,x):
    return np.column_stack([f.predict(x) for f in models]).clip(0.,1.)


def baselines(ids,te,acc,station,response,prior=30.):
    if not np.isfinite(response[ids]).all() or not len(ids) or prior<=0.:
        raise ValueError("Missing training agreement")
    group = 2*station+acc
    counts = np.bincount(group[ids],minlength=int(group.max()+1))
    predictions = []
    for y in response.T:
        average = np.array([y[ids[acc[ids]==v]].mean() for v in (False,True)])
        if not np.isfinite(average).all():
            raise ValueError("Both sides of paired training are required")
        total = np.bincount(group[ids],weights=y[ids],minlength=len(counts))
        center = average[acc[te].astype(int)]
        other = (total[group[te]]+prior*center)/(counts[group[te]]+prior)
        predictions.append(np.column_stack((center,other)))
    return np.stack(predictions,axis=2)


def learn(k,panel,outer,te,seq,response,features):
    if np.intersect1d(seq[outer],seq[te]).size or not np.isin(panel,outer).all():
        raise ValueError("Overlapping training and test waves")
    inner = block_split(seq[panel])
    good = outer[np.isfinite(response[outer]).all(1)]
    train = np.full((len(panel),len(NAMES_OUT)),np.nan)
    held = np.full((len(te),len(NAMES_OUT)),np.nan)
    for part in range(4):
        ii = np.flatnonzero(inner==part) if part<3 else np.arange(len(te))
        test = panel[ii] if part<3 else te
        chosen = sample(good,seq,test,[22103,k,part],cap=LIMIT)
        if np.intersect1d(seq[chosen],seq[test]).size:
            raise ArithmeticError("Reliability trained on its own target sequence")
        model = fit(features(chosen),response[chosen])
        dest = train if part<3 else held
        for i in range(0,len(test),16384):
            b = slice(i,i+16384)
            dest[ii[b]] = predict(model,features(test[b]))
    if not np.isfinite(train).all() or not np.isfinite(held).all():
        raise ArithmeticError("Missing peer estimates")
    return train,held,good


def assess(key,te,estimate,base,target,acc,y,t):
    for flag in (False,True):
        valid = (acc[te]==flag)&np.isfinite(target[te]).all(1)
        for group,take in (("all",valid),("weak",valid&(target[te,0]<.5)),("high",valid&(y[te]>=t))):
            if not take.any():
                continue
            for j,kind in enumerate(NAMES_OUT):
                truth = target[te[take],j]
                for name,value in (("model",estimate[take,j]),("unit",base[take,0,j]),
                                   ("station",base[take,1,j])):
                    delta = value-truth
                    yield dict(**key,acceleration=flag,group=group,target=kind,model=name,n=len(truth),
                            observed=truth.sum(),estimated=value.sum(),absolute=abs(delta).sum(),
                            square=np.square(delta).sum())


def run(cat,root,dest):
    start = time.monotonic()
    folder = root/cat
    y,fold,event,seq = metadata(folder,cat,full=cat!="ceed")
    t = CUT[cat]
    n = len(y)
    with np.load(folder/"meta.npz") as data:
        station = data["station"].astype(int)
        st = data["static"]
        if "sta_lat" in data:
            st = np.column_stack((st,data["sta_lat"],data["sta_lon"]))
    z = aligned(folder,False,"prefix",cat,st,n)
    u,acc = motion(folder,n)
    with np.load(folder/"cosensor.npz") as pairs:
        if tuple(pairs["fields"])!=METRICS or tuple(pairs["names"])!=TRANSFORMS:
            raise ValueError("Different measurement settings")
        left,right = pairs["ix_a"],pairs["ix_v"]
        data = pairs["data"][:,:,0,TRANSFORMS.index("detrended")]
    results,stats = [],[]
    cache = folder/"peer"
    cache.mkdir(exist_ok=True)
    for j,d in enumerate(DURATIONS):
        target,clip = agreement(left,right,data[:,j],event,station,acc)
        stats.extend(dict(catalogue=cat,seconds=d,**r) for r in clip)
        def features(ids):
            return design(u[ids,j],st[ids],z[ids,j])
        for k in range(5):
            outer,cal,w,te = locations(fold,k,y,t)
            train,held,paired = learn(k,cal,outer,te,seq,target,features)
            baseline = baselines(paired,te,acc,station,target)
            key = dict(catalogue=cat,seconds=d,fold=k,eligible=len(paired))
            results.extend(assess(key,te,held,baseline,target,acc,y,t))
            save(cache,f"f{k}_s{d}",cal=cal,weights=w,test=te,train=train,held=held,
                 names=np.array(NAMES_OUT))
            print(cat,"peer",k,d,len(paired),round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(results).to_csv(dest/f"peer_{cat}.csv",index=False)
    pd.DataFrame(stats).to_csv(dest/f"peer_{cat}_clip.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=SUPPORTED)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest)
