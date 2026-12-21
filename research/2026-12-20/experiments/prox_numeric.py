"""P81. A fixed family of interval learners on the 28 disjoint-calibration forest tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from experiments.field_core import Problem
from experiments.ird_fit import selected,signature
from experiments.ird_split import REPEATS,indices,read,split
from experiments.metrics import worst
from experiments.projection import UniformBins
from experiments.proximal import train
from experiments.prox_risk import cuts,constant
from experiments.width_rule import estimate,move


BANKS = {"primary":("reference","tilt"),"ordinary":("reference","pool"),
         "tilted":("pool","tilt")}
RANGE = 1000./101.


def inputs(banks,sign,cut):
    def law(key):
        p = banks[key]
        if p.ndim!=2 or p.shape[1]!=101:
            raise ValueError("Need the original 101 bins")
        return UniformBins(p[:,::sign],0.,10./101.)
    f = law("pool")
    u = f.prob(cut)
    level = (u+3.*(1.-u))*.5
    q = np.where(level<=u,level,u+(level-u)/3.)
    return dict(reference=law("reference").quantile(.5),pool=f.quantile(.5),
                homogeneous=law("homogeneous").quantile(.5),
                tilt=f.quantile(q.clip(0.,1.)).clip(0.,10.))


def weighted_data(x,y,price,prior,beta):
    if beta==0.:
        return x,y,price
    return np.concatenate((x,x)),np.r_[y,prior],np.r_[price,beta*price]


def fit(a,b,y,group,cut,u,v):
    """a,b come from calibration. u,v are unlabeled input endpoints at test time."""
    w = np.ones_like(a)
    prior = .5*(a+b)
    q = .5*(u+v)
    narrow,price,beta,stats = estimate(a,b,y,w,group,cut,.5)
    broad = train(a,b,y,price,.5,beta)
    lower,upper = broad.extremes(u,v)
    out = dict(P79=broad.predict(u,v),P80=narrow.predict(u,v),least=lower,greatest=upper,
               raw=train(a,b,y,w,.5,0.).predict(u,v),midpoint=q,
               one_cut=cuts(a,b,y,price,prior,beta).predict(u,v),
               constant=move(u,v,constant(a,b,y,price,.5,beta)))
    sign = q.copy()
    for cal,test in ((a<b,u<v),(b<a,v<u)):
        if cal.any():
            frac = constant(a[cal],b[cal],y[cal],price[cal],.5,beta)
            sign[test] = move(u[test],v[test],frac)
    out["by_order"] = sign
    x,label,weights = weighted_data(prior,y,price,prior,beta)
    iso = IsotonicRegression(out_of_bounds="clip").fit(x,label,sample_weight=weights)
    out["isotonic"] = iso.predict(q).clip(np.minimum(u,v),np.maximum(u,v))
    data = weighted_data(np.column_stack((a,b)),y,price,prior,beta)
    model = Problem(*data,10.)
    l,h,_ = model.optimize(0.)
    out["grid"] = model.grid.apply(.5*(l+h),np.column_stack((u,v)))
    for k,p in out.items():
        if (not np.isfinite(p).all() or np.any(p<np.minimum(u,v)-1.e-9)
                or np.any(p>np.maximum(u,v)+1.e-9)):
            raise ArithmeticError("Non-internal rule "+k)
    return out,stats


def fold(root,name,x,y,seed,k,folds,group):
    tr,va,te = indices(folds,k)
    with np.load(root/"forecasts"/name/f"r{seed}_f{k}.npz") as z:
        if z["digest"].item()!=signature(x,y,tr,va,te,seed,k):
            raise ValueError("Forecasts from a different fold")
        l,h = float(z["low"]),float(z["high"])
        if l!=y[tr].min() or h!=y[tr].max() or l>=h:
            raise ValueError("Invalid training extrema")
        bank = {key:z[key] for key in ("reference","pool","homogeneous")}
    for sign,direction in ((1,"high"),(-1,"low")):
        labels = sign*y
        bottom = l if sign==1 else -h
        threshold = np.quantile(labels[tr],.95)
        normalized = (labels-bottom)/(h-l)
        t = (threshold-bottom)/(h-l)*RANGE+5./101.
        yn = normalized*RANGE+5./101.
        if not np.array_equal(yn>=t,labels>=threshold):
            raise ArithmeticError("Threshold inclusion changed")
        pred = inputs(bank,sign,t)
        raw = {key:z[te] for key,z in pred.items()}
        for kind,(first,last) in BANKS.items():
            a,b = pred[first],pred[last]
            result,stats = fit(a[va],b[va],yn[va],group[va],t,a[te],b[te])
            theta = .5*(a[te]+b[te])
            points = {**raw,**result}
            row = dict(bank=kind,direction=direction,seed=seed,fold=k,ix=te,y=yn[te],
                    high=yn[te]>=t,cut=t,prior=theta,eta=stats["eta"],beta=stats["beta"])
            yield kind,direction,pd.DataFrame({**row,**points}),list(points),stats


def summary(z,methods):
    y = z.y.to_numpy()
    high = z.high.to_numpy()
    cut = z.cut.to_numpy()
    price = 1.+z.eta.to_numpy()*high
    w = price/price.sum()
    beta = z.beta.to_numpy()
    prior = z.prior.to_numpy()
    ref = z.reference.to_numpy()
    rows = []
    for name in methods:
        q = z[name].to_numpy()
        error = abs(q-y)/RANGE
        rel = abs(q-prior)/RANGE
        rows.append(dict(method=name,n=len(z),tail=int(high.sum()),mae=error.mean(),
                     high=error[high].mean() if high.any() else np.nan,
                     priced=np.dot(w,error),augmented=np.dot(w,error+beta*rel),
                     worst5=worst(error,.05),worst1=worst(error,.01),
                     harmed=int((high&(abs(q-y)>abs(ref-y))).sum()),
                     added=int(((q>=cut)&(ref<cut)).sum()),
                     removed=int(((q<cut)&(ref>=cut)).sum())))
    return pd.DataFrame(rows)


def run(root,dest):
    rows,design = [],[]
    for task in selected(root):
        name = task.dataset
        table = read(root,name)
        x,y = table.iloc[:,1:].to_numpy("f4"),table.iloc[:,0].to_numpy(float)
        data = {}
        for seed in REPEATS:
            labels,group = split(x,seed)
            for k in range(5):
                for kind,direction,z,methods,stats in fold(root,name,x,y,seed,k,labels,group):
                    data.setdefault((kind,direction),[]).append(z)
                    design.append(dict(dataset=name,bank=kind,direction=direction,seed=seed,fold=k,
                         eta=stats["eta"],beta=stats["beta"],radius=stats["radius"],
                         high=stats["mass"],low_norm=stats["down_norm"],up_norm=stats["up_norm"]))
        for (kind,direction),parts in data.items():
            z = pd.concat(parts,ignore_index=True)
            repeats = []
            for seed in REPEATS:
                s = z[z.seed==seed]
                np.testing.assert_array_equal(np.sort(s.ix),np.arange(len(y)))
                repeats.append(summary(s,methods))
            values = summary(z,methods)
            for j,part in enumerate(repeats):
                np.testing.assert_array_equal(values.method,part.method)
                for key in ("mae","high"):
                    values[f"{key}_{j}"] = part[key]
            rows.append(values.assign(dataset=name,family=task.family,bank=kind,direction=direction))
        print(name,"complete",flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    frame = pd.concat(rows,ignore_index=True)
    settings = pd.DataFrame(design)
    for bank in BANKS:
        for df,suffix in ((frame,"scores"),(settings,"fits")):
            df[df.bank==bank].to_csv(dest/f"{bank}_{suffix}.csv",index=False,float_format="%.17g")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results/prox_numeric"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        run(a.root,a.dest)
