"""P73. Fit scalar models with offsets, repair the menu, audit each price separately."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cut_gates import weighted
from experiments.price_core import array
from experiments.projection import UniformBins
from experiments.ramp_gates import Prices,fit,isotonic
from experiments.uncross import check


def library(banks,low,prices,extra=()):
    """Fixed quantiles or reweighted medians. Pooled bank is always first."""
    quant,tilt,base = [],[],None
    for mass in banks:
        d = UniformBins(mass,lower=low)
        center = low+(np.arange(d.k)+.5)*d.width
        w = prices(center)
        for u in (.25,.50,.75,.90):
            quant.append(d.quantile(u))
        action = np.column_stack([UniformBins(d.p*v,low).quantile(.5) for v in w.T])
        tilt.append(action)
        if base is None:
            base = check(0,action)
    for col in extra:
        quant.append(col)
        tilt.append(np.broadcast_to(np.asarray(col)[:,None],base.shape))
    table = np.column_stack(quant)
    # n rows, d prices, k estimators for each price
    return dict(quantile=np.broadcast_to(table[:,None,:],(*base.shape,table.shape[1])),
                tilted=np.stack(tilt,axis=2)),base


def select(x,y,w):
    """Lower weighted-median offset, then independently best model at each price."""
    x,y,w = array(x),array(y),array(w)
    if (x.ndim!=3 or y.shape!=(len(x),) or w.shape!=x.shape[:2] or (w<0).any()
            or (w.sum(axis=0)<=0).any() or not np.isfinite(w.sum())):
        raise ValueError("Check forecast library, targets and weights")
    out = []
    for stack,v in zip(x.transpose(1,0,2),w.T):
        residual = y[:,None]-stack
        order = residual.argsort(axis=0,kind="stable")
        cum = np.cumsum(v[order],axis=0)
        j = (cum<.5*cum[[-1]]).sum(axis=0)
        offset = residual[order[j,np.arange(len(j))],np.arange(len(j))]
        risk = np.einsum("i,ij->j",v,np.abs(residual-offset))
        if not np.isfinite(risk).all():
            raise ArithmeticError("Nonfinite candidate risk")
        k = int(risk.argmin())
        out.append((k,offset[k]))
    return out


def apply(x,policy):
    if x.shape[1]!=len(policy):
        raise ValueError("Price count changed")
    return np.column_stack([x[:,j,k]+t for j,(k,t) in enumerate(policy)])


def audit(prices,key,cal,test,y,w,truth):
    a,tilt_c = cal
    b,tilt_t = test
    prices_c = prices(y)
    rows = []
    for mode in a:
        actions = select(a[mode],y,prices_c*w[:,None])
        initial = apply(a[mode],actions)
        frozen = apply(b[mode],actions)
        finite = fit(initial,y,prices,w)
        continuous = weighted(initial,y,prices_c,w)
        for split,raw,target,mass,tilt in (
                ("design",initial,y,w,tilt_c),("test",frozen,truth,np.ones(len(truth)),tilt_t)):
            z,stats = finite.predict(raw,stats=True)
            common = continuous.predict(raw)
            preds = dict(raw=raw,P73=z,cut=common,sorted=np.sort(raw,axis=1),
                         isotonic=isotonic(raw),tilt=tilt)
            weight = prices(target)*mass[:,None]
            total = weight.sum(axis=0)
            weight /= total
            losses = {k:(np.abs(p-target[:,None])*weight).sum(axis=0) for k,p in preds.items()}
            crossed = np.any(np.diff(raw,axis=1)<-1.e-9,axis=1)
            row = dict(**key,bank=mode,split=split,n=len(raw),crossed=int(crossed.sum()),
                       decisions=len(finite.words),interior=int((finite.words>=2).sum()),
                       bits=float(np.log2(finite.limits).sum()),**stats,
                       separate_cut=int((np.abs(z-common)>1.e-9).any(1).sum()),
                       max_cut=float(np.abs(z-common).max()))
            for name,p in preds.items():
                if name!="raw":
                    check(0,p)
                delta = losses[name]-losses["raw"]
                if split=="design" and name in ("P73","cut") and delta.max()>1.e-9:
                    raise ArithmeticError("Individual risk increased on design law")
                rows.append(dict(**row,method=name,worst=delta.max(),average=delta.mean(),
                       protected=int((delta<=1.e-9).sum()),all_prices=delta.max()<=1.e-9,
                       **{f"loss{i}":e for i,e in enumerate(losses[name])},
                       **{f"d{i}":e for i,e in enumerate(delta)},
                       **{f"mass{i}":e for i,e in enumerate(total)}))
    return rows


def numeric(root,names,audit_call=audit):
    from experiments.ird_fit import selected,signature
    from experiments.ird_split import REPEATS,indices,read,split

    root = root/"ird"
    tasks = [r.dataset for r in selected(root)]
    if set(names)-set(tasks):
        raise ValueError("Invalid numeric task")
    for name in names or tasks:
        frame = read(root,name)
        x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
        for seed in REPEATS:
            folds,_ = split(x,seed)
            for k in range(5):
                tr,va,te = indices(folds,k)
                with np.load(root/"forecasts"/name/f"r{seed}_f{k}.npz") as z:
                    if z["digest"].item()!=signature(x,y,tr,va,te,seed,k):
                        raise ValueError("Different numeric training inputs")
                    low,high = float(z["low"]),float(z["high"])
                    banks = [z[i] for i in ("pool","reference","homogeneous")]
                if low!=y[tr].min() or high!=y[tr].max() or low>=high:
                    raise ValueError("Invalid label range")
                scale = (high-low)/10.
                for direction,sign in (("high",1),("low",-1)):
                    yn = (sign*y-(low if sign==1 else -high))/scale
                    left,right = np.quantile(yn[tr],[.50,.95])
                    price = Prices(left,right) if right>left else Prices(0.,10.)
                    key = dict(dataset=name,direction=direction,seed=seed,fold=k,scale=scale)
                    c,t = [library([p[ix,::sign] for p in banks],-.05,price) for ix in (va,te)]
                    yield audit_call(price,key,c,t,yn[va],np.ones(len(va)),yn[te])
        print(name,"completed",flush=True)


def earthquake(root,tag,stage,audit_call=audit):
    from experiments.decision import CUTOFF
    from experiments.ledger import context
    from experiments.stopping_users import inputs
    from experiments.time_audit import assignments,bank_data

    t = CUTOFF[tag]
    ctx = context(tag,root)
    r,controls,_ = inputs(root,tag,t,stage)
    scale = "archive" if stage=="prefix" else stage
    roles,uid = assignments(root,tag,ctx,t,scale)
    price = Prices(t-2.,t)
    y = ctx["y"]
    seen = np.zeros(len(y),int)
    for role in roles:
        ix,te,k = role.panel,role.test,role.testfold
        if np.intersect1d(ctx["seq"][ix],ctx["seq"][te]).size or (ctx["fold"][te]!=k).any():
            raise ValueError("Overlapping calibration and test sequences")
        np.add.at(seen,te,1)
        (pc,_,rc,ec),(pt,rt,et) = bank_data(root,tag,role,scale,r,controls["eqdgr"],uid)
        for j,duration in enumerate((1,3,5)):
            key = dict(dataset=tag,stage=stage,seconds=duration,fold=k,scale=1.)
            c = library([pc[:,j]],-.55,price,(rc[:,j],ec[:,j]))
            data = library([pt[:,j]],-.55,price,(rt[:,j],et[:,j]))
            yield audit_call(price,key,c,data,y[ix],role.weights,y[te])
            del data,c
        print(tag,stage,k,"completed",flush=True)
    if np.any(seen!=1):
        raise ValueError("Incorrect coverage of evaluation rows")


def save(parts,dest):
    df = pd.DataFrame([r for part in parts for r in part])
    dest.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(dest,index=False,float_format="%.16g")
    print(df.query("split=='test'").groupby(["bank","method"]).agg(
          fits=("worst","size"),passes=("all_prices","sum"),average=("average","mean"),
          worst=("worst","max")),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks",nargs="*")
    p.add_argument("--stage",choices=["prefix","pilot","full","archive","numeric"],required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/ramp"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="numeric":
            suffix = "-partial" if a.tasks else ""
            save(numeric(a.root,a.tasks),a.dest/("numeric"+suffix+".csv"))
        else:
            if not a.tasks:
                p.error("A catalogue is required")
            for tag in a.tasks:
                save(earthquake(a.root,tag,a.stage),a.dest/a.stage/(tag+".csv"))
