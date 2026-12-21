"""P74. Separate endpoint priority from the finite interior comparison."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cut_gates import empiric,pairs
from experiments.price_core import array
from experiments.ramp_audit import apply,earthquake,numeric,select
from experiments.ramp_gates import encode,fit
from experiments.uncross import check


MODES = ("P73","cut_first_endpoints","mid_first_endpoints","binary","upper_first",
         "common_middle","common_right","grid")
GUARANTEED = set(MODES)-{"grid","binary","mid_first_endpoints"}


def choose(mode,price,a,b,y,w,ramp,k,j):
    """The inputs are restricted to the currently inverted calibration rows."""
    if not len(a):
        return "word",int(mode=="upper_first")
    p,q = w[:,k],w[:,j]
    if mode in ("common_middle","common_right"):
        weight = q if mode=="common_right" else np.sqrt(p*q)
        return "cut",empiric(a,b,y,weight)
    if mode=="grid":
        levels = [-np.inf,*np.linspace(price.low,price.high,5),np.inf]
        cost = [(q*np.abs(np.clip(t,b,a)-y)).sum() for t in levels]
        return "cut",levels[int(np.argmin(cost))]
    # Use P73's arithmetic for both endpoint checks.
    d = int(j-k)
    delta = np.abs(b-y)-np.abs(a-y)
    code = encode(d,delta,p,ramp)
    if mode=="upper_first" and (delta*p*np.exp2(d*ramp)).sum()>=0.:
        return "word",1
    if code<2 or mode in ("P73","upper_first"):
        return "word",code
    if mode=="cut_first_endpoints":
        return "cut",empiric(a,b,y,q)
    if mode=="mid_first_endpoints":
        return "mean",0.
    return "word",1


def run(mode,prices,initial,test,y,mass):
    if mode not in MODES:
        raise ValueError("Unexpected comparison rule")
    z,t = array(initial).copy(),array(test).copy()
    mass,y = array(mass),array(y)
    if (z.ndim!=2 or t.ndim!=2 or z.shape[1]!=prices.count or t.shape[1]!=prices.count
            or mass.shape!=(len(z),) or y.shape!=mass.shape or mass.min()<0
            or not 0.<mass.sum()<np.inf):
        raise ValueError("Check calibration and forecast dimensions")
    ramp = prices.ramp(y)
    scale = mass if mode in ("common_middle","common_right","grid") else mass/mass.sum()
    w = prices(y)*scale[:,None]
    choices = []
    for i,j in pairs(prices.count,"gap"):
        a,b = z[:,i],z[:,j]
        ix = a>b
        kind,val = choose(mode,prices,a[ix],b[ix],y[ix],w[ix],ramp[ix],i,j)
        choices.append((kind,val))
        for table in (z,t):
            a,b = table[:,i],table[:,j]
            ix = a>b
            if not ix.any():
                continue
            if kind=="cut":
                a[ix] = b[ix] = np.clip(val,b[ix],a[ix])
            elif kind=="mean":
                a[ix] = b[ix] = (a[ix]+b[ix])*.5
            else:
                a[ix],b[ix] = prices.split(b[ix],a[ix],int(j-i),val)
    return check(0,z),check(0,t),choices


def audit(prices,key,cal,test,y,w,truth):
    banks,_ = cal
    held,_ = test
    weights = prices(y)*w[:,None]
    inputs = [("design",y,weights),("test",truth,prices(truth))]
    rows = []
    for bank,x in banks.items():
        actions = select(x,y,weights)
        raw = (apply(x,actions),apply(held[bank],actions))
        finite = fit(raw[0],y,prices,w)
        base = [finite.predict(q) for q in raw]
        for mode in MODES:
            a,b,steps = run(mode,prices,*raw,y,w)
            if mode=="P73":
                np.testing.assert_array_equal(a,base[0])
                np.testing.assert_array_equal(b,base[1])
            cuts = sum(kind=="cut" and np.isfinite(val) for kind,val in steps)
            for (law,target,cost),p,old,ref in zip(inputs,(a,b),raw,base):
                m = cost/cost.sum(axis=0)
                loss = np.sum(m*np.abs(p-target[:,None]),axis=0)
                delta = loss-np.sum(m*np.abs(old-target[:,None]),axis=0)
                if law=="design" and mode in GUARANTEED and delta.max()>1.e-9:
                    raise ArithmeticError("A protected price was harmed in calibration")
                rows.append(dict(**key,bank=bank,split=law,method=mode,n=len(p),cuts=cuts,
                     crossed=int((np.diff(old,axis=1)<-1.e-9).any(1).sum()),
                     changes=int((np.abs(ref-p)>1.e-9).any(1).sum()),
                     distance=float(np.abs(ref-p).max()),
                     worst=delta.max(),average=delta.mean(),protected=int((delta<=1.e-9).sum()),
                     all_prices=delta.max()<=1.e-9,
                     **{f"loss{i}":e for i,e in enumerate(loss)}))
    return rows


def save(parts,dest,reference):
    df = pd.DataFrame([row for part in parts for row in part])
    check_rows = pd.read_csv(reference)
    keys = ["dataset","fold","bank","split"]
    keys.extend(["seed","direction"] if "seed" in df else ["seconds","stage"])
    cols = [f"loss{i}" for i in range(9)]
    for new,old in (("P73","P73"),("common_right","cut")):
        a = df[df.method==new].set_index(keys).sort_index()
        b = check_rows[check_rows.method==old].set_index(keys).sort_index()
        if not a.index.is_unique or not a.index.equals(b.index):
            raise ValueError("Incorrect P73 reference rows")
        np.testing.assert_allclose(a[cols],b[cols],rtol=0.,atol=1.e-12)
    dest.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(dest,index=False,float_format="%.16g")
    print(df.query("split=='test'").groupby("method").agg(
               passes=("all_prices","sum"),avg=("average","mean"),max_avg=("worst","mean"),
               changes=("changes","sum")),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks",nargs="*")
    p.add_argument("--stage",choices=["prefix","pilot","full","numeric","archive"],required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/endpoint"))
    p.add_argument("--reference",type=Path,default=Path("results/ramp"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="numeric":
            if a.tasks:
                p.error("Compare all numeric datasets to the P73 reference")
            save(numeric(a.root,[],audit),a.dest/"numeric.csv",a.reference/"numeric.csv")
        else:
            if not a.tasks:
                p.error("A catalogue is required")
            for tag in a.tasks:
                path = Path(a.stage)/(tag+".csv")
                save(earthquake(a.root,tag,a.stage,audit),a.dest/path,a.reference/path)
