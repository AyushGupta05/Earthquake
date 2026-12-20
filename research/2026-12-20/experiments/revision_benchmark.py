"""P46. Test transfer of a decision under both moving labels and moving membership."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_lists import learn_experts
from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate,summarize
from experiments.ird_split import REPEATS,indices,read,split
from experiments.profile_stops import optimize
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.revision_core import Revision
from experiments.revision_policy import Envelope
from experiments.robust_gain import action
from experiments.signs import features
from experiments.strong_controls import tree
from experiments.surplus_rule import floor
from experiments.transfer import LOW
from experiments.uncross_plan import train

RADIUS = .025
SPECS = {
    # protect, radius, sweep, reference
    "P46":      (True,RADIUS,True,"reference"),
    "P46_open": (False,RADIUS,True,"reference"),
    "P46_zero": (True,0.,True,"reference"),
    "P46_end":  (True,RADIUS,False,"reference"),
    "P46_pool": (False,RADIUS,True,"pool")
}


def prepare(x,t,protect,baseline):
    """Select column zero as the feasible fallback and impose numeric bounds."""
    if baseline not in ("reference","pool"):
        raise ValueError("Unknown numeric comparator")
    if baseline=="pool":
        x = x[:,np.r_[x.shape[1]-1,np.arange(x.shape[1]-1)]]
    if not protect:
        return x
    r = x[:,0]
    hi = np.minimum(ceiling(r,t,False), np.where(r<t,np.nextafter(t,-np.inf),r))
    return np.clip(x,floor(r,t,False)[:,None],hi[:,None])


def learn(x,xt,y,t):
    unit = np.ones(len(y))
    estimates,logs = {},[]
    for label,(protect,radius,sweep,base) in SPECS.items():
        a,b = (prepare(bank,t,protect,base) for bank in (x,xt))
        law = Revision(y,np.arange(len(y)),unit,unit,t,radius,sweep)
        problem = Envelope(a,law,"open")
        plan = optimize(problem,(1/3,)*3 if sweep else (.25,.5,.25))
        z = action(b,plan.weights,t,"open")
        if protect:
            z = z.clip(b.min(1),b.max(1))
            if np.any((b[:,0]>=t)!=(z>=t)):
                raise ArithmeticError("Protected prediction changed a cutoff")
        estimates[label] = z
        info = plan.summary()
        info["severity_gain"] = info.pop("stop_gain")
        logs.append(dict(method=label,baseline=base,prior=law.prior,radius=radius,
                         cutoff=t,rows=len(y),**info))
    return estimates,logs


def predict(xc,y,xt,rc,rt,pc,pt,ht,t):
    fc,ft = UniformBins(pc,LOW),UniformBins(pt,LOW)
    r = UniformBins(rc,LOW).quantile(.5)
    b = UniformBins(rt,LOW).quantile(.5)
    q,u = fc.quantile(.5),ft.quantile(.5)
    cal = np.column_stack((features(fc,r,t)[0],xc))
    test = np.column_stack((features(ft,b,t)[0],xt))
    _,group = np.unique(xc,axis=0,return_inverse=True)
    w = np.ones(len(y))
    fitted,a,raw,h = learn_experts(fc,r,t,cal,y,w,group,False)
    left,right = fitted.predict(ft,test,t)
    policy,_,_ = train(a,raw,r,t,w,y,h)
    prices = policy.predict(left,right,b)
    out = dict(reference=b,pool=u,homogeneous=UniformBins(ht,LOW).quantile(.5),
            cal_absolute=u+tree(cal,y-q,test,w,True),
            cal_cost4=u+tree(cal,y-q,test,np.where(y>=t,4.,1.),True),
            P36=prices["P36"],P36_raw=prices["P36_raw"])
    more,logs = learn(np.column_stack((r,a,raw,q)),np.column_stack((b,left,right,u)),y,t)
    out.update(more)
    return out,logs


def stress(table,scale,base):
    """Stress each repetition as one panel aligned to the fold-specific threshold."""
    out = []
    if (np.shape(scale)!=(len(table),) or not np.isfinite(scale).all() or np.any(scale<=0.)
        or table.id.duplicated().any() or table.seed.nunique()!=1):
        raise ValueError("Need one complete repetition and positive scales")
    sign,cut = table.sign.to_numpy(),table.cut.to_numpy()
    def align(name):
        return (sign*table[name].to_numpy()-cut)/scale
    y = align("y")
    high = y>=0.
    np.testing.assert_array_equal(high,table["tail"].to_numpy())
    r = align(base)
    unit = np.ones(len(y))
    cols = [c for c in table if c not in ("tail","y","cut","sign","seed","fold","id")]
    for radius in (0.,RADIUS):
        law = Revision(y,np.arange(len(y)),unit,unit,0.,radius)
        for method in cols:
            if method==base:
                continue
            a = align(method)
            if not law.prior:
                v = np.full(3,np.nan)
                c = np.nan
            else:
                check = law.evaluate(a,r)
                v,c = check.value,check.cutoff[2]
                if radius==0.:
                    delta = abs(a-y)-abs(r-y)
                    np.testing.assert_allclose(v[:2],[delta.mean(),delta[high].mean()],
                                               atol=1.e-10,rtol=0.)
            out.append(dict(method=method,baseline=base,radius=radius,
                uncond=v[0],tail=v[1],adverse=v[2],offset=c,defined=bool(law.prior),
                robust=bool(v[2]<=1.e-11 and v[1]<-1.e-11)))
    return out


def run(row,root):
    name = row.dataset
    frame = read(root,name)
    x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    data = {"high":[],"low":[]}
    fits,checks,scores = [],[],[]
    for seed in REPEATS:
        folds,_ = split(x,seed)
        parts = {"high":[],"low":[]}
        scales = []
        for k in range(5):
            tr,va,te = indices(folds,k)
            with np.load(root/"forecasts"/name/f"r{seed}_f{k}.npz") as z:
                if z["digest"].item()!=signature(x,y,tr,va,te,seed,k):
                    raise ValueError("Wrong base predictions")
                low,high = float(z["low"]),float(z["high"])
                ref,pool,hom = (z[v] for v in ("reference","pool","homogeneous"))
            if low!=y[tr].min() or high!=y[tr].max() or low>=high:
                raise ValueError("Incorrect proper training range")
            scale = (high-low)/10.
            scales.append(np.full(len(te),scale))
            for label,sign in (("high",1),("low",-1)):
                a = low if sign==1 else -high
                cut = float(np.quantile(sign*y[tr],.95))
                t = 4.+(cut-a)/scale
                values,logs = predict(x[va],4.+(sign*y[va]-a)/scale,x[te],
                    ref[va,::sign],ref[te,::sign],pool[va,::sign],pool[te,::sign],hom[te,::sign],t)
                fits.extend(dict(dataset=name,direction=label,seed=seed,fold=k,scale=scale,**v)
                            for v in logs)
                pred = pd.DataFrame({q:sign*((v-4.)*scale+a) for q,v in values.items()})
                if not np.isfinite(pred.to_numpy()).all():
                    raise ValueError("Incomplete benchmark forecasts")
                parts[label].append(pred.assign(tail=sign*y[te]>=cut,cut=cut,y=y[te],
                                                   sign=sign,seed=seed,id=te,fold=k))
        for label,pieces in parts.items():
            table = pd.concat(pieces,ignore_index=True)
            np.testing.assert_array_equal(np.sort(table.id),np.arange(len(y)))
            for base in ("reference","pool"):
                checks.extend(dict(dataset=name,family=row.family,direction=label,seed=seed,**v)
                               for v in stress(table,np.concatenate(scales),base))
            data[label].append(table)
    for label,parts in data.items():
        panel = pd.concat(parts,ignore_index=True)
        scores.extend(aggregate(panel,name,row.family,label))
    df = pd.DataFrame(scores)
    prior = pd.read_csv(root/"scores"/(name+".csv"))
    for key in ("pool","homogeneous","reference"):
        for field in ("MAE","tail_MAE"):
            np.testing.assert_allclose(df[df.method==key].sort_values("direction")[field],
                     prior[prior.method==key].sort_values("direction")[field],
                     rtol=1.e-8,atol=1.e-12,equal_nan=True)
    return dict(scores=df,stress=pd.DataFrame(checks),fit=pd.DataFrame(fits))


def main(a):
    folder = a.root/"revision"
    folder.mkdir(exist_ok=True)
    tasks = list(selected(a.root))
    if a.only and set(a.only)-{q.dataset for q in tasks}:
        raise ValueError("Not a benchmark dataset")
    tables = ["scores","stress","fit"]
    with threadpool_limits(limits=1):
        for row in tasks:
            if a.only and row.dataset not in a.only:
                continue
            vals = run(row,a.root)
            for k in tables:
                path = folder/(row.dataset+"_"+k+".csv")
                tmp = path.with_suffix(".part")
                vals[k].to_csv(tmp,index=False)
                tmp.replace(path)
            print("Revision benchmark",row.dataset,flush=True)
    for k in tables:
        files = [folder/(q.dataset+"_"+k+".csv") for q in tasks]
        if not all(p.is_file() for p in files):
            if a.only:
                print("Subset finished. Full table not assembled.")
                break
            raise ValueError("Missing benchmark table")
        frame = pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
        suffix = "" if k=="scores" else "_"+k
        frame.to_csv(a.dest/f"ird_revision{suffix}.csv",index=False)
        if k=="scores":
            summary = summarize(frame)
            summary.to_csv(a.dest/"ird_revision_overview.csv",index=False)
            print(summary.round(4).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--only",nargs="+")
    main(p.parse_args())
