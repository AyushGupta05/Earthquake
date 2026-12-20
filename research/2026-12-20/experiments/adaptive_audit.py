"""P31. Chronological replay within each fold. Earlier labels form extra input."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.adaptive_menu import Learner
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.event_matches import origins
from experiments.ledger import context,record
from experiments.replay import DURATIONS


def continuum(total,spread,g):
    """Exact maximum of the piecewise quadratic interpolation certificate."""
    a,b = total[:-1],total[1:]
    c = (np.diff(g)*spread)[:,None]
    u = np.divide(b-a+c,2.*c,out=np.zeros_like(a),where=c>0.).clip(0.,1.)
    score = (1.-u)*a+u*b+u*(1.-u)*c
    return max(float(total.max()),float(score.max()))


def partition(blocks):
    if blocks.ndim!=1 or not len(blocks) or not np.isfinite(blocks).all():
        raise ValueError("Check feedback calendar")
    order = np.argsort(blocks,kind="stable")
    ends = np.r_[0,np.flatnonzero(np.diff(blocks[order]))+1,len(order)]
    for a,b in zip(ends,ends[1:]):
        yield order[a:b]


def replay(x,y,t,blocks,name,prior,ordered=True):
    if blocks.shape!=y.shape or len(x)!=len(y):
        raise ValueError("Time and data must agree")
    learner = Learner(t,prior,ordered=ordered)
    g = learner.grid
    actual = np.zeros_like(learner.total)
    price4 = int(np.flatnonzero(abs(g-.6)<1.e-12)[0])
    scalar = {name:np.full(len(y),np.nan)}
    if name=="P31":
        scalar.update(P31_all=np.empty(len(y)),P31_high=np.empty(len(y)))
    if not ordered:
        scalar["P31_sort"] = np.empty(len(y))
    spread = np.zeros(len(g)-1)
    pre = post = 0
    for ids in partition(blocks):
        inputs = x[ids]
        view = learner.publish(inputs)
        z = view.ordered
        pre += int(np.sum((np.diff(view.raw,axis=1)<-1.e-10).any(1)))
        post += int(np.sum((np.diff(z,axis=1)<-1.e-10).any(1)))
        scalar[name][ids] = z[:,price4]
        if name=="P31":
            scalar["P31_all"][ids],scalar["P31_high"][ids] = z[:,0],z[:,-1]
        if not ordered:
            scalar["P31_sort"][ids] = np.sort(z,axis=1)[:,price4]
        spread += np.abs(np.diff(z,axis=1)).sum(0)
        # A single label reveal for all waveforms of a block.
        truth = y[ids]
        grad = learner.update(inputs,view,truth)
        w = 1.+np.where((truth>=t)[:,None],g,-g)
        val = np.sum(abs(z-truth[:,None])*w,axis=0)
        diff = val[:,None]-np.einsum("ij,ik->jk",w,abs(inputs-truth[:,None]),optimize=False)
        if np.any(diff>grad+1.e-8+1.e-11*len(ids)):
            raise ArithmeticError("Observed expert error above linear bound")
        actual += diff
    if (post and ordered) or not all(np.isfinite(d).all() for d in scalar.values()):
        raise ArithmeticError("Missing values or crossing estimates")
    bound = learner.bound()
    n = len(y)
    meta = dict(method=name,records=n,blocks=learner.blocks,raw_cross=pre,cross=post,
                max_violation=learner.maximum_violation,scale=learner.scale,
                total_capital=learner.capital.sum(),share_debit=learner.debit,
                mean_joint_gap=np.sum(np.diff(g)**2*spread)/(6.*n),
                interpolation_cost=np.max(np.diff(g)*spread)/(4.*n),
                max_grid=float(learner.total.max()/n),
                actual_grid=float(actual.max()/n),
                all_prices=continuum(learner.total,spread,g)/n,
                theorem=continuum(bound,spread,g)/n)
    table = [dict(**meta,price=p,best_expert_regret=a.max()/n,reference=a[0]/n,
                  anchor=a[-1]/n,convex_upper=d.max()/n,prod_upper=c.max()/n)
             for p,a,d,c in zip(g,actual,learner.total,bound)]
    return scalar,table


def run(tag,root,dest):
    ctx = context(tag,root)
    cal = origins(tag.split("_")[0],root)
    times = cal.t.to_numpy()[ctx["ev"]]
    blocks = np.floor(times/86400.).astype(np.int64)
    weeks = (blocks+3)//7  # 1970-01-01 was a Thursday
    t = CUTOFF[tag]
    y,fold = ctx["y"],ctx["fold"]
    folder = root/tag
    with np.load(folder/"price24.npz") as data:
        ref,anchor = data["mix"],data["P24"]
    if ref.shape!=(len(y),3) or anchor.shape!=ref.shape:
        raise ValueError("Incomplete reference or P24")
    points = {"mix":ref}
    logs = []
    for k in range(5):
        ids = np.flatnonzero(fold==k)
        for j,d in enumerate(DURATIONS):
            with np.load(folder/"prices"/f"f{k}_s{d}_archive.npz") as z:
                np.testing.assert_array_equal(ids,z["ix"])
                np.testing.assert_array_equal(ref[ids,j],z["r"])
                if float(z["t"])!=t:
                    raise ValueError("Threshold mismatch")
                x = np.column_stack((z["r"],z["first"],z["raw"],anchor[ids,j]))
            if x.shape!=(len(ids),27):
                raise ValueError("Expert set has changed")
            p = np.r_[np.full(26,.5/26),.5]
            if "P31_fixed" not in points:
                points["P31_fixed"] = np.full(ref.shape,np.nan)
            points["P31_fixed"][ids,j] = np.einsum("ij,j->i",x,p,optimize=False)
            for b,name,w,order in ((blocks,"P31",p,True),(weeks,"P31_week",p,True),
                             (blocks,"P31_uniform",np.ones(27),True),(blocks,"P31_raw",p,False)):
                reports,records = replay(x,y[ids],t,b[ids],name,w,order)
                for key,value in reports.items():
                    if key not in points:
                        points[key] = np.full(ref.shape,np.nan)
                    points[key][ids,j] = value
                logs.extend(dict(catalogue=tag,seconds=d,fold=k,**r) for r in records)
            print(tag,"feedback",k,d,flush=True)
    rows = []
    for name,a in points.items():
        if name=="mix":
            continue
        if not np.isfinite(a).all():
            raise ValueError("Missing outputs")
        for j,d in enumerate(DURATIONS):
            row = record(tag,name,d,a[:,j],ref[:,j],ctx)
            row.update(models=15,feedback=name!="P31_fixed")
            rows.append(row)
    save(folder,"adaptive",**points)
    pd.DataFrame(logs).to_csv(dest/f"feedback_{tag}.csv",index=False)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"ledger_{tag}_adaptive.csv",index=False,float_format="%.16g")
    print(tag,table.groupby("method").agg(passed=("point_pass","sum"),
              mean=("pct_all","mean"),high=("pct_high","mean")).round(5).to_string(),
              flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest)
