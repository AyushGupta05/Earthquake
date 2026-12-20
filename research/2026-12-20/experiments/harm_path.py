"""Compare decision rules at the same observed MAE and high-record harm.

The constraints use evaluation labels and are hindsight diagnostics only.
No decision parameter is returned to the forecaster.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.decision import CUTOFF
from experiments.frontier import RATIOS, wmed
from experiments.ledger import context
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.replay import DURATIONS
from experiments.screen import read
from experiments.surplus_rule import floor

TOL = 1.e-7


def feasible_interval(y, b, a, budget):
    """Exact alpha interval for mean |y-b-alpha*(a-b)| <= budget on [0,1].

    Between successive residual zero crossings this function is affine.
    """
    y, b, a = (np.asarray(v, dtype=float) for v in (y,b,a))
    if (not np.isfinite(budget) or budget<0 or y.ndim!=1 or not len(y)
            or b.shape!=y.shape or a.shape!=y.shape
            or not all(np.isfinite(v).all() for v in (y,b,a))):
        raise ValueError("Invalid losses or error limit")
    residual = b-y
    d = a-b
    crossing = (residual*(a-y) < 0.)
    x = -residual[crossing]/d[crossing]
    order = x.argsort()
    x = np.r_[0.,x[order],1.]
    slope = np.where(residual==0.,abs(d),np.sign(residual)*d).sum()
    jumps = 2.*abs(d[crossing][order])
    slopes = (slope+np.r_[0.,np.cumsum(jumps)])/len(y)
    costs = np.mean(abs(residual))+np.r_[0.,np.cumsum(slopes*np.diff(x))]
    if abs(costs[-1]-np.mean(abs(a-y)))>1.e-10:
        raise ArithmeticError("Failed to recover last error")
    mask = costs<=budget
    if not mask.any():
        return None
    i,j = np.flatnonzero(mask)[[0,-1]]
    lower = x[i] if i==0 else x[i]+(budget-costs[i])/slopes[i-1]
    upper = x[j] if j==len(x)-1 else x[j]+(budget-costs[j])/slopes[j]
    return float(np.clip(lower,0.,1.)),float(np.clip(upper,0.,1.))


def harm_limits(b, a, r, count, volume, peak):
    """Nondecreasing harm vs the reference from an upward-only starting action.

    b, a and r are predictions on high records. Lowering a forecast on this
    subset increases its absolute error by exactly its decrease from r.
    """
    b,a,r = (np.asarray(v,dtype=float) for v in (b,a,r))
    if (r.ndim!=1 or not len(r) or b.shape!=r.shape or a.shape!=r.shape
            or not all(np.isfinite(v).all() for v in (b,a,r))
            or (b<r-1.e-11).any() or int(count)!=count or count<0 or volume<0 or peak<0
            or not np.isfinite([volume,peak]).all()):
        raise ValueError("Invalid values or nonmonotone initial damage")
    mask = a<r
    if not mask.any():
        return 1.,1.,1.
    width = b[mask]-a[mask]
    start = np.maximum(b[mask]-r[mask],0.)
    if (width<=0).any():
        raise ValueError("Invalid downward movement from template")
    at = (start+TOL)/width
    cnt = 1. if count>=len(at) else min(1.,np.partition(at,count)[count])
    mx = min(1.,float(np.min((start+peak)/width)))
    order = np.argsort(start/width)
    mass = ((volume+np.cumsum(start[order]))/np.cumsum(width[order])).min()
    return float(cnt),min(1.,float(mass)),mx


def along(y,high,b,a,r,target):
    """Exact best feasible point on a deterministic line, including its endpoints."""
    if (not high.any() or (b<r-1.e-11).any()
            or not all(np.allclose((abs(y-p)-abs(y-r))[high],(r-p)[high],rtol=0.,atol=1.e-10)
                       for p in (b,a,target))):
        raise ValueError("Need linear high-label gains on the full path")
    budget = np.mean(abs(y-target))
    delta = np.maximum(0.,r[high]-target[high])
    caps = harm_limits(b[high],a[high],r[high],int((delta>TOL).sum()),delta.sum(),delta.max())
    feasible = feasible_interval(y,b,a,budget+1.e-12)
    gap = (r[high]-target[high]).mean()
    for label,limit in (("mean",1.),("count",caps[0]),("volume",caps[1]),("maximum",caps[2]),
                        ("all",min(caps))):
        row = dict(restriction=label,limit=limit,target_d_high=gap,
                   allowed_count=int((delta>TOL).sum()),allowed_mass=delta.sum(),allowed_max=delta.max())
        if not feasible or feasible[0]>limit+1.e-12:
            yield dict(**row,feasible=False,advances=True)
            continue
        lo,hi = feasible
        rate = min(hi,limit) if np.mean((a-b)[high])>0. else lo
        value = b+rate*(a-b)
        damage = np.maximum(0.,r[high]-value[high])
        cost = np.mean(abs(y-value))
        tail = np.mean((r-value)[high])
        if cost>budget+2.e-10:
            raise ArithmeticError("Outside mean-error budget")
        # Exclude floating point ambiguity at the exact count transition.
        n = int((damage>TOL+1.e-11).sum())
        if (label=="all" and (n>row["allowed_count"] or damage.sum()>delta.sum()+1.e-8
                              or damage.max()>delta.max()+2.e-11)):
            raise ArithmeticError("Blended competitor violates harm limits")
        yield dict(**row,feasible=True,alpha=rate,observed_cost=cost,observed_count=n,
                   observed_max=damage.max(),observed_mass=damage.sum(),best=tail,
                   difference=gap-tail,advances=gap<tail-1.e-11)


def damage(y,h,ev,seq,r,actions):
    """Count both any adverse row and net adverse earthquakes, within and across times."""
    for name,a in actions.items():
        d = abs(a[h]-y[h,None])-abs(r[h]-y[h,None])
        for j,sec in enumerate((*DURATIONS,0)):
            v = d if sec==0 else d[:,j:j+1]
            out = dict(method=name,seconds=sec,observations=v.size,
                adverse=int((v>TOL).sum()),material=int((v>.05).sum()),
                material_10=int((v>.1).sum()),material_20=int((v>.2).sum()),
                improved=int((v< -TOL).sum()),harm=np.maximum(v,0.).sum(),
                gain=np.maximum(-v,0.).sum(),maximum=max(0.,v.max()),
                high_rows_damaged=int((v.max(1)>TOL).sum()))
            for key,ids in (("event",ev[h]),("sequence",seq[h])):
                counts=np.bincount(ids)
                totals=np.bincount(ids,weights=v.sum(1),minlength=len(counts))
                net=totals[counts>0]/counts[counts>0]/v.shape[1]
                out.update({key+"_count":len(net),key+"_worse":int((net>TOL).sum()),
                    key+"_any":len(np.unique(ids[v.max(1)>TOL])),
                    key+"_better":int((net< -TOL).sum()),key+"_max":float(net.max())})
            yield out


def path_summary(family,y,high,a,r):
    d = abs(a-y)-abs(r-y)
    v = np.maximum(0.,d[high])
    return dict(family=family,ratio=1.,d_MAE=d.mean(),d_tail=d[high].mean(),
        n_harm=int((v>TOL).sum()),mass=v.sum(),maximum=v.max())


def frequency_curves(folder,y,r,t,j):
    """A conventional pooled weighted median with exactly the same alert and step limits."""
    high = y>=t
    heads = read(folder)
    sums = {}
    for start in range(0,len(y),8192):
        ix = slice(start,start+8192)
        f = UniformBins(np.mean([p[ix,j] for p in heads.values()],axis=0,dtype=float))
        raw = wmed(f,t,RATIOS)
        ref = r[ix,None]
        top = ceiling(ref,t)
        bot = floor(ref,t)
        for nm,x in (("up",np.clip(raw,ref,top)),("two",np.clip(raw,bot,top))):
            diff = abs(x-y[ix,None])-abs(ref-y[ix,None])
            tail = diff[high[ix]]
            val = sums.setdefault(nm,np.zeros((5,len(RATIOS))))
            val[0] += diff.sum(0)
            val[1] += tail.sum(0)
            val[2] += (tail>TOL).sum(0)
            val[3] += np.maximum(tail,0.).sum(0)
            val[4] = np.maximum(val[4],tail.max(0,initial=0.))
    return pd.DataFrame([dict(family=key,ratio=ratio,d_MAE=all_/len(y),d_tail=high_/high.sum(),
                               n_harm=int(n),mass=total,maximum=peak)
        for key,rows in sums.items() for ratio,(all_,high_,n,total,peak) in zip(RATIOS,rows.T)])


def match(table,target,constraint="all"):
    """Randomization over fixed rules subject to mean constraints and a per-rule maximum."""
    keys = dict(all=["d_MAE","n_harm","mass"],mean=["d_MAE"],
                count=["d_MAE","n_harm"],mass=["d_MAE","mass"])[constraint]
    f = table.reset_index(drop=True)
    if constraint=="all":
        f = f[f.maximum<=target["maximum"]+1.e-12].reset_index(drop=True)
    if len(f):
        limits = np.array([target[k] for k in keys])
        A = f[keys].values.T
        # Work with mean distances in microunits to reduce feasibility slack.
        scale = np.array([1.e5 if k=="d_MAE" else 1. for k in keys])
        c = f.d_tail.to_numpy()
        sol = linprog(c,A_ub=A*scale[:,None],b_ub=limits*scale,
                      A_eq=np.ones((1,len(c))),b_eq=[1.],bounds=(0.,1.),method="highs",
                      options={"primal_feasibility_tolerance":1.e-9,
                               "dual_feasibility_tolerance":1.e-9})
        if sol.success:
            if ((A@sol.x-limits)*scale > 1.e-6).any():
                raise ArithmeticError("LP solution over budget")
            used = np.flatnonzero(sol.x>1.e-9)
            members = "|".join(f"{f.family[k]}({f.ratio[k]:g})={sol.x[k]:.10g}" for k in used)
            return dict(feasible=True,best=sol.fun,difference=target["d_tail"]-sol.fun,
                        advances=target["d_tail"]<sol.fun-1.e-10,mixture=members)
        if sol.status!=2:
            raise ArithmeticError(sol.message)
    return dict(feasible=False,advances=True)
def run(tag,root,dest):
    folder = root/tag
    ctx = context(tag,root)
    y,h = ctx["y"],ctx["high"]
    t = CUTOFF[tag]
    with np.load(folder/"surplus.npz") as z:
        r = z["mix"]
        all_pts = {k:z[k] for k in z.files if k!="mix"}
    for name,keys in (("probe",("P15","sign","median","probability","P11")),
                      ("single",("squared","P16")),("tilt",("P19","P19_min"))):
        with np.load(folder/(name+".npz")) as z:
            for key in keys:
                label = key if key.startswith("P") else ("P16_" if name=="single" else "P15_")+key
                if label in all_pts:
                    raise ValueError("Duplicate prediction key")
                all_pts[label] = z[key]
    line, relaxed, rival = [],[],[]
    for j,sec in enumerate(DURATIONS):
        pts = {k:v[:,j] for k,v in all_pts.items()}
        b = pts["P15"]
        ref = r[:,j]
        for name,a in pts.items():
            if (not np.isfinite(a).all() or (a<floor(ref,t)-1.e-10).any()
                    or (a>ceiling(ref,t)+1.e-10).any()):
                raise ArithmeticError("Noncomparable bounds for "+name)
        cur = frequency_curves(folder,y,ref,t,j)
        fixed = {k:path_summary(k,y,h,a,ref) for k,a in {"mix":ref,**pts}.items()}
        controls = ["mix","P11","P15","P15_sign","P15_median","P15_probability","P16_squared",
                    "P18_direct","P18_median"]
        curves = pd.concat([cur,pd.DataFrame([fixed[k] for k in controls])],ignore_index=True)
        rival.append(curves.assign(seconds=sec,catalogue=tag))
        for target in ["P18","P18_k1","P18_k2","P18_k8","P18_k16","P15","P18_direct","P19_min"]:
            for which,members in (("curves",cur),("curves+controls",curves[curves.family!=target])):
                for key in ("mean","count","mass","all"):
                    relaxed.append(dict(catalogue=tag,seconds=sec,target=target,rival=which,
                        restriction=key,**fixed[target],**match(members,fixed[target],key)))
            if target.startswith("P18") and target!="P18_direct":
                for other in ["P18_direct","P18_k1","P18_median"]:
                    if other!=target:
                        line.extend(dict(catalogue=tag,seconds=sec,target=target,rival=other,**v)
                                    for v in along(y,h,b,pts[other],ref,pts[target]))
        print(tag,"harm",sec,flush=True)
    event = pd.DataFrame(damage(y,h,ctx["ev"],ctx["seq"],r,all_pts)).assign(catalogue=tag)
    for name,frame in (("mixtures",pd.DataFrame(relaxed)),("lines",pd.DataFrame(line)),
                        ("events",event),("rivals",pd.concat(rival,ignore_index=True))):
        frame.to_csv(dest/f"harm_{name}_{tag}.csv",index=False,float_format="%.16g")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    for tag in a.tags:
        run(tag,a.root,a.dest)
