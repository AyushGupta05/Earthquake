"""Average high-label minimax optimization, finite distribution checks.

The small LPs here validate the theorem, not a fitted deployment system.
The retrospective panel only measures the information and eligibility limits.
"""
from __future__ import annotations

from math import fsum

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments import decision_diagnostics as source
from experiments.direction_floor import Market, loss, _q
from experiments.direction_floor_prices import (PROPOSALS, prices, improvement, projection, high_budget,
                                                 projected_credit, reference_gaps, requirements)
from experiments.direction_segments import DEST, TREE


def solve(*args,**kwargs):
    solution=linprog(*args,**kwargs,method="highs",
                     options={"primal_feasibility_tolerance":1.e-9,
                              "dual_feasibility_tolerance":1.e-9})
    if not solution.success:
        raise ArithmeticError(solution.message)
    return solution


def minimum_mean(m,p,s):
    if not (0.<p<=m.mass[-1]*(1.+1.e-12) and np.isfinite(s) and s<=m.mean+1.e-12):
        raise ValueError("Need attainable saving and positive, supported high mass")
    # Keep the exact credit when using a named endpoint. At very small
    # p, subtracting p directly from the mean can erase the entire group.
    return float(max(0,min(1,1-(_q(m.mean)-_q(s))/_q(p))))


def reduced(m,p,s,cap=0.):
    """Maximize a+c*e with four shared scalars k,l,a,c and epigraph variables."""
    e=minimum_mean(m,p,s)
    n=len(m.x)
    constraints=[]
    rhs=[]
    # k<=a, a+c<=k+l, k+l<=1, c<=l
    for row,b in (([1,0,-1,0],0),([-1,-1,1,1],0),([1,1,0,0],1),([0,-1,0,1],0)):
        constraints.append(np.r_[row,np.zeros(n)])
        rhs.append(b)
    constraints.append(np.r_[0,-s,0,0,m.mass])
    rhs.append(cap)
    for i,z in enumerate(m.x):
        for row,b in (([-1,0,0,0],0),([1,2*z,0,0],2*z),([0,z,1,z],2*z)):
            v=np.r_[row,np.zeros(n)]
            v[4+i]=-1
            constraints.append(v)
            rhs.append(b)
    ans=solve(np.r_[0,0,-1,-e,np.zeros(n)],A_ub=constraints,b_ub=rhs,
              bounds=[(0.,1.)]*4+[(None,None)]*n)
    return -ans.fun,ans.x[:4]


def table_program(m,p,s,cap=0.):
    """Independent LP allowing a different output at every signal value.

    Signal support contains 0, 1, the residual atoms, and interior points.
    Variables are a,c,l, all signal-specific actions, then ordinary price terms.
    """
    e=minimum_mean(m,p,s)
    v=np.unique(np.r_[m.x,e,.10,.38,.69,.95])
    j,i=np.indices((len(v),len(m.x))).reshape(2,-1)
    old=loss(v[j],m.x[i])
    n,k=len(m.x),len(v)
    block=lambda action: np.column_stack((np.zeros((len(i),2)),-old,
                                           action*np.eye(k)[j],-np.eye(n)[i]))
    upper=np.vstack((block(1.),block(-1.),
                     np.column_stack((np.ones(k),v,np.zeros(k),-np.eye(k),np.zeros((k,n)))),
                     np.r_[0.,0.,-s,np.zeros(k),m.mass]))
    rhs=np.r_[2*m.x[i],np.zeros(len(i)+k),cap]
    ans=solve(np.r_[-1.,-e,0.,np.zeros(k+n)],A_ub=upper,b_ub=rhs,
              bounds=[(None,None),(0.,None),(0.,None)]+[(0.,1.)]*k+[(None,None)]*n)
    return -ans.fun


def primal(m,p,s,params):
    """Maximize ordinary harm and minimize high gain by explicit couplings."""
    k,l,a,c=params
    e=minimum_mean(m,p,s)
    knot=(a-k)/(l-c) if l>c else 0.
    v=np.unique(np.r_[m.x,e,np.clip(knot,0.,1.)])
    q=np.maximum(k+l*v,a+c*v)
    n=len(m.x)
    old=loss(v[:,None],m.x)
    new=loss(q[:,None],m.x)
    worst=-solve(-new.ravel(),A_ub=old.reshape(1,-1),b_ub=[-s],
                 A_eq=np.tile(np.eye(n),len(v)),b_eq=m.mass).fun
    # Choose the perfect signal for each non-high atom, including at Z=1.
    # This leaves the greatest error budget for the high distribution. Work
    # in conditional probabilities so a very small group cannot vanish in
    # LP feasibility tolerances. At the perfect endpoint V=Z is forced.
    remaining=(_q(m.mean)-_q(s))/_q(p)
    if remaining<=0:
        gain=float(q[-1])
    else:
        bound=float(min(1,remaining))
        gain=solve(q,A_ub=(1.-v)[None,:],b_ub=[bound],
                   A_eq=np.ones((1,len(v))),b_eq=[1.]).fun
    return worst,gain


def validate():
    rng=np.random.default_rng(261229)
    rows=[]
    for n in range(2,9):
        for case in range(15):
            m=Market(np.r_[0.,rng.uniform(.02,.98,n-2),1.],rng.uniform(.1,1.,n))
            p=m.mass[-1]*(1. if case%2 else .5)
            other=m.mean-p
            for label,s in (("none",0.),("low",other*.55),("edge",other),
                            ("partial",other+p*.35),("perfect",m.mean)):
                for cap in (0.,-.5*s):
                    obj,params=reduced(m,p,s,cap)
                    table=table_program(m,p,s,cap)
                    harm,gain=primal(m,p,s,params)
                    floor=m.floor(s,-cap)
                    if floor is None:
                        raise ArithmeticError("Unexpected infeasible zero floor")
                    gaps=[abs(obj-table),max(0.,harm-cap),abs(gain-obj),
                          abs(obj-floor) if label in ("none","low","edge") else max(0.,floor-obj)]
                    if not np.isfinite(gaps).all() or max(gaps)>1.e-7:
                        raise ArithmeticError((label,gaps,obj,params,cap,s,p))
                    rows.append([label,*gaps,obj-floor])
    frame=pd.DataFrame(rows,columns=["case","free_value_gap","ordinary_violation",
                                      "primal_high_gap","floor_discrepancy","value_minus_floor"])
    summary=frame.groupby("case").max()
    summary["count"]=frame.groupby("case").size()
    summary.to_csv(DEST/"average_validation.csv",float_format="%.17g")
    print(summary.to_string(),flush=True)


def local(stage,task,sec,y,cut,points):
    """Calculate the same resource questions globally and in one fixed decile."""
    b=points[TREE]
    high=y>=cut
    base=improvement(y,b,y)
    caps=reference_gaps(y,b,high,points)
    decile=np.quantile(b,.9,method="higher")
    for group,mask in (("all",np.ones(len(y),bool)),("top10",b>=decile)):
        d=np.maximum(cut-b,0.)*mask
        moving=d>0.
        base_high,benefit=high_budget(y,b,high,moving,cut)
        if not moving.any() or not base_high>0. or not base>0.:
            raise ValueError("Expected nonempty movement and positive baseline risk")
        residual=np.clip((y[moving]-b[moving])/d[moving],0.,1.)
        market=Market(residual,d[moving],original=(y[moving],b[moving],cut))
        scale=market.scale
        non_high=fsum(np.clip((y-b)[~high],0.,d[~high]))
        p=benefit/scale
        if abs(market.mean-p-non_high/scale)>1.e-10:
            raise ArithmeticError("Decomposition of attainable credit fails")
        unit=100.*scale/base
        info=dict(stage=stage,task=task,seconds=sec,group=group,
                  cutoff=decile if group=="top10" else None,n=len(y),eligible=int(mask.sum()),
                  high=int(high.sum()),eligible_high=int((mask&high).sum()),
                  available_fraction=benefit/base_high,weighted_high=p,
                  nonhigh_pct=100.*non_high/base)
        gains={}
        for name in PROPOSALS:
            action=projection(points[name],b,cut,moving)
            shift=action-b
            saving=improvement(y,b,action)
            implied=max(0.,(saving-non_high)/benefit) if benefit else None
            if implied is not None and (implied>1.+1.e-10 or
                    implied>fsum(shift[high])/benefit+1.e-10):
                raise ArithmeticError("Impossible implied high benefit")
            s=projected_credit(saving,scale)
            gains[name]=(s,implied)
        for name,selected in (("tree",caps[:1]),("joint",caps)):
            extra,rho=requirements(selected,base_high,scale,benefit)
            cost=prices(market,extra,rho,unit)
            for method,(s,implied) in gains.items():
                certificate=market.floor(s,extra)
                yield dict(info,reference=name,proposal=method,**cost,
                           achieved_pct=s*unit,covered_by_nonhigh=s<=non_high/scale,
                           min_high_movement=implied,uniform=certificate,
                           enough=market.allows(s,rho,extra))


def run():
    source.dv.check_seals()
    DEST.mkdir(parents=True,exist_ok=True)
    validate()
    rows=[]
    for stage,tasks in source.TASKS.items():
        for task in tasks:
            for sec,y,_,t,p,_ in source.load(stage,task):
                rows.extend(local(stage,task,sec,y,t,p))
            print(stage,task,"done",flush=True)
    table=pd.DataFrame(rows)
    keys=["stage","task","seconds","reference","proposal"]
    if len(table)!=696 or table.duplicated(keys+["group"]).any():
        raise ArithmeticError("Missing or duplicate resource comparisons")
    raw=table[table.group=="all"].set_index(keys).sort_index()
    old=pd.read_csv(DEST/"floor_credits.csv",float_precision="round_trip").set_index(keys).sort_index()
    if not old.index.equals(raw.index):
        raise ArithmeticError("Mismatched full archived cases")
    np.testing.assert_allclose(raw.achieved_pct,old.achieved_pct,atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose(raw.uniform,old.floor,atol=1.e-10,rtol=1.e-10,equal_nan=True)
    table.to_csv(DEST/"localization.csv",index=False,float_format="%.17g")
    single=table.drop_duplicates(["stage","task","seconds","group","proposal"])
    print("Coverage, once per cell and proposal")
    print(single.groupby(["stage","group"])["covered_by_nonhigh"].sum().to_string())
    print("Sufficient for the target, by reference")
    print(table.groupby(["stage","group","reference"])["enough"].sum().to_string())


if __name__=="__main__":
    run()
