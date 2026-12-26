"""Independent finite LP checks for the proposed conversion theorem."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.direction_floor import Market, loss
from experiments.direction_segments import DEST


def optimize(*args,**kwargs):
    result=linprog(*args,**kwargs,method="highs",
                   options={"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})
    if not result.success:
        raise ArithmeticError(result.message)
    return float(result.fun)


def floors_lp(m,t,s):
    """Optimize over all survival profiles with the given mean, not their formulas."""
    length = len(m.h)
    width = np.maximum(m.x[1:]-np.maximum(t,m.x[:-1]),0.)
    change = np.diff(np.eye(length),axis=0)
    feasible=dict(A_ub=np.vstack((change,-change)),
                  b_ub=np.r_[np.zeros(length-1),-2*np.diff(m.h)],
                  A_eq=m.width[None,:],b_eq=[s],
                  bounds=list(zip(np.maximum(2*m.h-1.,0.),m.h)))
    ordinary = np.sum(m.mass*loss(t,m.x))
    return (ordinary-optimize(width,**feasible),ordinary+optimize(-width,**feasible))


def game_lp(m,t,s,converter):
    """Independent finite minimax dual and primal adversary for the supplied map.

    V may take any residual support point, including 0 and 1. The lower-bound
    construction is available on this set. The dual can choose an unrelated
    real-valued action in [t,1] at every V and any nonnegative multiplier.
    """
    z = m.x
    k = len(z)
    idx,jdx = np.indices((k,k)).reshape(2,-1)
    # idx indexes the proposal V, jdx indexes the realized Z.
    previous = loss(z[idx],z[jdx])
    gamma = np.eye(k)[jdx]
    move = np.eye(k)[idx]
    rows = np.vstack([np.column_stack([sgn*move,-previous,-gamma]) for sgn in (-1.,1.)])
    rhs = np.r_[np.zeros(len(idx)),2.*z[jdx]]
    dual = optimize(np.r_[np.zeros(k),-s,m.mass],A_ub=rows,b_ub=rhs,
                    bounds=[(t,1.)]*k+[(0.,None)]+[(None,None)]*k)
    current = loss(converter.apply(z[idx]),z[jdx])
    primal = -optimize(-current,A_eq=gamma.T,b_eq=m.mass,A_ub=previous[None,:],b_ub=[-s])
    return dual,primal


def discrepancy(m,t,s):
    high,low = floors_lp(m,t,s)
    h,z = m.level(s),m.level(s,True)
    worst,best = m.cost(t,h),m.cost(t,z,True)
    action = m.converter(t,s)
    dual,primal = game_lp(m,t,s,action)
    err = dict(max_cost=abs(high-worst),min_cost=abs(low-best),
               game_dual=abs(dual-worst),game_primal=abs(primal-worst),
               order=max(0.,best-worst))
    for name,level,good,goal in (("worst",h,False,worst),("best",z,True,best)):
        left,right,prob = m.paired_law(level,good)
        mu = np.zeros(len(m.x))
        for x in (left,right):
            np.add.at(mu,np.searchsorted(m.x,x),prob*.5)
        err[name+"_mass"] = np.abs(mu-m.mass).max()
        err[name+"_area"] = abs(np.sum(prob*left)-s)
        q = np.maximum(t,left) if good else action.apply(left)
        actual = np.sum(prob*(loss(q,left)+loss(q,right))*.5)
        err[name+"_attain"] = abs(actual-goal)
    return err


def instances():
    for z,p in (([0],[1]),([1],[1]),([.5],[1]),([0,1],[.5,.5]),
                ([0,.1,.4,1],[.8,.1,.06,.04]),([0,.6,.9,1],[.05,.55,.1,.30]),
                ([0,.125,.25,.5,1],[1.,1.,1.,1.,1.])):
        yield Market(z,p)
    rng=np.random.default_rng(261228)
    for n in range(2,10):
        for _ in range(16):
            x=rng.choice(np.arange(31),size=n,replace=False)/30.
            yield Market(x,rng.uniform(.01,1.,size=n))


def run():
    total=0
    worst={}
    for m in instances():
        for s in np.unique(np.linspace(m.base,m.mean,4)):
            for t in np.unique([0.,.13,.47,.91,1.,m.median]):
                for k,v in discrepancy(m,t,s).items():
                    if not np.isfinite(v) or v>1.e-7:
                        raise ArithmeticError((k,v,m.x,m.mass,t,s))
                    worst[k]=max(worst.get(k,0.),v)
                total+=1
    table=pd.DataFrame([dict(check=k,cases=total,max_error=v) for k,v in worst.items()])
    DEST.mkdir(parents=True,exist_ok=True)
    table.to_csv(DEST/"floor_validation.csv",index=False,float_format="%.17g")
    print(total,"cases",4*total,"independent LP solutions")
    print(table.to_string(index=False))


if __name__=="__main__":
    run()
