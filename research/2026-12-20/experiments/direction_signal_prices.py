"""Retrospective value of an extra conditional mean, never a fitted result."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

from experiments import decision_diagnostics as source
from experiments.direction_floor import Market, _q, _down, Credit
from experiments.direction_floor_prices import (PROPOSALS, improvement, projection, projected_credit, high_budget,
                                                 reference_gaps, requirements)
from experiments.direction_signal import Law, lp
from experiments.direction_segments import DEST, TREE, PathLoss


@dataclass
class Fit:
    value: float
    params: np.ndarray
    violation: float
    rounds: int

    def apply(self,v):
        if len(self.params)==4:
            k,l,a,c=self.params
            return np.maximum(k+l*v,a+c*v)
        a,c,_=self.params
        return a+c*v


def totals(m,t):
    """Probability and first moment on the prefix through t, including ties."""
    t=float(np.clip(t,0.,1.))
    i=np.searchsorted(m.x,t,side="right")-1
    if i==len(m.h):
        return 1.,float(m.mean)
    return m._left[i]/m.W,m._prefix[i]/(m.W*m._unit)


def supporting_plane(d,x):
    """One active affine lower bound on the ordinary cost.

    Select the largest of up to three lines in Z on successive intervals.
    The expected value of a line needs just the interval mass and moment.
    """
    if len(x)==3:
        a,c,l=x
        end=(2*a+c-l)/(2*(1-l)) if l<1. else 0.
        w,f=totals(d.m,end)
        return np.array([2*w-1,w-d.p*d.r,-d.s-w+2*f+d.p*d.r]),-2*f
    k,l,a,c=x
    cross=(a-k)/(l-c) if l>c else (1. if a>k else 0.)
    end=k/(1.-l) if l<1. else 0.
    if cross<=end:
        w,f=totals(d.m,cross)
        v,g=totals(d.m,end)
    else:
        corner=(a+k)/(2-l-c) if l+c<2. else 0.
        v,g=w,f=totals(d.m,corner)
    return np.array([(v-w)-(1-v),2*g-f-d.s,w,f]),-2*g


def best_shrink_saving(d):
    # c=l+(1-l)u. Saving is l*S+(1-l)f(u), with
    # f(u)=2*M(u/2)-u*(1-p*R). Its right slope is p*R-F_Z(u/2).
    # Select the rightmost maximizer to cover flat or binding budgets.
    pr=_q(d.p)*_q(d.r)
    j=bisect_right(d.m._left,pr*d.m.W)
    u=min(Fraction(1),2*d.m._x[j])
    value=2*d.m._moment(u/2)-u*(1-pr)
    if _q(d.s)>=value:
        return Fraction(1),Fraction(1),_q(d.s)
    return u,Fraction(),value


def feasible_fit(d,x,control,upper,iteration):
    """Check the candidate exactly, mixing in a safe rule if necessary.

    Compute the bound at rational parameters before display rounding.
    Reject unresolved discrepancies instead of using LP slack as evidence.
    """
    one,zero=Fraction(1),Fraction()
    v=[min(one,max(zero,_q(t))) for t in x]
    p,r,s,extra=map(_q,(d.p,d.r,d.s,d.extra))
    e=max(r,min(one,1-(_q(d.m.mean)-s)/p))
    def term(weight,numerator):
        if not weight:
            return zero
        return weight*d.m._moment(min(one,numerator/weight))
    if control=="free":
        k,l,a,c=v
        k=min(k,1-l)
        c=min(c,l)
        a=max(k,min(a,k+l-c))
        v=[k,l,a,c]
        if (a-k)*(1-l)<=k*(l-c):
            cost=a-term(l-c,a-k)-2*term(1-l,k)-l*s
        else:
            cost=a-term(2-l-c,a+k)-l*s
    else:
        a,c,l=v
        a=zero if control=="shrink" else min(a,1-c)
        l=min(l,c)
        v=[a,c,l]
        cost=a+c-l-term(2*(1-l),2*a+c-l)-l*s-p*(c-l)*r
    value=a+c*e
    if cost+extra>0:
        if control=="shrink":
            level,dual,credit=best_shrink_saving(d)
            safe=[zero,level,dual]
            safe_gain,slack=level*e,credit-extra
        elif s>=_q(d.m.base):
            safe=[zero,one,zero,one] if control=="free" else [zero,one,one]
            safe_gain,slack=e,s-extra
        else:
            const=d.m._cross(Fraction(1,2))
            safe=[const,zero,const,zero] if control=="free" else [const,zero,zero]
            safe_gain,slack=const,-d.m._price(const)-extra
        if slack<0:
            raise ArithmeticError("No verified fallback for approximate LP boundary")
        weight=slack/(slack+cost+extra)
        v=[weight*i+(1-weight)*j for i,j in zip(v,safe)]
        cost=weight*cost-(1-weight)*(slack+extra)
        value=weight*value+(1-weight)*safe_gain
    if cost+extra>0 or abs(float(value)-upper)>1.e-6:
        raise ArithmeticError(("Unresolved ordinary constraint",upper,float(value),d))
    return Fit(_down(value),np.asarray(v,dtype=float),0.,iteration)


def optimum(d,control="free"):
    """Cutting planes on four variables, or three for the two controls.

    Return None when no action can meet the overall cap. LP accuracy is
    for comparisons on the supplied panels, not an exact finite-sample test.
    """
    if _q(d.extra)>max(_q(d.m.base),_q(d.s)):
        return None
    if control=="shrink" and best_shrink_saving(d)[2]<_q(d.extra):
        return None
    # If the best possible constant has no slack and the supplied
    # information is strictly worse, (5) forces the zero action whenever
    # the largest minimizing constant is zero. This includes tiny losses.
    if (_q(d.extra)==_q(d.m.base) and _q(d.s)<_q(d.m.base)
            and d.m.floor(d.m.base,d.m.base)==0.):
        return Fit(0.,np.zeros(4 if control=="free" else 3),0.,0)
    if control=="free":
        obj=[0.,0.,-1.,-d.e]
        rows=[[1.,0.,-1.,0.],[-1.,-1.,1.,1.],[1.,1.,0.,0.],[0.,-1.,0.,1.]]
        rhs=[0.,0.,1.,0.]
        bounds=[(0.,1.)]*4
    elif control in ("affine","shrink"):
        obj=[-1.,-d.e,0.]
        rows=[[1.,1.,0.],[0.,-1.,1.]]
        rhs=[1.,0.]
        bounds=[(0.,0. if control=="shrink" else 1.),(0.,1.),(0.,1.)]
    else:
        raise ValueError("Unknown rule family")
    for iteration in range(1,101):
        fit=lp(obj,A_ub=rows,b_ub=rhs,bounds=bounds)
        if fit is None:
            return None
        rule=fit.x
        slope,offset=supporting_plane(d,rule)
        residual=float(slope@rule+offset+d.extra)
        if residual<=5.e-13:
            return feasible_fit(d,rule,control,-fit.fun,iteration)
        rows.append(slope*1.e4)
        rhs.append((-d.extra-offset)*1.e4)
    raise ArithmeticError("Ordinary cost planes did not converge")

def affine_threshold(m):
    """Sufficient regime where all robust high values have affine optima."""
    h0=1-Fraction(m._left[0],m.W)
    return m._integral(h0,Fraction(1),False)


def status(value,target,strict,precision=1.e-6):
    """Conservative numerical screen. Boundary labels are never successes."""
    if value is None:
        return "infeasible"
    if not np.isfinite(value) or not np.isfinite(target):
        raise ArithmeticError("Nonfinite value or target")
    if value==target:
        return "tie_strict_fail" if strict else "boundary_equal"
    if abs(value-target)<=precision:
        return "boundary_near"
    return "pass" if value>target else "miss"


def cell(stage,task,seconds,y,cut,points):
    b=points[TREE]
    high=y>=cut
    d=np.maximum(cut-b,0.)
    move=d>0
    base_high,gain=high_budget(y,b,high,move,cut)
    if not gain>0. or not base_high>0.:
        raise ArithmeticError("No available movement in this archived cell")
    z=np.clip((y[move]-b[move])/d[move],0.,1.)
    m=Market(z,d[move],original=(y[move],b[move],cut))
    total=m.scale
    p=Credit(_q(gain)/_q(total))
    floor_end=affine_threshold(m)
    gaps=reference_gaps(y,b,high,points)
    for name in PROPOSALS:
        action=projection(points[name],b,cut,move)
        v=(action[move]-b[move])/d[move]
        saved=improvement(y,b,action)
        s=projected_credit(saved,total)
        # On this archive the aggregate-only average optimum coincides
        # with the uniform floor. Never assume this for new data.
        if _q(s)>_q(m.mean)-_q(gain)/_q(total):
            raise ArithmeticError("Aggregate information already implies a positive high mean")
        r=Credit(_q(improvement(y[high],b[high],action[high]))/_q(gain))
        path=PathLoss(y,b,action)
        for ref,active in (("tree",gaps[:1]),("joint",gaps)):
            extra,target=requirements(active,base_high,total,gain)
            law=Law(m,p,s,r,extra)
            if law.e>r+1.e-9:
                raise ArithmeticError("Inconsistent empirical conditional mean")
            gap=max(o[1] for o in active)
            denom=base_high-gap
            if denom<=0.:
                raise ArithmeticError("Zero high reference error")
            orig=gap/gain
            row=dict(stage=stage,task=task,seconds=seconds,proposal=name,reference=ref,
                     overall_credit=float(s),high_fraction=r,normalizer=p,
                     extra=float(extra),any_target=orig,five_target=float(target),
                     available=gain/denom,affine_limit=float(floor_end),
                     affine_regime=_q(s)<=floor_end)
            values=dict(aggregate=m.floor(s,extra),
                        direct=r if _q(s)>=_q(extra) else None,
                        perfect_both=1. if _q(extra)<=_q(m.mean) else None)
            if _q(s)>_q(m.mean)+1.e-10:
                raise ArithmeticError("Projected credit exceeds the oracle")
            limits=path.sublevel(-extra*total/len(y))
            if limits is None and values["direct"] is not None:
                # Exact full-step equality can be lost by polygon integration.
                limits=(1.,1.)
            values["hindsight"]=None if limits is None else r*limits[1]
            if limits is not None and path.direct(limits[1])+extra*total/len(y)>1.e-8*path.start:
                raise ArithmeticError("Invalid hindsight endpoint")
            max_error=0.
            rounds=0
            for kind in ("shrink","affine","free","perfect_high"):
                scenario=Law(m,p,s,1.,extra) if kind=="perfect_high" else law
                fit=optimum(scenario,"free" if kind=="perfect_high" else kind)
                values[kind]=None if fit is None else fit.value
                if fit is None:
                    continue
                rounds=max(rounds,fit.rounds)
                max_error=max(max_error,fit.violation)
                if kind!="perfect_high":
                    actual=fit.apply(v)
                    dev=actual-2.*np.minimum(z,actual)
                    cost=float(np.sum(d[move]*dev)/total)
                    tail=float(np.sum(d[move&high]*actual[high[move]])/gain)
                    max_error=max(max_error,fit.value-tail,cost+extra,
                                  -float(actual.min()),float(actual.max())-1.)
            if max_error>1.e-7:
                raise ArithmeticError(("Invalid published bound",stage,task,seconds,name,max_error))
            for small,big in (("aggregate","free"),("direct","shrink"),("shrink","affine"),
                              ("affine","free"),("free","perfect_high"),("shrink","hindsight")):
                a,bigval=values[small],values[big]
                if a is not None and (bigval is None or a>bigval+1.e-6):
                    raise ArithmeticError(("Nested optimum failure",stage,task,seconds,name,small,big,values))
            if row["affine_regime"] and values["free"] is not None:
                if abs(values["free"]-values["affine"])>1.e-6:
                    raise ArithmeticError("Claimed affine regime disagrees")
            decisions={}
            for key,val in values.items():
                decisions[key+"_any"]=status(val,orig,True)
                decisions[key+"_five"]=status(val,target,False)
            yield dict(row,**values,max_error=max_error,rounds=rounds,**decisions)


def run():
    source.dv.check_seals()
    DEST.mkdir(parents=True,exist_ok=True)
    records=[]
    for stage,tasks in source.TASKS.items():
        for task in tasks:
            for sec,y,_,t,points,_ in source.load(stage,task):
                records.extend(cell(stage,task,sec,y,t,points))
            print(stage,task,"done",flush=True)
    df=pd.DataFrame(records)
    index=["stage","task","seconds","proposal","reference"]
    if len(df)!=348 or df.duplicated(index).any():
        raise ArithmeticError("Wrong audit panel size")
    prev=pd.read_csv(DEST/"floor_credits.csv",float_precision="round_trip").set_index(index).sort_index()
    here=df.set_index(index).sort_index()
    if not prev.index.equals(here.index):
        raise ArithmeticError("Wrong audit join")
    np.testing.assert_allclose(here["aggregate"],prev.floor,atol=1.e-10,rtol=1.e-10,equal_nan=True)
    df.to_csv(DEST/"signal.csv",float_format="%.17g",index=False)
    print("Worst residual",df.max_error.max(),"maximum rounds",df.rounds.max())


if __name__=="__main__":
    run()
