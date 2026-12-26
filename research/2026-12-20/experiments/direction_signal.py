"""Finite multienvironment check of the information result. No model training."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.direction_average import minimum_mean
from experiments.direction_floor import Market, loss
from experiments.direction_segments import DEST


@dataclass(frozen=True)
class Law:
    m: Market
    p: float
    s: float
    r: float
    extra: float=0.

    def __post_init__(self):
        if not 0.<=self.r<=1. or not np.isfinite(self.extra) or self.extra<0.:
            raise ValueError("Invalid high bound or ordinary saving requirement")
        # Numerical validation here uses moderate positive high masses.
        minimum_mean(self.m,self.p,self.s)

    @property
    def e(self):
        return max(self.r,minimum_mean(self.m,self.p,self.s))

    @property
    def rest(self):
        w=self.m.mass.copy()
        w[-1]=max(0.,w[-1]-self.p)
        return w


def lp(c,allow_infeasible=False,**kw):
    ans=linprog(c,method="highs",options={"primal_feasibility_tolerance":1.e-9,
                                         "dual_feasibility_tolerance":1.e-9},**kw)
    if allow_infeasible and ans.status==2:
        return None
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans


def common(laws,compressed,control="free"):
    """Direct or compressed dual on exact finite support. Small test laws only.

    This uses dense storage to verify two different constraint descriptions.
    It deliberately does not construct a dense shared grid on archives.
    """
    if not laws or control not in ("free","affine","shrink"):
        raise ValueError("Need environments and a known rule family")
    z=np.unique(np.concatenate([d.m.x for d in laws]))
    n=len(z)
    count=1+n+len(laws)*(n+5+(2*n if compressed else 0))
    if control!="free":
        count+=2
    rows,limit=[],[]
    index=iter(np.eye(count))
    h=next(index)
    action=np.array([next(index) for _ in z])
    bounds=[(0.,1.)]*(n+1)

    def add(row,cap=0.):
        rows.append(row)
        limit.append(cap)

    if control!="free":
        offset,slope=next(index),next(index)
        bounds.extend([(0.,0. if control=="shrink" else 1.),(0.,1.)])
        for v,q in zip(z,action):
            add(q-offset-v*slope)
            add(offset+v*slope-q)
    for d in laws:
        a,c,l,t,psi=(next(index) for _ in range(5))
        phi=np.array([next(index) for _ in z])
        bounds.extend([(None,None),(0.,None),(0.,None),(0.,None),(None,None)])
        bounds.extend([(None,None)]*n)
        w=np.zeros(n)
        w[np.searchsorted(z,d.m.x)]=d.rest
        add(h-a-d.e*c)
        add(-d.s*l-d.r*d.p*t+w@phi+d.p*psi,-d.extra)
        for v,q in zip(z,action):
            add(a+c*v-q)
            add((l+t)*v-q-psi)
        if not compressed:
            for j,x in enumerate(z):
                for v,q in zip(z,action):
                    prev=l*loss(v,x)
                    add(q-prev-phi[j],2.*x)
                    add(-q-prev-phi[j])
        else:
            for sign in (-1.,1.):
                u=np.array([next(index) for _ in z])
                bounds.extend([(None,None)]*n)
                for j,x in enumerate(z):
                    add(sign*action[j]-u[j])
                    add(u[j]+x*l-phi[j],2.*x if sign>0 else 0.)
                    if j:
                        width=x-z[j-1]
                        add(u[j]-u[j-1]-l*width)
                        add(u[j-1]-u[j]-l*width)
    if len(bounds)!=count:
        raise ArithmeticError("Variable mismatch")
    ans=lp(-h,A_ub=rows,b_ub=limit,bounds=bounds)
    return -ans.fun,z,ans.x[1:n+1]


def adversary(d,z,q):
    """Explicit joint distributions on knots and extra interior points."""
    v=np.unique(np.r_[z,(z[1:]+z[:-1])/2.,d.e,d.r])
    u=np.interp(v,z,q)
    x=np.r_[d.m.x,1.]
    prob=np.r_[d.rest,d.p]
    old=loss(v[:,None],x)
    new=loss(u[:,None],x)
    amount=np.zeros_like(old)
    amount[:,-1]=v
    gain=np.zeros_like(new)
    gain[:,-1]=u/d.p
    cons=dict(A_ub=[old.ravel(),-amount.ravel()],b_ub=[-d.s,-d.r*d.p],
              A_eq=np.tile(np.eye(len(x)),len(v)),b_eq=prob)
    return -lp(-new.ravel(),**cons).fun,lp(gain.ravel(),**cons).fun


def check_group(laws,control="free"):
    ref,_,_=common(laws,False,control)
    val,z,q=common(laws,True,control)
    outcomes=[adversary(d,z,q) for d in laws]
    return val,dict(dense_gap=abs(val-ref),
                    ordinary_violation=max([0.]+[e+d.extra for (e,_),d in zip(outcomes,laws)]),
                    primal_high_gap=abs(min(gain for _,gain in outcomes)-val))


def validation():
    from experiments.direction_signal_prices import optimum

    rng=np.random.default_rng(261230)
    results=[]

    def record(kind,errors,loss_from_sharing=0.):
        if not np.isfinite(list(errors.values())).all() or max(errors.values())>1.e-7:
            raise ArithmeticError((kind,errors))
        results.append(dict(design=kind,**errors,separate_minus_common=loss_from_sharing))

    for trial in range(20):
        group=[]
        for j in range(2):
            n=int(rng.integers(3,7))
            m=Market(np.r_[0.,rng.uniform(.05,.95,n-2),1.],rng.uniform(.3,1.5,n))
            p=m.mass[-1]*(.5 if trial%2 else 1.)
            s=[-.04,0.,.45*(m.mean-p),m.mean-.6*p,m.mean][trial%5]
            for r in (0.,.24,.8,1.):
                extra=.35*max(s,0.) if j else 0.
                d=Law(m,p,s,r,extra)
                for control in ("free","affine","shrink"):
                    val,gaps=check_group([d],control)
                    fit=optimum(d,control)
                    gaps["value_discrepancy"]=abs(val-fit.value)
                    gaps["rule_violation"]=fit.violation
                    record(control,gaps)
            group.append(Law(m,p,s,.2+.4*j,0.))
        common_value,gaps=check_group(group)
        separate=min(optimum(d,"free").value for d in group)
        gaps["value_discrepancy"]=max(0.,common_value-separate)
        gaps["rule_violation"]=0.
        record("two environments",gaps,separate-common_value)
    out=pd.DataFrame(results)
    table=out.groupby("design").max()
    table["cases"]=out.groupby("design").size()
    DEST.mkdir(parents=True,exist_ok=True)
    table.to_csv(DEST/"signal_validation.csv",float_format="%.17g")
    print(table.to_string())


if __name__=="__main__":
    validation()
