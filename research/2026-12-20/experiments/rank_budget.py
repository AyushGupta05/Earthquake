"""A maximin competitive ratio for high-label improvement when only ranking is trusted.

Given common-group costs estimated on the training sample, reduce an infinite
collection of unknown monotone tail rates to prefix oracle targets. Greedy
fractional knapsack gives every target and a separate min-cost prefix fill
checks any proposed simultaneous fraction. See docs/rank-budget.md.
"""
from dataclasses import dataclass
import heapq

import numpy as np

from experiments.moment import envelope


@dataclass
class Budget:
    mass: np.ndarray
    initial: np.ndarray
    pieces: list
    limit: float
    best: float
    gain: np.ndarray
    knots: np.ndarray

    def cost(self,steps):
        z = np.asarray(steps,float)
        if (z.shape!=self.mass.shape or not np.isfinite(z).all()
                or (z<0).any() or (z>1).any()):
            raise ValueError("Invalid step")
        return float(self.best - sum(m*np.interp(s,self.knots,g)
                                     for m,s,g in zip(self.mass,z,self.gain)))


@dataclass
class Fit:
    step: np.ndarray
    order: np.ndarray
    oracles: np.ndarray
    certified: float
    upper: float
    harmonic: float
    gain: float
    available: float


def budget(x,lower,mass,spend):
    """Convert absolute-error lower bounds to nonnegative incremental costs."""
    x,b,w = [np.asarray(a,float) for a in (x,lower,mass)]
    if (w.ndim!=1 or not len(w) or b.shape!=(len(w),len(x)) or
            np.any(w<0) or not np.isfinite(w).all() or not 0<=spend<=1):
        raise ValueError("Invalid group mass or budget")
    low = np.stack([envelope(x,z,0.) for z in b])
    gain = 2*low-x
    start = len(x)-1-np.argmax(gain[:,::-1],axis=1)
    best = float(w@gain.max(axis=1))
    initial = np.where(w>0,x[start],0.)
    parts = [[] for _ in w]
    for i in np.flatnonzero(w>0):
        last = 0.
        for j in range(start[i],len(x)-1):
            dx = x[j+1]-x[j]
            unit = max(last,float((gain[i,j]-gain[i,j+1])/dx))
            parts[i].append((unit,float(w[i]*dx)))
            last = unit
    return Budget(w,initial,parts,spend*best,best,gain,x)


def checked_order(plan,priority):
    value = np.asarray(priority,float)
    if value.shape!=plan.mass.shape or not np.isfinite(value).all():
        raise ValueError("Invalid ranking")
    idx = np.argsort(-value,kind="stable")
    return idx[plan.mass[idx]>0]


def prefix_oracles(plan,order):
    """Maximum total improvement for each leading set of groups at the same budget."""
    chosen,cost,total,ans = [],0.,0.,[]
    for i in order:
        total += plan.initial[i]*plan.mass[i]
        for c,u in plan.pieces[i]:
            heapq.heappush(chosen,(-c,u))
            cost += c*u
            total += u
        # Remove the most expensive movable mass, retaining the best portfolio.
        while chosen and cost>plan.limit:
            minus,u = heapq.heappop(chosen)
            c = -minus
            if c<=0:
                # Numerical excess cannot be paid by free moves.
                if cost-plan.limit>2.e-12*plan.mass.sum():
                    raise ArithmeticError("Oracle cost inconsistent")
                cost = plan.limit
                break
            excess = cost-plan.limit
            if excess>=c*u:
                cost -= c*u
                total -= u
            else:
                unused = excess/c
                total -= unused
                heapq.heappush(chosen,(-c,u-unused))
                cost = plan.limit
        ans.append(max(float(total),ans[-1] if ans else 0.))
    return np.asarray(ans,dtype=float)


def fill(plan,order,required):
    """Meet every cumulative target at minimal cost. Keep earlier pieces available."""
    mass = plan.mass*plan.initial
    available = []
    cost,total = 0.,0.
    for i,target in zip(order,required):
        total += plan.mass[i]*plan.initial[i]
        for j,(c,u) in enumerate(plan.pieces[i]):
            heapq.heappush(available,(c,i,j,u))
        while total<target and available:
            c,k,j,u = heapq.heappop(available)
            take = min(u,target-total)
            cost += c*take
            mass[k] += take
            if take<u:
                heapq.heappush(available,(c,k,j,u-take))
                total = target
            else:
                total += take
        if total<target-1.e-12*plan.mass.sum():
            return np.inf,None
    step = np.divide(mass,plan.mass,out=np.zeros_like(mass),where=plan.mass>0)
    return cost,step.clip(0.,1.)


def harmonic_bound(oracles):
    """Sharp instance-dependent lower ratio for the general budget family."""
    v = np.asarray(oracles)
    v = v[v>0]
    if not len(v):
        return 1.
    return 1./float(1.+np.sum(np.diff(v)/v[1:]))


def achieved(plan,order,oracles,step):
    v = np.cumsum((plan.mass*step)[order])
    mask = oracles>1.e-13*plan.mass.sum()
    return float(np.min(v[mask]/oracles[mask],initial=1.))


def competitive(plan,priority,iterations=35):
    """Find one simultaneous α approximation for every nonincreasing rate vector."""
    if not isinstance(iterations,int) or iterations<1:
        raise ValueError("Need a positive number of bisections")
    order = checked_order(plan,priority)
    oracle = prefix_oracles(plan,order)
    lo,hi,best = 0.,1.,plan.initial.copy()
    for j in range(iterations+1):
        ratio = hi if j==0 else .5*(hi+lo)
        used,x = fill(plan,order,ratio*oracle)
        if used<=plan.limit:
            lo,best = ratio,x
            if lo==1.:
                break
        else:
            hi = ratio
    err = plan.cost(best)
    if err-plan.limit>1.e-10*plan.mass.sum():
        raise ArithmeticError("Budget exceeded")
    hit = achieved(plan,order,oracle,best)
    if hit<lo-2.e-6:
        # A tiny target can approach floating-point resolution. Do not quietly
        # report a competitive ratio larger than the achieved value.
        raise ArithmeticError("Prefix target missed")
    return Fit(best,order,oracle,min(lo,hit),hi,harmonic_bound(oracle),plan.best-err,plan.limit)


def rate_oracle(plan,rate):
    """Best group correction when the true movement-weighted rates are supplied."""
    q = np.asarray(rate,float)
    order = checked_order(plan,q)
    if (q<0).any():
        raise ValueError("Negative rate")
    pieces = sorted((c/q[i],i,j,c,size) for i in order if q[i]>0
                    for j,(c,size) in enumerate(plan.pieces[i]))
    remaining = plan.limit
    z = plan.initial.copy()
    for _,i,j,c,size in pieces:
        take = size if c==0 else min(size,remaining/c)
        z[i] += take/plan.mass[i]
        remaining = max(0.,remaining-c*take)
        if take<size:
            break
    return z.clip(0.,1.)
