"""Exact prefix targets under a finite family of one-sided conditional quantile bounds.

Rank scores never enter the solver as probabilities. See docs/quantile-budget.md.
"""
from dataclasses import dataclass
import numpy as np


def _check(free,sizes,prices,budget):
    f,x,c=[np.asarray(v,dtype=float) for v in (free,sizes,prices)]
    if (x.ndim!=2 or not x.size or c.shape!=(x.shape[1],) or f.shape!=(x.shape[0],)
            or not all(np.isfinite(v).all() for v in (f,x,c)) or (x<0).any() or (f<0).any()
            or not np.isfinite(budget) or budget<0 or np.any(np.diff(c)<=0) or c[0]<=0):
        raise ValueError("Invalid resource allocation")
    return f,x,c


def _knapsack(sizes,prices,cash):
    """Each row can spend the full amount. Prices are ordered."""
    need=sizes*prices
    before=np.cumsum(need,axis=1)-need
    remaining=np.maximum(0.,cash-before)
    return np.minimum(sizes,remaining/prices)


def _floor(required,sizes):
    before=np.cumsum(sizes,axis=1)-sizes
    return np.minimum(sizes,np.maximum(0.,required[:,None]-before))


def _price(sizes,prices):
    return float(sizes.sum(0)@prices)


@dataclass
class Plan:
    """Entries in units of movement, already multiplied by sampling weights."""
    level: float
    max_level: float
    robust: float
    max_robust: float
    cost: float
    targets: np.ndarray
    singleton: np.ndarray
    acquired: np.ndarray
    required: np.ndarray
    bill: np.ndarray
    boundaries: np.ndarray


def solve(free,sizes,prices,budget,reserve=0.,iterations=36):
    """Maximize the rank ratio after requiring reserve * the best unordered ratio.

    Rows must be in decreasing order of scores. Aggregate equal scores first.
    This solver has no statistical or distributional inputs beyond the capacities.
    """
    f,x,c=_check(free,sizes,prices,budget)
    if not (0.<=reserve<=1.) or iterations<1:
        raise ValueError("Invalid reserve or iteration count")
    total=x.cumsum(0)
    oracle=np.cumsum(f)+_knapsack(total,c,budget).sum(1)
    single=f+_knapsack(x,c,budget).sum(1)
    def mandatory(ratio):
        return _floor(np.maximum(0.,ratio*single-f),x)
    def search(feasible):
        if feasible(1.):
            return 1.,1.
        lo,hi=0.,1.
        for _ in range(iterations):
            mid=(lo+hi)*.5
            if feasible(mid):
                lo=mid
            else:
                hi=mid
        return lo,hi
    rho,_=search(lambda u:_price(mandatory(u),c)<=budget)
    necessary=mandatory(rho*reserve)
    remain=np.maximum(0.,x-necessary)
    cash=max(0.,budget-_price(necessary,c))
    fixed=f+necessary.sum(1)
    cheap=np.empty_like(remain)
    cheap[:,0]=fixed.cumsum()
    if len(c)>1:
        cheap[:,1:]=cheap[:,:1]+remain[:,:-1].cumsum(0).cumsum(1)
    delta=np.diff(np.r_[0.,c])
    def envelope(ratio):
        return np.maximum(0.,(ratio*oracle[:,None]-cheap).max(axis=0))
    level,upper=search(lambda u:float(envelope(u)@delta)<=cash)
    bill=envelope(level)
    counts=bill-np.r_[bill[1:],0.]
    # Earliest feasible units in each cost class dominate every alternative
    # with the same class totals on every prefix.
    before=np.cumsum(remain,axis=0)-remain
    take=np.minimum(remain,np.maximum(0.,counts-before))
    acquired=necessary+take
    step=f+acquired.sum(1)
    cost=_price(acquired,c)
    scale=max(1.,float(oracle.max()),float(x.sum()),float(budget))
    tol=2.e-10*scale
    if (np.min(step-rho*reserve*single)<-tol or cost>budget+tol
            or np.min(np.cumsum(step)-level*oracle)<-tol
            or abs(cost-_price(necessary,c)-bill@delta)>tol
            or np.min(acquired)<-tol or np.max(acquired-x)>tol):
        raise ArithmeticError("Allocation failed its certificate")
    # Last maximizer including the empty prefix. Intervals delimit the
    # potentially partial cost class at every rank, including zero capacities.
    shortfalls=np.vstack((np.zeros(len(c)),level*oracle[:,None]-cheap))
    boundaries=len(f)-np.argmax(shortfalls[::-1],axis=0)
    if (np.diff(boundaries)>0).any():
        # Prefix capacities are nondecreasing. A tie may shift by roundoff.
        bounds=np.minimum.accumulate(boundaries)
        if np.max(bill-shortfalls[bounds,np.arange(len(c))])>tol:
            raise ArithmeticError("Non-nested price crossings")
        boundaries=bounds
    actual=np.divide(step,single,out=np.ones_like(step),where=single>0).min()
    return Plan(level,upper,float(min(actual,1.)),rho,cost,oracle,single,
                acquired,necessary,bill,boundaries)
@dataclass(frozen=True)
class Policy:
    """For each positive price choose a threshold on the score and a tie fraction."""
    threshold: np.ndarray
    tie: np.ndarray

    def fraction(self,score):
        s=np.asarray(score,dtype=float)
        if s.ndim!=1 or not np.isfinite(s).all() or np.any((s<0)|(s>1)):
            raise ValueError("Score expected on [0,1]")
        return np.where(s[:,None]==self.threshold,self.tie,s[:,None]>self.threshold)

    def movement(self,score,free,sizes):
        k=self.fraction(score)
        f,x=np.asarray(free),np.asarray(sizes)
        if (f.shape!=k.shape[:1] or x.shape!=k.shape or (x<0).any() or (f<0).any()
                or not np.isfinite(f).all() or not np.isfinite(x).all()):
            raise ValueError("Bad quantile movements")
        return f+np.sum(k*x,axis=1)


def compress(score,sizes,plan):
    """Compress the zero-reserve solution to a monotone set of price cutoffs."""
    s,x=np.asarray(score,float),np.asarray(sizes,float)
    if (x.shape!=plan.acquired.shape or s.shape!=x.shape[:1] or (np.diff(s)>=0.).any()
            or (plan.required>0.).any() or (x<0).any() or not np.isfinite(x).all()):
        raise ValueError("Use unique decreasing score groups, nonnegative amounts, zero reserve")
    lower=np.r_[plan.boundaries[1:],0]
    price_count=x.shape[1]
    cutoff=np.full(price_count,2.,float)
    tie=np.zeros(price_count)
    # A maximizer at j for price k saturates all cheaper capacities up to j.
    # Restrict the boundary to [j_(k+1), j_k] to handle any zero-capacity ties.
    quantity=plan.bill-np.r_[plan.bill[1:],0.]
    for k in range(price_count):
        lo,hi=int(lower[k]),int(plan.boundaries[k])
        if hi==0:
            continue
        pref=np.r_[0.,np.cumsum(x[:,k])]
        need=np.clip(quantity[k],pref[lo],pref[hi])
        if need==pref[lo]:
            n=lo
            if n>0:
                cutoff[k]=s[n-1]
                tie[k]=1.
        else:
            n=int(np.searchsorted(pref,need,side="left"))
            cutoff[k]=s[n-1]
            tie[k]=np.clip((need-pref[n-1])/x[n-1,k],0.,1.)
    out=Policy(cutoff,tie)
    use=out.fraction(s)
    if (np.max(abs(use*x-plan.acquired))>2.e-9*max(1.,float(x.sum()))
            or np.any(np.diff(use,axis=1)>1.e-10)
            or np.any(np.diff(cutoff)<-1.e-12)):
        raise ArithmeticError("Compressed policy differs from the training allocation")
    return out


def group(score,free,sizes,w):
    s,f,x,v=[np.asarray(a,dtype=float) for a in (score,free,sizes,w)]
    if (s.ndim!=1 or not len(s) or f.shape!=s.shape or x.ndim!=2 or x.shape[0]!=len(s)
            or v.shape!=s.shape or min(v)<=0. or (x<0).any() or (f<0).any() or
            not all(np.isfinite(z).all() for z in (s,f,x,v)) or (s<0).any() or (s>1).any()):
        raise ValueError("Invalid quantile capacities or rank scores")
    order=np.argsort(-s,kind="stable")
    start=np.r_[0,1+np.flatnonzero(np.diff(s[order])!=0)]
    q=s[order[start]]
    base=np.add.reduceat((v*f)[order],start)
    caps=np.add.reduceat((v[:,None]*x)[order],start,axis=0)
    return q,base,caps


def fit(score,free,sizes,prices,w,budget,iterations=36):
    q,base,caps=group(score,free,sizes,w)
    plan=solve(base,caps,prices,budget,iterations=iterations)
    return compress(q,caps,plan),plan
