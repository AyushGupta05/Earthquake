"""A hindsight oracle for deterministic, catalogue-wide convex combinations."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg.blas import dgemv

from experiments.price_core import Support
from experiments.price_frontier import score_at,support_path


@dataclass
class Compressed:
    """Only rows with forecasts on both sides of the observed label are nonlinear.

    Matrix x is the signed residual on crossing rows, with the high rows first.
    Pure risks are differences from the first column.
    """
    linear: np.ndarray
    n: int
    high: int
    crosses_high: int

    def costs(self,x):
        return self.linear+np.stack((abs(x).sum(0)/self.n,
                                     abs(x[:self.crosses_high]).sum(0)/self.high))

    def support(self,x,alpha,delta=1.e-4):
        values = np.sum(self.linear*alpha,axis=1)
        if not len(x):
            return Support(values,values,np.zeros(2),self.linear,alpha.copy())
        # Column-major views here use the original memory of the C-order matrix.
        e = dgemv(1.,x.T,alpha,trans=1)
        s = (e/delta).clip(-1.,1.)
        g = self.linear.copy()
        g[0] += dgemv(1./self.n,x.T,s)
        k = self.crosses_high
        if k:
            g[1] += dgemv(1./self.high,x[:k].T,s[:k])
        def norm(v):
            return np.array([v.sum()/self.n,v[:k].sum()/self.high])
        cost = abs(e)
        slope = e*s
        slack = norm(cost-slope)
        smooth = norm(np.where(cost<delta,.5*(delta+slope),cost))
        return Support(values+norm(cost),values+smooth,slack,g,alpha.copy())


def compress(blocks):
    """Receive batches of (forecast matrix, outcomes, high indicator)."""
    linear = None
    n = nh = 0
    chunks = [[],[]]
    for x,y,h in blocks:
        x,y,h = np.asarray(x,float),np.asarray(y,float),np.asarray(h)
        if (x.ndim!=2 or not x.size or x.shape[0]!=len(y) or y.ndim!=1
                or not np.isfinite(y).all() or not np.isfinite(x).all()
                or h.shape!=y.shape or h.dtype!=np.bool_):
            raise ValueError("Check oracle batch")
        if linear is None:
            linear = np.zeros((2,x.shape[1]))
        if linear.shape[1]!=x.shape[1]:
            raise ValueError("Column count changed")
        n += len(y)
        nh += int(h.sum())
        residual = x-y[:,None]
        moving = (residual.min(1)<0.)&(residual.max(1)>0.)
        for label,select in enumerate([h,~h]):
            linear[label] += abs(residual[select&~moving]).sum(0)
            linear[label] -= abs(residual[select,0]).sum()
            chunks[label].append(residual[select&moving])
    if not nh:
        raise ValueError("No high examples")
    k = sum(map(len,chunks[0]))
    a = np.ascontiguousarray(np.concatenate(chunks[0]+chunks[1],axis=0))
    return Compressed(np.stack([linear.sum(0)/n,linear[0]/nh]),n,nh,k),a


def feasible(cost,budget):
    m,h = cost
    if budget<m[0]-1.e-11:
        return np.nan
    return float(np.interp(max(budget,m[0]),m,h))


def interval(risk,edge,bound,goal,base,tol=1.e-9):
    """Uniform, relative simultaneous margin and absolute high-error interval."""
    if (risk.shape[0]!=2 or goal.shape!=(2,) or base.shape!=(2,) or not np.isfinite(base).all()
            or min(base)<=0. or not np.isfinite(goal).all() or not np.isfinite(risk).all()
            or edge.ndim!=1 or bound.shape!=edge.shape or len(edge)<2
            or edge[0]!=0. or edge[-1]!=1. or (np.diff(edge)<0.).any()
            or not np.isfinite(bound).all() or not np.isfinite(edge).all()):
        raise ValueError("Invalid target or frontier")
    ix,p = support_path(risk)
    cost = risk[:,ix]
    if len(p)!=len(edge) or np.max(abs(edge-p))>1.e-8:
        raise ValueError("Missing price knot")
    above = score_at(cost,edge).min(1)
    if (above<bound-1.e-8).any():
        raise ArithmeticError("Rival lower bound above achieved cost")
    target = (1.-edge)*goal[0]+edge*goal[1]
    scale = (1.-edge)*base[0]+edge*base[1]
    lo = float(np.max((bound-target)/scale))
    hi = float(np.max((above-target)/scale))
    # Independent check of the upper bound and an explicit attaining blend.
    u = (cost-goal[:,None])/base[:,None]
    gap = u[0]-u[1]
    k = int(np.searchsorted(gap,0.))
    i = max(0,k-1)
    j = min(k,len(gap)-1)
    rate = 0. if i==j else -gap[i]/(gap[j]-gap[i])
    witness = (1.-rate)*u[:,i]+rate*u[:,j]
    if abs(hi-max(witness))>1.e-8 or hi<lo-1.e-8:
        raise ArithmeticError("Invalid simultaneous bounds")
    high_upper = feasible(cost,goal[0])
    mean_upper = feasible(cost[::-1,::-1],goal[1])
    def lower(s,b):
        if np.any((s==0.)&(bound>b+tol)):
            return np.inf
        good = s>0.
        # A tiny allowance avoids amplifying a rounding error near an axis.
        return float(np.max((bound[good]-1.e-12-(1.-s[good])*b)/s[good]))
    high_lower = lower(edge,goal[0])
    mean_lower = lower(1.-edge,goal[1])
    verdict = "excluded" if lo>tol else "dominated" if hi< -tol else "unresolved"
    return dict(margin_lower=lo,margin_upper=hi,verdict=verdict,
        high_lower=high_lower,high_upper=high_upper,mean_lower=mean_lower,
        mean_upper=mean_upper,witness_i=int(ix[i]),witness_j=int(ix[j]),weight=rate)
