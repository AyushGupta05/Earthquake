"""Price cuts for improving on an incumbent when downward actions are permitted.

The starting surplus may be negative. Every competitor must repay the resulting
deficits on every score prefix before it can claim additional improvement.
"""
from dataclasses import dataclass

import numpy as np

from experiments.quantile_budget import compress


@dataclass
class Allocation:
    floor_cost: float
    budget: float
    cost: float
    targets: np.ndarray
    ratio: float
    ceiling: float
    bill: np.ndarray
    boundaries: np.ndarray
    acquired: np.ndarray
    required: np.ndarray


def alternatives(cheap, floor, gaps, extra, full):
    """Exact prefix oracles with every other prefix's nonnegativity still enforced."""
    h = np.maximum(0., cheap+floor)
    order = np.argsort(h, axis=1)
    ranked = np.take_along_axis(h, order, axis=1)
    delta = gaps[order]
    # Divide the cost of filling all active hinges by their total unit price.
    # Taking the minimum over prefixes solves the scalar piecewise-linear equation.
    levels = (extra+np.cumsum(ranked*delta, axis=1))/np.cumsum(delta, axis=1)
    return np.minimum(np.maximum(0.,full), levels.min(axis=1))


def optimize(start, sizes, prices, budget, floor_only=False, iterations=35):
    """Rows are ordered by decreasing score. Ties must be aggregated before calling."""
    f,x,c = [np.asarray(v,dtype=float) for v in (start,sizes,prices)]
    if (x.ndim!=2 or not x.size or f.shape!=(len(x),) or c.shape!=(x.shape[1],)
            or not all(np.isfinite(z).all() for z in (f,x,c)) or (x<0).any()
            or not np.isfinite(budget) or budget<0 or c[0]<=0 or (np.diff(c)<=0).any()
            or not isinstance(iterations, int) or iterations<1):
        raise ValueError("Invalid signed resource allocation")
    total = np.cumsum(x,axis=0)
    cheap = np.empty_like(total)
    cheap[:,0] = np.cumsum(f)
    cheap[:,1:] = cheap[:,:1]+np.cumsum(total[:,:-1],axis=1)
    full = cheap[:,-1]+total[:,-1]
    scale = max(1.,abs(f).sum(),x.sum(),budget)
    tol = 1.e-10*scale
    if full.min() < -tol:
        raise ValueError("Not enough headroom to preserve all prefixes")
    gaps = np.diff(np.r_[0.,c])
    floor = np.maximum(0., -cheap.min(axis=0))
    min_cost = float(np.sum(gaps*floor))
    if min_cost > budget+tol:
        raise ValueError("Insufficient budget to cover prefix deficits")
    if floor_only:
        budget = min_cost
    # An externally supplied floor cost can differ from its telescoped
    # form by a few floating-point ulps. At zero extra budget the earliest
    # minimum-cost solution already realizes every prefix optimum.
    extra = max(0.,budget-min_cost)
    if extra<=64*np.finfo(float).eps*max(min_cost,budget):
        extra = 0.
    oracle = alternatives(cheap,floor,gaps,extra,full)
    def bill(ratio):
        return np.maximum(0.,(ratio*oracle[:,None]-cheap).max(axis=0))
    def cost(ratio):
        return float(np.sum(gaps*bill(ratio)))
    lo, hi = 0., 1.
    if extra==0. or cost(1.)<=budget:
        lo = 1.
    else:
        for _ in range(iterations):
            a = .5*(lo+hi)
            if cost(a)<=budget:
                lo = a
            else:
                hi = a
    b = bill(lo)
    quantity = b-np.r_[b[1:],0.]
    acquired = np.clip(quantity-(total-x), 0., x)
    prefix = np.cumsum(f+acquired.sum(axis=1))
    actual = float(np.sum(c*acquired.sum(axis=0)))
    shortfalls = np.vstack((np.zeros(len(c)),lo*oracle[:,None]-cheap))
    last = len(f)-np.argmax(shortfalls[::-1],axis=0)
    boundaries = np.minimum.accumulate(last)
    if (np.min(prefix-lo*oracle)<-tol or actual>budget+tol or abs(actual-cost(lo))>tol
            or np.max(b-shortfalls[boundaries,np.arange(len(c))])>tol
            or np.min(quantity)<-tol or np.max(abs(acquired.sum(0)-quantity))>tol):
        raise ArithmeticError("Invalid simultaneous surplus solution")
    return Allocation(min_cost,budget,actual,oracle,lo,hi,b,boundaries,acquired,np.zeros_like(x))


def aggregate(score, start, sizes, weight):
    q,f,x,w = [np.asarray(v,dtype=float) for v in (score,start,sizes,weight)]
    if (q.ndim!=1 or not q.size or f.shape!=q.shape or w.shape!=q.shape
            or x.ndim!=2 or x.shape[0]!=len(q) or (q<0.).any() or (q>1.).any()
            or (x<0.).any() or (w<=0.).any() or not all(np.isfinite(v).all() for v in (q,f,x,w))):
        raise ValueError("Invalid scores, weights or pieces")
    w = w/w.sum()
    order = np.argsort(-q,kind="stable")
    first = np.r_[0,1+np.flatnonzero(np.diff(q[order])!=0.)]
    base = np.add.reduceat((w*f)[order],first)
    caps = np.add.reduceat((w[:,None]*x)[order],first,axis=0)
    return q[order[first]],base,caps


def fit(score, start, sizes, prices, weight, budget, floor_only=False):
    q,base,caps = aggregate(score,start,sizes,weight)
    plan = optimize(base,caps,prices,budget,floor_only)
    return compress(q,caps,plan),plan
