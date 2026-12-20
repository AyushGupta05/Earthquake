"""Robust absolute-loss correction from finitely many bounded partial moments.

For rows in a group, move by s*d where 0<=s<=1 and r+d<T is strict for moving rows.
Only movement-weighted group moments enter optimization. No test labels, prices
or expensive per-example root solves are required after fitting.
"""
from dataclasses import dataclass

import numpy as np


def envelope(knots,lower,high):
    """Pointwise smallest feasible partial-moment curve at the supplied knots.

    The connecting lines give the sharp bound everywhere, attained simultaneously.
    high is a lower bound on the movement-weighted high-label probability.
    """
    x = np.asarray(knots,dtype=float)
    y = np.asarray(lower,dtype=float)
    if (x.ndim!=1 or y.shape!=x.shape or len(x)<2 or x[0]!=0 or x[-1]!=1 or
        (np.diff(x)<=0).any() or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(y>x+1.e-12) or not 0<=high<=1):
        raise ValueError("Infeasible normalized moment bounds or knots")
    b = np.clip(y,0,x)-high*x
    # Subtract the compulsory high-label mass. The remainder must be
    # nondecreasing, concave, and have initial slope at most 1-high.
    z = np.maximum.accumulate(b)
    hull = []
    for j in range(len(x)):
        while len(hull)>1:
            u,v = hull[-2:]
            if (z[v]-z[u])*(x[j]-x[v]) > (z[j]-z[v])*(x[v]-x[u]):
                break
            hull.pop()
        hull.append(j)
    return high*x+np.interp(x,x[hull],z[hull])


@dataclass
class Allocation:
    step: np.ndarray
    low_curve: np.ndarray
    best_mean: float
    mean_gain: float
    tail_gain: float
    marginal_price: float


def allocate(knots,lower,high,mass,spend):
    """Exact fractional-knapsack solution. The objective is unnormalized high-label gain."""
    x,b,q,w = (np.asarray(v,dtype=float) for v in (knots,lower,high,mass))
    if (w.ndim!=1 or q.shape!=w.shape or not len(w) or not np.isfinite(w).all()
            or (w<0).any() or b.shape!=(len(w),x.size) or not 0<=spend<=1):
        raise ValueError("Invalid allocation")
    low = np.stack([envelope(x,row,p) for row,p in zip(b,q)])
    gain = 2*low-x
    best = gain.max(axis=1)
    # Use the rightmost maximum when the group has positive tail benefit.
    start = np.argmax(gain,axis=1)
    right = gain.shape[1]-1-np.argmax(gain[:,::-1],axis=1)
    start = np.where(q>0,right,start)
    step = np.where(w>0,x[start],0.)
    maximum = float(w@best)
    remaining = spend*maximum
    pieces = []
    for i in np.flatnonzero((w>0)&(q>0)):
        for j in range(start[i],len(x)-1):
            width = x[j+1]-x[j]
            cost = max(0.,float(gain[i,j]-gain[i,j+1]))
            # Store cost per unit high gain rather than its reciprocal.
            unit = cost/(q[i]*width)
            pieces.append((unit,i,j,cost*w[i],width))
    # Correct roundoff of slopes within a linear piece by imposing their
    # theoretical ordering. This keeps prefix segments contiguous.
    ordered = []
    last = {}
    for slope,i,j,cost,width in pieces:
        slope = last[i] = max(last.get(i,0.),slope)
        ordered.append((slope,i,j,cost,width))
    price = 0.
    for slope,i,j,cost,width in sorted(ordered):
        price = slope
        if remaining<=0 and cost>0:
            break
        frac = min(1.,remaining/cost) if cost else 1.
        step[i] = x[j]+width*frac
        remaining = max(0.,remaining-cost*frac)
        if frac<1.:
            break
    mean = np.sum([p*np.interp(s,x,curve) for p,s,curve in zip(w,step,gain)])
    if mean+1.e-10*max(1.,float(w.sum())) < (1-spend)*maximum:
        raise ArithmeticError("Mean constraint missed")
    return Allocation(step,low,maximum,float(mean),float((w*q)@step),price)


def check_plan(reference,direction,threshold):
    r,d = np.asarray(reference,float),np.asarray(direction,float)
    if (r.ndim!=1 or d.shape!=r.shape or not np.isfinite(r).all() or not np.isfinite(d).all()
         or not np.isfinite(threshold) or (d<0).any() or ((d>0)&(r+d>=threshold)).any()):
        raise ValueError("Moving rows must stop strictly before the high-label threshold")


def empirical(knots,y,reference,direction,group,weight,count,threshold):
    """Movement-weighted group evidence without dividing by tiny individual d."""
    r,d,z,y,w,x = (np.asarray(v,float) for v in (reference,direction,group,y,weight,knots))
    check_plan(r,d,threshold)
    if (w.shape!=r.shape or z.shape!=r.shape or y.shape!=r.shape or not np.isfinite(y).all()
          or (w<=0).any() or not np.isfinite(w).all() or (z<0).any() or (z>=count).any()
          or (z!=np.floor(z)).any()):
        raise ValueError("Invalid empirical panel")
    z = z.astype(int)
    def total(v):
        return np.bincount(z,weights=w*v,minlength=count)
    mass = total(d)
    denom = np.where(mass>0,mass,1.)
    lower = np.stack([total(np.minimum(np.maximum(y-r,0.),s*d))/denom for s in x],axis=1)
    high = total(d*(y>=threshold))/denom
    return mass/w.sum(),lower,high
