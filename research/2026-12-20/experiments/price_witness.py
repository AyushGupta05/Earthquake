"""P85. A necessary condition on three reweighted medians of one latent distribution."""
from itertools import product

import numpy as np
from scipy.optimize import linprog

from experiments.proximal import train


PRICES = {"large":(2.,7.,18.),"moderate":(1.5,2.,5.)}
PAIRS = ("tilt","full","eqdgr")
EPS = 1.e-7


def condition(prices):
    a,b,c = prices
    return (1.<a<b<c and np.isfinite(prices).all()
            and (a-1.)*(c+1.)>(a+1.)*(b-1.))


def deficit(v,w,u,s,t,prices):
    """Any representation must move at least one response by this much in max norm."""
    if not condition(prices) or not s<t:
        raise ValueError("Triple has no strict certificate")
    x,y,z = np.asarray(v,float),np.asarray(w,float),np.asarray(u,float)
    if x.shape!=y.shape or y.shape!=z.shape or not np.isfinite([x,y,z]).all():
        raise ValueError("Expected corresponding finite decisions")
    return np.maximum(np.minimum(np.minimum(s-x,y-s),t-z),0.)


def feasible(acts,prices):
    """Independent feasibility check allowing a measure on the whole real line.

    Cell masses suffice. Each open interval between consecutive breakpoints
    has constant indicators. Odd ranks are open cells and even ranks are atoms.
    """
    acts,prices = np.asarray(acts,float),np.asarray(prices,float)
    if (acts.ndim!=1 or not len(acts) or prices.shape!=(len(acts),2)
            or not np.isfinite(acts).all() or not np.isfinite(prices).all()
            or not np.all(prices[:,1]>0.)):
        raise ValueError("Supply finite prices and responses")
    knots = np.unique(np.r_[acts,prices[:,0]])
    cells = np.arange(-1,2*len(knots))
    rows = []
    for x,(s,a) in zip(acts,prices):
        v,t = 2*knots.searchsorted([x,s])
        wt = np.where(cells<t,1.,a)
        rows.extend([wt*(2.*(cells<v)-1.),wt*(2.*(cells>v)-1.)])
    result = linprog(np.zeros(len(cells)),A_ub=np.array(rows),b_ub=np.zeros(len(rows)),
                     A_eq=np.ones((1,len(cells))),b_eq=[1.],method="highs")
    if result.status not in (0,2):
        raise ArithmeticError(result.message)
    return result.status==0


def ordered_example():
    """Exact integer costs on all feasible pairs of the three-point grid."""
    y = np.arange(3)
    law = np.array([[1,2,0],[6,0,1]])
    optimal,losses = [],[]
    for s,a in ((.5,2),(2.,7),(2.,18)):
        w = law*np.where(y>=s,a,1)
        candidates = {z:int((abs(y-np.array(z)[:,None])*w).sum())
                      for z in product(y,repeat=2) if z[0]<=z[1]}
        best = min(candidates.values())
        points = [z for z,cost in candidates.items() if cost==best]
        if len(points)!=1:
            raise ArithmeticError("Non-unique optimum")
        optimal.append(points[0])
        losses.append((best,int(w.sum())))
    return np.array(optimal),np.array(losses)


def estimate(cal,held,y,w,s,price):
    """Absolute loss on the calibration set only. Return both extremal predictions."""
    if not 1.<=price<np.inf or not np.isfinite(s):
        raise ValueError("Invalid outcome price")
    z = w*np.where(y>=s,price,1.)
    # The supplied fraction is already a knot. Its prior penalty is zero.
    op = train(*cal,y,z,.5,0.)
    return tuple(op.extremes(*inputs) for inputs in (cal,held))


def opportunities(cal,held,t,y,w):
    """Return the signed comparisons without using a single held-out label."""
    if not (t>=2. and t<=10. and len(y)==len(w)==len(cal[0])):
        raise ValueError("Unsupported panel")
    for family,prices in PRICES.items():
        a,b,c = prices
        middle = estimate(cal,held,y,w,t,b)
        last = estimate(cal,held,y,w,t,c)
        best = [[np.zeros(len(p[0])) for _ in range(3)] for p in (cal,held)]
        for s in np.arange(1.,t,.5):
            first = estimate(cal,held,y,w,s,a)
            for (v,witness,u,p),stats in zip(zip(first,middle,last,(cal,held)),best):
                margin = deficit(v[0],witness[0],u[0],s,t,prices)
                strong = deficit(v[1],witness[0],u[1],s,t,prices)
                if np.any(strong>margin+1.e-12):
                    raise ArithmeticError("Contradictory extrema")
                low,high = np.minimum(*p),np.maximum(*p)
                possible = np.maximum(np.minimum(np.minimum(s-low,high-s),t-low),0.)
                if np.any(margin>possible+1.e-11):
                    raise ArithmeticError("Replayed forecast outside endpoints")
                for arr,value in zip(stats,(margin,strong,possible)):
                    np.maximum(arr,value,out=arr)
        yield family,middle,last,best
