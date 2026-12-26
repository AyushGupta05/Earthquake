"""P77. A certified negotiation over the attainable gain pairs of stable tables."""
from dataclasses import dataclass

import numpy as np

from experiments.field_core import Grid,Problem,valid


def score(points):
    v = np.maximum(points,0.)
    return np.cbrt(v[...,0]*v[...,0]*v[...,1])


def segment(start,end):
    """Maximize A^2 B on a list of segments, restricting positive values to A,B > 0."""
    a,b = start.T
    x,y = (end-start).T
    ratio = np.divide(-(2.*x*b+y*a),3.*x*y,out=np.zeros_like(a),where=(x*y!=0.))
    values = np.column_stack((np.zeros_like(a),np.ones_like(a),ratio.clip(0.,1.)))
    points = start[:,None]+values[:,:,None]*(end-start)[:,None]
    values_at = score(points)
    i,j = np.unravel_index(values_at.argmax(),values_at.shape)
    return int(i),float(values[i,j]),points[i,j],float(values_at[i,j])


def constant(m):
    """Exact constant blend along the segment from the first input to the second."""
    if not m.support:
        return 0.
    a,b = m.x.T
    change = b-a
    k = np.divide(m.y-a,change,out=np.zeros_like(a),where=change!=0.).clip(0.,1.)
    knots,ix = np.unique(np.r_[k,0.,1.],return_inverse=True)
    mass = m.weight*np.abs(change)[:,None]
    lump = np.stack([np.bincount(ix[:len(a)],weights=z,minlength=len(knots)) for z in mass.T],1)
    slope = mass.sum(0)-2.*np.cumsum(lump,axis=0)
    gains = np.vstack((np.zeros(2),np.cumsum(slope[:-1]*np.diff(knots)[:,None],axis=0)))
    gains[np.abs(gains)<1.e-14] = 0.
    i,t,q,value = segment(gains[:-1],gains[1:])
    if value<=0.:
        return 0.
    result = float(knots[i]+t*(knots[i+1]-knots[i]))
    np.testing.assert_allclose(m.ref-m.cost(a+result*change),q,atol=1.e-9,rtol=0.)
    return result


def support(points):
    """Price of the tangent at the current solution or a line separating the positive quadrant."""
    i,j = np.triu_indices(len(points))
    ix,t,q,value = segment(points[i],points[j])
    if value>0.:
        return float(q[0]/(q[0]+2.*q[1])),int(i[ix]),int(j[ix]),t,value
    a,b = points.T
    pos = a>b
    neg = a<b
    lo = max(0.,np.max(a[pos]/(a[pos]-b[pos]),initial=0.))
    hi = min(1.,np.min(a[neg]/(a[neg]-b[neg]),initial=1.))
    if hi+1.e-9<lo:
        raise ArithmeticError("No separating price")
    return float(np.clip((lo+hi)*.5,0.,1.)),0,0,0.,0.


def upper(price,value):
    if not 0.<price<1.:
        return np.inf
    return max(0.,value)*np.cbrt(4./(27.*(1.-price)**2*price))


@dataclass
class Path:
    grid: Grid
    table: np.ndarray
    mean: np.ndarray
    half: np.ndarray
    alpha: float
    stats: dict
    log: list

    def apply(self,pair):
        pair = np.asarray(pair,float)
        fit = self.grid.apply(self.table,pair)
        a,b = pair.T
        uniform = b if self.alpha==1. else a+self.alpha*(b-a)
        return dict(field=a.copy() if self.stats["abstain"] else fit,mean=self.grid.apply(self.mean,pair),
                    half=self.grid.apply(self.half,pair),constant=uniform,
                    average=pair.mean(1))


def train(m,budget=24,tol=1.e-7):
    if not isinstance(m,Problem) or budget<3 or not 0.<tol<1.:
        raise ValueError("Expected a stable-table problem and at least three prices")
    tables,points,log,history = [m.base],[np.zeros(2)],[],{}
    best = np.inf
    mean,half = m.base,m.base
    drops = largest = 0
    for k in range(budget):
        # Always include the ordinary and equal normalized price controls.
        if not k:
            price = 0.
        elif k==1:
            price = .5
        elif k==2:
            price = 1.
        else:
            price,_,_,_,value = support(np.asarray(points))
            if best-value<=tol or price in history or not m.support:
                break
        left,right,objective = m.optimize(price)
        # A pure high price can ignore low rows. Its *least* minimizer need
        # not be ordered relative to earlier positive prices. Track it separately.
        for v,(old_l,old_r) in history.items():
            l1,r1,l2,r2 = (old_l,old_r,left,right) if v<price else (left,right,old_l,old_r)
            if np.any(r1>r2) or (max(v,price)<1. and np.any(l1>l2)):
                raise ArithmeticError("Extremal tables cross at positive prices")
            if max(v,price)==1.:
                drops = max(drops,int((l1>l2).sum()))
                largest = max(largest,int((l1-l2).max()))
        history[price] = left,right
        gl,gr = m.gain(left),m.gain(right)
        same = np.max(np.abs(gl-gr))<=1.e-12
        options = [(.5*(left+right),.5*(gl+gr))] if same else [(left,gl),(right,gr)]
        # The mean of extremal tables can dominate their randomization on
        # real inputs. The certificate refers to the original randomization.
        for rule,point in options:
            tables.append(rule)
            points.append(np.where(np.abs(point)<1.e-13,0.,point))
        best = min(best,upper(price,objective+1.e-11))
        if price==0.:
            mean = min(options,key=lambda pair:-pair[1][1])[0]
            max_all = max(0.,objective+1.e-11)
        if price==.5:
            half = options[0][0]
        if price==1.:
            best = min(best,float(score(np.array([max_all,max(0.,objective+1.e-11)]))))
        log.append(dict(price=price,optimum=objective,left_all=gl[0],left_high=gl[1],
                        right_all=gr[0],right_high=gr[1],same=same))
    _,i,j,t,value = support(np.asarray(points))
    if not m.support:
        i,j,t,value = 0,0,0.,0.
        best = 0.
    tab = valid(tables[j] if t==1. else tables[i]+t*(tables[j]-tables[i]))
    promised = (1.-t)*points[i]+t*points[j]
    realized = m.gain(tab)
    if np.any(realized+1.e-9<promised) or value>best+1.e-8:
        raise ArithmeticError("Inconsistent gain or supporting bound")
    return Path(m.grid,tab,mean,half,constant(m),
        dict(queries=len(log),support=m.support,blend=t,prior=i,next=j,
             planned_all=promised[0],planned_high=promised[1],
             actual_all=realized[0],actual_high=realized[1],
             lower=value,upper=best,gap=max(0.,best-value),pure_drops=drops,
             pure_largest=largest,abstain=value==0.),log)
